"""Export PyTorch reference inputs/outputs for TRT parity checks on Jetson.

Run on the workstation that has the `.pth` checkpoints. Loads a checkpoint,
feeds it (a) random dummy tensors and (b) optional real tiles, and dumps
inputs + PyTorch logits + argmax label maps as .npy files. The Jetson
notebook (`jetsonOrinAGX/notebooks/03_trt_parity.ipynb`) reads those .npy
files and compares against ONNX-Runtime + TensorRT outputs.

Example
-------
    # FX10_FX17 hyperspectral (296 bands, 152x152)
    SENSOR_PROFILE=FX10_FX17_215_trim \
    USE_SPECTRAL_TRANSFORMER=1 \
    python phase_3_models/unet_site_models/export_parity_references.py \
        --checkpoint /media/.../FX10_FX17_aug_spec_transformer_weights_s152/block_1_epoch_67.pth \
        --sensor FX10_FX17 \
        --tile-size 152 \
        --channels 296 \
        --num-random 2 \
        --tile-glob '/media/.../tiles_152_crop304_ov76/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76/*.hdr' \
        --num-tiles 5

    # MICA multispectral (10 bands, 304x304)
    SENSOR_PROFILE=MICA \
    USE_SPECTRAL_TRANSFORMER=1 \
    python phase_3_models/unet_site_models/export_parity_references.py \
        --checkpoint /media/.../MICA_aug_spec_transformer_weights_s304_crop608_robust/block_2_epoch_79.pth \
        --sensor MICA --tile-size 304 --channels 10 --num-random 2
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("parity-export")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

# These imports rely on env vars (SENSOR_PROFILE, USE_SPECTRAL_TRANSFORMER, ...)
# being set BEFORE this module is loaded. Set them in the shell, not here.
import config_param  # noqa: E402
from model.unet_module import UNetModule  # noqa: E402


def load_model(checkpoint_path: Path, device: torch.device) -> UNetModule:
    model = UNetModule().to(device)
    state = torch.load(str(checkpoint_path), map_location=device)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} is not a dict.")
    incompatible = model.load_state_dict(state, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []) or [])
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if missing or unexpected:
        log.warning("Loaded with strict=False (missing=%d, unexpected=%d)", len(missing), len(unexpected))
    model.eval()
    return model


def _load_real_tile(path: Path, channels: int, tile_size: int) -> np.ndarray:
    """Best-effort loader for a single tile. Returns (C, H, W) float32."""
    suffix = path.suffix.lower()
    if suffix in {".npy"}:
        arr = np.load(path)
    else:
        try:
            import rasterio  # type: ignore
        except ImportError as exc:
            raise RuntimeError("rasterio required to load .tif/.hdr tiles") from exc
        # rasterio handles ENVI when given the .hdr or the data file alongside it
        src_path = path
        if suffix == ".hdr":
            for cand in (path.with_suffix(""), path.with_suffix(".dat"), path.with_suffix(".img")):
                if cand.exists():
                    src_path = cand
                    break
        with rasterio.open(str(src_path)) as src:
            arr = src.read()  # (C, H, W)
    if arr.ndim != 3:
        raise ValueError(f"{path}: expected (C,H,W), got shape {arr.shape}")
    if arr.shape[0] != channels:
        log.warning("%s: %d channels, expected %d — taking first %d", path, arr.shape[0], channels, channels)
        arr = arr[:channels]
    # center-crop / pad to tile_size
    c, h, w = arr.shape
    if h != tile_size or w != tile_size:
        log.warning("%s: spatial %dx%d, expected %dx%d — center cropping/padding", path, h, w, tile_size, tile_size)
        out = np.zeros((c, tile_size, tile_size), dtype=arr.dtype)
        sh = max(0, (h - tile_size) // 2)
        sw = max(0, (w - tile_size) // 2)
        dh = max(0, (tile_size - h) // 2)
        dw = max(0, (tile_size - w) // 2)
        ch = min(h, tile_size)
        cw = min(w, tile_size)
        out[:, dh:dh + ch, dw:dw + cw] = arr[:, sh:sh + ch, sw:sw + cw]
        arr = out
    return arr.astype(np.float32, copy=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--sensor", required=True, choices=["FX10_FX17", "MICA"])
    ap.add_argument("--tile-size", required=True, type=int)
    ap.add_argument("--channels", required=True, type=int)
    ap.add_argument("--num-random", type=int, default=2, help="Random gaussian inputs (seeded)")
    ap.add_argument("--tile-glob", default="", help="Glob for real tiles (.tif/.hdr/.npy)")
    ap.add_argument("--num-tiles", type=int, default=0, help="Max real tiles to use (0 = all matched)")
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT / "jetsonOrinAGX" / "parity_references")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = args.out_dir / args.sensor
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Sensor profile (env): %s", os.environ.get("SENSOR_PROFILE", "<unset>"))
    log.info("IN_CHANNELS from config_param: %s", getattr(config_param, "IN_CHANNELS", "?"))
    log.info("OUT_CHANNELS from config_param: %s", getattr(config_param, "OUT_CHANNELS", "?"))
    if getattr(config_param, "IN_CHANNELS", None) != args.channels:
        log.warning("config_param.IN_CHANNELS (%s) != --channels (%s); model may not load",
                    getattr(config_param, "IN_CHANNELS", "?"), args.channels)

    log.info("Loading checkpoint: %s", args.checkpoint)
    model = load_model(args.checkpoint, device)

    inputs: list[tuple[str, np.ndarray]] = []

    rng = np.random.default_rng(0)
    for i in range(args.num_random):
        x = rng.standard_normal((1, args.channels, args.tile_size, args.tile_size)).astype(np.float32)
        inputs.append((f"random_{i:02d}", x))

    if args.tile_glob:
        matches = sorted(glob.glob(args.tile_glob))
        if args.num_tiles > 0:
            matches = matches[: args.num_tiles]
        log.info("Loading %d real tiles from %s", len(matches), args.tile_glob)
        for tile_path in matches:
            try:
                arr = _load_real_tile(Path(tile_path), args.channels, args.tile_size)
            except Exception as exc:
                log.error("Skipping %s: %s", tile_path, exc)
                continue
            inputs.append((f"tile_{Path(tile_path).stem}", arr[None]))

    manifest = []
    with torch.no_grad():
        for name, x_np in inputs:
            x_t = torch.from_numpy(x_np).to(device)
            y = model(x_t)
            if isinstance(y, (tuple, list)):
                y = y[0]
            y_np = y.detach().cpu().numpy()
            argmax = y_np.argmax(axis=1).astype(np.int8)

            np.save(out_dir / f"{name}_input.npy", x_np)
            np.save(out_dir / f"{name}_logits_pt.npy", y_np)
            np.save(out_dir / f"{name}_argmax_pt.npy", argmax)
            log.info("%s: input %s, logits %s, range [%.3f, %.3f]",
                     name, x_np.shape, y_np.shape, float(y_np.min()), float(y_np.max()))
            manifest.append({
                "name": name,
                "input_shape": list(x_np.shape),
                "logits_shape": list(y_np.shape),
            })

    import json
    (out_dir / "manifest.json").write_text(json.dumps({
        "sensor": args.sensor,
        "checkpoint": str(args.checkpoint),
        "tile_size": args.tile_size,
        "channels": args.channels,
        "device": str(device),
        "torch_version": torch.__version__,
        "items": manifest,
    }, indent=2))
    log.info("Wrote %d items to %s", len(manifest), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
