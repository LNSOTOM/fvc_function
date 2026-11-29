"""Pure helpers for the live analysis notebook: ENVI I/O, indices, inference."""

from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np

CLASS_NAMES = ("BE", "NPV", "PV")  # index order used by the trained models
CLASS_COLORS = {"BE": "#dae22f", "NPV": "#6332ea", "PV": "#e346ee"}

ENVI_DTYPES = {
    1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8",
    12: "u2", 13: "u4", 14: "i8", 15: "u8",
}

# Indices, nearest bands, and descriptions reported in Results, Table spectral_indices.
PAPER_INDICES = {
    "kNDVI": (
        (842, 668),
        "tanh(NDVI²), NDVI = (R842 − R668) / (R842 + R668)",
        "Greenness and photosynthetic activity.",
    ),
    "NDRE": (
        (842, 717),
        "(R842 − R717) / (R842 + R717)",
        "Red-edge response.",
    ),
    "PSRI": (
        (668, 560, 842),
        "(R668 − R560) / R842",
        "Pigment transition and senescence-sensitive response.",
    ),
    "MSI": (
        (1597, 861),
        "R1597 / R861",
        "SWIR–NIR moisture-sensitive contrast.",
    ),
    "BSI": (
        (1597, 668, 861, 480),
        "((R1597 + R668) − (R861 + R480)) / ((R1597 + R668) + (R861 + R480))",
        "Exposed substrate.",
    ),
}


def parse_envi_header(text: str) -> dict:
    """Parse an ENVI header into a dict of lower-case keys and string/list values."""
    if not text.lstrip().upper().startswith("ENVI"):
        raise ValueError("Not an ENVI header: first line must be 'ENVI'.")
    header, key, buffer = {}, None, None
    for line in text.splitlines()[1:]:
        if buffer is not None:
            buffer += " " + line.strip()
            if "}" in line:
                header[key] = _envi_value(buffer)
                buffer = None
            continue
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        key = key.lower()
        if value.startswith("{") and "}" not in value:
            buffer = value
        else:
            header[key] = _envi_value(value)
    for required in ("samples", "lines", "bands", "data type"):
        if required not in header:
            raise ValueError(f"ENVI header is missing '{required}'.")
    return header


def _envi_value(value: str):
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        return [item.strip().strip('"') for item in value[1:-1].split(",") if item.strip()]
    return value


def wavelengths(header: dict) -> np.ndarray:
    """Band centre wavelengths (nm) from 'wavelength' or from '(… nanometres)' band names."""
    bands = int(header["bands"])
    if "wavelength" in header and len(header["wavelength"]) == bands:
        values = np.array([float(v) for v in header["wavelength"]])
        if str(header.get("wavelength units", "nm")).lower().startswith("micro"):
            values *= 1000.0
        return values
    names = header.get("band names", [])
    found = [re.search(r"([\d.]+)\s*(?:nm|nanometres|nanometers)", n) for n in names]
    if len(names) == bands and all(found):
        return np.array([float(m.group(1)) for m in found])
    return np.arange(bands, dtype=float)


def read_envi(header_text: str, data: bytes | str | Path) -> tuple[np.ndarray, dict]:
    """Return a (bands, lines, samples) cube from header text and raw bytes or a file path."""
    header = parse_envi_header(header_text)
    samples, lines, bands = (int(header[k]) for k in ("samples", "lines", "bands"))
    code = int(header["data type"])
    if code not in ENVI_DTYPES:
        raise ValueError(f"Unsupported ENVI data type {code}.")
    dtype = np.dtype(ENVI_DTYPES[code]).newbyteorder(
        ">" if str(header.get("byte order", "0")) == "1" else "<"
    )
    offset = int(header.get("header offset", 0))
    count = samples * lines * bands
    if isinstance(data, (str, Path)):
        flat = np.fromfile(data, dtype=dtype, count=count, offset=offset)
    else:
        flat = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
    if flat.size != count:
        raise ValueError(f"Data holds {flat.size} values; header expects {count}.")
    interleave = str(header.get("interleave", "bsq")).lower()
    if interleave == "bsq":
        cube = flat.reshape(bands, lines, samples)
    elif interleave == "bil":
        cube = flat.reshape(lines, bands, samples).transpose(1, 0, 2)
    elif interleave == "bip":
        cube = flat.reshape(lines, samples, bands).transpose(2, 0, 1)
    else:
        raise ValueError(f"Unsupported interleave '{interleave}'.")
    return np.ascontiguousarray(cube).astype(np.float32), header


def find_data_path(header_path: Path) -> Path:
    """Locate the binary that pairs with an ENVI header (.dat/.bin/.img/no extension)."""
    for candidate in (header_path.with_suffix(s) for s in (".dat", ".bin", ".img", ".raw", "")):
        if candidate != header_path and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No data file found next to {header_path}.")


def nearest_band(wl: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(wl - target)))


def valid_mask(cube: np.ndarray, header: dict) -> np.ndarray:
    ignore = header.get("data ignore value")
    mask = np.isfinite(cube).all(axis=0)
    if ignore is not None:
        mask &= ~(cube == float(ignore)).all(axis=0)
    return mask


def normalized_difference(cube: np.ndarray, wl: np.ndarray, a_nm: float, b_nm: float) -> np.ndarray:
    a, b = cube[nearest_band(wl, a_nm)], cube[nearest_band(wl, b_nm)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / (a + b)
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def paper_spectral_index(cube: np.ndarray, wl: np.ndarray, name: str) -> np.ndarray:
    """Calculate one of the five spectral indices defined in the Results section."""
    if name not in PAPER_INDICES:
        raise ValueError(f"Unknown paper spectral index {name!r}; choose from {tuple(PAPER_INDICES)}.")
    bands = PAPER_INDICES[name][0]
    reflectance = [cube[nearest_band(wl, band)] for band in bands]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if name == "kNDVI":
            nir, red = reflectance
            ndvi = (nir - red) / (nir + red)
            result = np.tanh(ndvi**2)
        elif name == "NDRE":
            nir, red_edge = reflectance
            result = (nir - red_edge) / (nir + red_edge)
        elif name == "PSRI":
            red, green, nir = reflectance
            result = (red - green) / nir
        elif name == "MSI":
            swir, nir = reflectance
            result = swir / nir
        else:
            swir, red, nir, blue = reflectance
            numerator = (swir + red) - (nir + blue)
            result = numerator / ((swir + red) + (nir + blue))
    return np.where(np.isfinite(result), result, np.nan).astype(np.float32)


def stretch(band: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    finite = band[np.isfinite(band)]
    if finite.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    lo, hi = np.percentile(finite, [low, high])
    scaled = (band - lo) / max(hi - lo, 1e-9)
    return (np.clip(np.nan_to_num(scaled), 0, 1) * 255).astype(np.uint8)


def rgb_composite(cube: np.ndarray, bands: tuple[int, int, int]) -> np.ndarray:
    return np.dstack([stretch(cube[b]) for b in bands])


_RAMP = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)


def colorize(values: np.ndarray, vmin: float = -1, vmax: float = 1) -> np.ndarray:
    """Map a 2-D array to RGB with a viridis-like ramp; NaN becomes grey."""
    t = np.clip((np.nan_to_num(values, nan=vmin) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    pos = t * (len(_RAMP) - 1)
    lo = np.floor(pos).astype(int).clip(0, len(_RAMP) - 2)
    frac = (pos - lo)[..., None]
    rgb = (_RAMP[lo] * (1 - frac) + _RAMP[lo + 1] * frac).astype(np.uint8)
    rgb[~np.isfinite(values)] = 160
    return rgb


def class_rgb(classes: np.ndarray) -> np.ndarray:
    palette = np.array([[int(CLASS_COLORS[n][i:i + 2], 16) for i in (1, 3, 5)] for n in CLASS_NAMES],
                       dtype=np.uint8)
    rgb = palette[np.clip(classes, 0, len(CLASS_NAMES) - 1)]
    rgb[classes < 0] = 0
    return rgb


def blend(base: np.ndarray, overlay: np.ndarray, opacity: float) -> np.ndarray:
    return (base * (1 - opacity) + overlay * opacity).astype(np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array as PNG without Pillow."""
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def rule_classes(ndvi: np.ndarray, ndii: np.ndarray, pv_min: float, npv_ndii_min: float,
                 valid: np.ndarray) -> np.ndarray:
    """Transparent index-threshold heuristic (not the paper's CNN): PV, then NPV vs BE."""
    classes = np.where(ndvi >= pv_min, 2, np.where(ndii >= npv_ndii_min, 1, 0)).astype(np.int8)
    classes[~valid] = -1
    return classes


def prepare_model_input(cube: np.ndarray) -> np.ndarray:
    """Match inference_FVCmapping.py: scale 0..1 floats ×10000, round/clip to int16 range."""
    if np.issubdtype(cube.dtype, np.floating):
        finite = cube[np.isfinite(cube)]
        if finite.size and finite.min() >= -0.2 and finite.max() <= 1.5:
            cube = cube * 10000.0
    info = np.iinfo(np.int16)
    cube = np.nan_to_num(cube, nan=0.0, posinf=info.max, neginf=info.min)
    return np.clip(np.rint(cube), info.min, info.max).astype(np.float32)


def validate_onnx_input(session, bands: int, patch_size: int | None):
    model_input = session.get_inputs()[0]
    shape = model_input.shape
    if len(shape) != 4:
        raise ValueError(f"Model expects a four-dimensional input; got {shape}.")
    channels = shape[1] if isinstance(shape[1], int) else bands
    if channels != bands:
        raise ValueError(f"Model expects {channels} bands; input has {bands}.")
    if patch_size is not None:
        if patch_size <= 0:
            raise ValueError("Patch size must be positive.")
        if any(isinstance(size, int) and size != patch_size for size in shape[2:]):
            raise ValueError(f"Patch size {patch_size} conflicts with fixed model input {shape[2:]}.")
    return model_input, shape, channels


def onnx_predict(
    session, cube: np.ndarray, patch_size: int | None = None, overlap: int = 0,
) -> np.ndarray:
    """Predict tiles, combining overlapping class predictions by majority vote."""
    model_input, shape, channels = validate_onnx_input(session, cube.shape[0], patch_size)
    _, height, width = cube.shape
    th = patch_size or (shape[2] if isinstance(shape[2], int) else height)
    tw = patch_size or (shape[3] if isinstance(shape[3], int) else width)
    if overlap < 0 or overlap >= min(th, tw):
        raise ValueError("Patch overlap must be non-negative and smaller than the patch size.")

    def starts(length: int, size: int):
        if overlap == 0:
            return range(0, length, size)
        positions = list(range(0, max(length - size + 1, 1), size - overlap))
        final = max(length - size, 0)
        if positions[-1] != final:
            positions.append(final)
        return positions

    data = prepare_model_input(cube)
    votes = np.zeros((len(CLASS_NAMES), height, width), dtype=np.uint32)
    for y in starts(height, th):
        for x in starts(width, tw):
            tile = np.zeros((1, channels, th, tw), dtype=np.float32)
            part = data[:, y:y + th, x:x + tw]
            tile[0, :, :part.shape[1], :part.shape[2]] = part
            logits = session.run(None, {model_input.name: tile})[0]
            if logits.shape != (1, len(CLASS_NAMES), th, tw):
                raise ValueError(f"Unexpected ONNX output shape: {logits.shape}.")
            pred = np.argmax(logits, axis=1)[0][:part.shape[1], :part.shape[2]]
            for class_index in range(len(CLASS_NAMES)):
                votes[class_index, y:y + part.shape[1], x:x + part.shape[2]] += pred == class_index
    return np.argmax(votes, axis=0).astype(np.int8)


def class_fractions(classes: np.ndarray) -> dict[str, float]:
    valid = classes >= 0
    total = max(int(valid.sum()), 1)
    return {name: float((classes[valid] == i).sum()) / total for i, name in enumerate(CLASS_NAMES)}


_NUMBER = re.compile(r"[-+]?\d*\.?\d+")


def parse_metric(text: str) -> tuple[float | None, float | None]:
    """'0.466 ± 0.055' → (0.466, 0.055); '0.496 (+0.148)' → (0.496, None); text → (None, None)."""
    numbers = _NUMBER.findall(str(text).replace("–", "-"))
    if not numbers or not re.match(r"\s*[-+]?\d*\.?\d", str(text)):
        return None, None
    spread = float(numbers[1]) if "±" in str(text) and len(numbers) > 1 else None
    return float(numbers[0]), spread


def table_long(rows: list[dict], label_columns: list[str]) -> list[dict]:
    """Melt paper table rows into (label, metric, value, sd) records for numeric cells."""
    records = []
    for row in rows:
        label = " | ".join(str(row[c]) for c in label_columns)
        for column, cell in row.items():
            if column in label_columns:
                continue
            value, sd = parse_metric(cell)
            if value is not None:
                records.append({"label": label, "metric": column, "value": value, "sd": sd})
    return records
