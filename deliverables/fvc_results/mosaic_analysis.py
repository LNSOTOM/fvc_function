"""Windowed ONNX prediction and progress for georeferenced ENVI mosaics."""

from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

import analysis_core as core


PREVIEW_SIDE = 384


def preview_shape(height: int, width: int, max_side: int = PREVIEW_SIDE) -> tuple[int, int]:
    if min(height, width, max_side) <= 0:
        raise ValueError("Raster dimensions and preview size must be positive.")
    scale = min(1.0, max_side / max(height, width))
    return max(1, math.ceil(height * scale)), max(1, math.ceil(width * scale))


def _sample_positions(length: int, count: int) -> np.ndarray:
    return np.arange(count, dtype=np.int64) * length // count


def _read_preview(source, size: tuple[int, int]) -> np.ndarray:
    rows = _sample_positions(source.height, size[0])
    cols = _sample_positions(source.width, size[1])
    preview = np.empty((source.count, *size), dtype=source.dtypes[0])
    for index, row in enumerate(rows):
        data = source.read(window=Window(0, int(row), source.width, 1))
        preview[:, index, :] = data[:, 0, cols]
    return preview


def read_mosaic_preview(header_path: Path, max_side: int = PREVIEW_SIDE):
    header = core.parse_envi_header(header_path.read_text(errors="replace"))
    data_path = core.find_data_path(header_path)
    with rasterio.open(data_path) as source:
        shape = (source.count, source.height, source.width)
        expected = tuple(int(header[name]) for name in ("bands", "lines", "samples"))
        if shape != expected:
            raise ValueError(f"Raster shape {shape} does not match header {expected}.")
        height, width = preview_shape(source.height, source.width, max_side)
        cube = _read_preview(source, (height, width))
    return cube.astype(np.float32), header, shape


def request_key(header_path, model_path, output_path, patch_size, overlap, context_size):
    paths = (Path(path).expanduser().resolve() for path in (header_path, model_path, output_path))
    return (*paths, patch_size, overlap, context_size)


def predict_mosaic(
    session, header_path: Path, output_path: Path, *, patch_size: int, overlap: int,
    context_size: int, model_path: Path | None = None, on_window=None, cancel=None,
) -> dict[str, int]:
    """Write a full-scene GeoTIFF using majority-voted patches inside each context window."""
    if patch_size <= 0 or overlap < 0 or overlap >= patch_size:
        raise ValueError("Patch size must be positive and overlap smaller than the patch size.")
    if context_size < patch_size:
        raise ValueError("Context size must be at least the patch size.")
    header_path = Path(header_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}. Choose a new output path.")
    header = core.parse_envi_header(header_path.read_text(errors="replace"))
    data_path = core.find_data_path(header_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(data_path) as source:
        shape = (source.count, source.height, source.width)
        expected = tuple(int(header[name]) for name in ("bands", "lines", "samples"))
        if shape != expected:
            raise ValueError(f"Raster shape {shape} does not match header {expected}.")
        core.validate_onnx_input(session, source.count, patch_size)
        total = math.ceil(source.height / context_size) * math.ceil(source.width / context_size)
        counts = np.zeros(len(core.CLASS_NAMES), dtype=np.int64)
        profile = dict(
            driver="GTiff", width=source.width, height=source.height, count=1, dtype="uint8",
            crs=source.crs, transform=source.transform, nodata=255, compress="deflate",
            tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER",
        )
        with tempfile.TemporaryDirectory(prefix=f".{output_path.name}.", dir=output_path.parent) as temp:
            temporary = Path(temp) / "prediction.tif"
            with rasterio.open(temporary, "w", **profile) as destination:
                colors = {}
                for index, name in enumerate(core.CLASS_NAMES):
                    color = core.CLASS_COLORS[name].lstrip("#")
                    colors[index] = tuple(int(color[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
                colors[255] = (0, 0, 0, 0)
                destination.write_colormap(1, colors)
                destination.set_band_description(1, "FVC class prediction")
                done = 0
                for row in range(0, source.height, context_size):
                    for col in range(0, source.width, context_size):
                        if cancel is not None and cancel.is_set():
                            raise InterruptedError("Whole-orthomosaic inference was cancelled.")
                        height = min(context_size, source.height - row)
                        width = min(context_size, source.width - col)
                        window = Window(col, row, width, height)
                        first = source.read(1, window=window, masked=True)
                        first_valid = ~np.ma.getmaskarray(first) & np.isfinite(first.data)
                        if first_valid.any():
                            tile = source.read(window=window)
                            valid = np.all(source.read_masks(window=window) > 0, axis=0)
                            valid &= np.isfinite(tile).all(axis=0)
                        else:
                            valid = np.zeros((height, width), dtype=bool)
                        if valid.any():
                            tile[:, ~valid] = 0
                            classes = core.onnx_predict(session, tile, patch_size=patch_size, overlap=overlap)
                            classes[~valid] = -1
                            counts += np.bincount(classes[classes >= 0], minlength=len(core.CLASS_NAMES))
                        else:
                            classes = np.full((height, width), -1, dtype=np.int8)
                        encoded = classes.astype(np.int16)
                        encoded[encoded < 0] = 255
                        destination.write(encoded.astype(np.uint8), 1, window=window)
                        done += 1
                        if on_window is not None:
                            totals = {name: int(counts[i]) for i, name in enumerate(core.CLASS_NAMES)}
                            on_window(window, classes, done, total, totals)
                tags = {
                    "SOURCE_HEADER": str(header_path),
                    "MODEL": str(Path(model_path).expanduser().resolve()) if model_path else "",
                    "PATCH_SIZE": str(patch_size), "OVERLAP": str(overlap),
                    "CONTEXT_SIZE": str(context_size), "PROVIDER": "CPUExecutionProvider",
                }
                tags.update({f"COUNT_{name}": str(counts[i]) for i, name in enumerate(core.CLASS_NAMES)})
                destination.update_tags(**tags)
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Whole-orthomosaic inference was cancelled.")
            os.link(temporary, output_path)
    return {name: int(counts[i]) for i, name in enumerate(core.CLASS_NAMES)}


def read_mosaic_result(output_path: Path, key, shape: tuple[int, int, int], size: tuple[int, int]):
    header_path, model_path, _, patch_size, overlap, context_size = key
    expected = {
        "SOURCE_HEADER": str(header_path), "MODEL": str(model_path),
        "PATCH_SIZE": str(patch_size), "OVERLAP": str(overlap), "CONTEXT_SIZE": str(context_size),
    }
    with rasterio.open(output_path) as source:
        tags = source.tags()
        if (source.height, source.width) != shape[1:] or any(tags.get(k) != v for k, v in expected.items()):
            raise ValueError("Existing output does not match the selected mosaic, model, or patch settings.")
        values = _read_preview(source, size)[0]
        if np.any((values >= len(core.CLASS_NAMES)) & (values != 255)):
            raise ValueError("Existing output contains unsupported class values.")
        try:
            counts = {name: int(tags[f"COUNT_{name}"]) for name in core.CLASS_NAMES}
        except (KeyError, ValueError) as error:
            raise ValueError("Existing output has missing or invalid class counts.") from error
    if any(count < 0 for count in counts.values()) or sum(counts.values()) > shape[1] * shape[2]:
        raise ValueError("Existing output has invalid class counts.")
    classes = values.astype(np.int16)
    classes[values == 255] = -1
    return classes.astype(np.int8), counts


class MosaicJob:
    """Run one mosaic in a background thread and expose a consistent progress snapshot."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._cancel = threading.Event()
        self._state = "idle"
        self._key = None
        self._error = ""
        self._completed = 0
        self._total = 0
        self._counts = {name: 0 for name in core.CLASS_NAMES}
        self._preview = None

    def start(self, header_path, model_path, output_path, patch_size, overlap, context_size):
        key = request_key(header_path, model_path, output_path, patch_size, overlap, context_size)
        header_path, model_path, output_path, _, _, _ = key
        if not header_path.is_file():
            raise FileNotFoundError(f"ENVI header not found: {header_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if output_path.exists():
            raise FileExistsError(f"Output already exists: {output_path}. Choose a new output path.")
        if patch_size <= 0 or overlap < 0 or overlap >= patch_size or context_size < patch_size:
            raise ValueError("Use a positive patch size, smaller overlap, and context at least as large as the patch.")
        header = core.parse_envi_header(header_path.read_text(errors="replace"))
        shape = tuple(int(header[name]) for name in ("bands", "lines", "samples"))
        size = preview_shape(shape[1], shape[2])
        core.find_data_path(header_path)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("An orthomosaic is already running. Wait for it or cancel it first.")
            self._cancel = threading.Event()
            self._state, self._key, self._error = "running", key, ""
            self._completed = 0
            self._total = math.ceil(shape[1] / context_size) * math.ceil(shape[2] / context_size)
            self._counts = {name: 0 for name in core.CLASS_NAMES}
            self._preview = np.full(size, -1, dtype=np.int8)
            self._thread = threading.Thread(target=self._run, args=(key, shape, size), daemon=True)
            self._thread.start()

    def cancel(self) -> bool:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            self._cancel.set()
            self._state = "cancelling"
            return True

    def snapshot(self):
        with self._lock:
            return {
                "state": self._state, "key": self._key, "error": self._error,
                "completed": self._completed, "total": self._total, "counts": dict(self._counts),
                "preview": None if self._preview is None else self._preview.copy(),
            }

    def _run(self, key, shape, size):
        header_path, model_path, output_path, patch_size, overlap, context_size = key
        rows = _sample_positions(shape[1], size[0])
        cols = _sample_positions(shape[2], size[1])

        def publish(window, classes, done, total, counts):
            y, x = int(window.row_off), int(window.col_off)
            yi = np.flatnonzero((rows >= y) & (rows < y + classes.shape[0]))
            xi = np.flatnonzero((cols >= x) & (cols < x + classes.shape[1]))
            with self._lock:
                if self._preview is None:
                    raise RuntimeError("Mosaic preview was not initialized.")
                self._preview[np.ix_(yi, xi)] = classes[np.ix_(rows[yi] - y, cols[xi] - x)]
                self._completed, self._total, self._counts = done, total, counts

        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = min(4, os.cpu_count() or 1)
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
            predict_mosaic(
                session, header_path, output_path, patch_size=patch_size, overlap=overlap,
                context_size=context_size, model_path=model_path, on_window=publish, cancel=self._cancel,
            )
        except InterruptedError:
            with self._lock:
                self._state = "cancelled"
        except Exception as error:
            logging.exception("Whole-orthomosaic inference failed")
            with self._lock:
                self._state, self._error = "failed", f"{type(error).__name__}: {error}"
        else:
            with self._lock:
                self._state = "completed"
