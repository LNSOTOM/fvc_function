"""Build reference grids and clip georeferenced orthomosaics."""

import json
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window, bounds


def _check_raster(raster):
    if raster.crs is None:
        raise ValueError(f"Raster has no CRS: {raster.name}")
    affine = raster.transform
    if affine.b != 0 or affine.d != 0 or affine.a <= 0 or affine.e >= 0:
        raise ValueError(f"Expected a north-up raster: {raster.name}")


def build_reference_grid(raster_path, tile_size: int, *, start_id: int = 1) -> dict:
    """Create a row-major grid of full square tiles on the source raster."""
    if tile_size <= 0:
        raise ValueError("Tile size must be positive")
    with rasterio.open(raster_path) as raster:
        _check_raster(raster)
        columns, rows = raster.width // tile_size, raster.height // tile_size
        if not columns or not rows:
            raise ValueError("The raster does not contain one full tile")
        tiles = {}
        for row in range(rows):
            for column in range(columns):
                tile_id = str(start_id + row * columns + column)
                window = Window(column * tile_size, row * tile_size, tile_size, tile_size)
                tiles[tile_id] = list(bounds(window, raster.transform))
        return {"crs": raster.crs.to_string(), "tiles": tiles}


def reference_grid_from_tiles(reference_tiles: Mapping) -> dict:
    """Import existing raster footprints without changing their tile IDs."""
    if not reference_tiles:
        raise ValueError("Supply at least one reference tile")
    crs = None
    tiles = {}
    for tile_id, path in reference_tiles.items():
        with rasterio.open(path) as raster:
            _check_raster(raster)
            if crs is not None and raster.crs != crs:
                raise ValueError("All reference tiles must use the same CRS")
            crs = raster.crs
            tiles[str(tile_id)] = list(raster.bounds)
    return {"crs": crs.to_string(), "tiles": tiles}


def _read_grid(grid):
    return json.loads(Path(grid).read_text()) if isinstance(grid, (str, os.PathLike)) else grid


def _select_tiles(grid, tile_ids):
    available = grid["tiles"]
    ids = list(available) if tile_ids is None else list(dict.fromkeys(map(str, tile_ids)))
    if not ids:
        raise ValueError("Choose at least one tile")
    if missing := [tile_id for tile_id in ids if tile_id not in available]:
        raise ValueError(f"Unknown tile IDs: {', '.join(missing)}")
    return {tile_id: available[tile_id] for tile_id in ids}


def _pixel_count(extent, resolution):
    pixels = extent / resolution
    size = round(pixels)
    if size < 1 or not math.isclose(pixels, size, rel_tol=0, abs_tol=1e-5):
        raise ValueError("Output resolution must divide both tile dimensions exactly")
    return size


@dataclass(frozen=True)
class PairedPatch:
    """Predictor and label arrays from a shared window on a parent tile."""

    tile_id: str
    window: Window
    transform: Affine
    image: np.ma.MaskedArray
    mask: np.ma.MaskedArray


def iter_paired_patches(
    predictor_path, mask_path, *, tile_id: str | int, patch_size: int, stride: int,
    min_valid_fraction: float = 0.0,
) -> Iterator[PairedPatch]:
    """Read full patch windows in row-major order without resampling.

    The predictor is returned in band-first order. Pixels invalid in the
    predictor or reference are masked in the returned labels. Use the
    parent tile ID to assign every patch from a tile to the same split.
    """
    if patch_size <= 0 or not 0 < stride <= patch_size:
        raise ValueError("Use a positive patch size and a stride between 1 and the patch size")
    if not 0 <= min_valid_fraction <= 1:
        raise ValueError("Minimum valid fraction must be between 0 and 1")
    with rasterio.open(predictor_path) as predictor, rasterio.open(mask_path) as labels:
        _check_raster(predictor)
        _check_raster(labels)
        if (labels.count != 1 or predictor.shape != labels.shape or predictor.crs != labels.crs
                or not predictor.transform.almost_equals(labels.transform, precision=1e-9)):
            raise ValueError("The single-band mask must match the predictor grid")
        for raster in (predictor, labels):
            recorded_id = raster.tags().get("parent_tile_id")
            if recorded_id is not None and recorded_id != str(tile_id):
                raise ValueError(f"Tile ID {tile_id!r} does not match {raster.name}")
        if patch_size > min(predictor.shape):
            raise ValueError("Patch size exceeds the predictor dimensions")

        for row in range(0, predictor.height - patch_size + 1, stride):
            for col in range(0, predictor.width - patch_size + 1, stride):
                window = Window(col, row, patch_size, patch_size)
                image = np.ma.masked_invalid(predictor.read(window=window, masked=True))
                mask = np.ma.masked_invalid(labels.read(1, window=window, masked=True))
                invalid = np.ma.getmaskarray(image).any(axis=0) | np.ma.getmaskarray(mask) | (mask.data == -1)
                if np.count_nonzero(~invalid) / invalid.size < min_valid_fraction:
                    continue
                yield PairedPatch(str(tile_id), window, predictor.window_transform(window),
                                  image, np.ma.array(mask.data, mask=invalid))


def _band_metadata(source, bands):
    envi = source.tags(ns="ENVI")
    wavelengths = envi.get("wavelength", "").strip("{}").split(",")
    units = envi.get("wavelength_units")
    for band in bands:
        tags = source.tags(band)
        if len(wavelengths) == source.count:
            tags.setdefault("wavelength", wavelengths[band - 1].strip())
            if units:
                tags.setdefault("wavelength_units", units)
        yield source.descriptions[band - 1], tags


def band_statistics(
    rasters: Sequence, *, scale_factor: float = 1.0, percentiles: Sequence[float] = (2, 98),
) -> list[dict]:
    """Pool valid pixels per band across tiles with the same predictor order."""
    if not rasters or not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("Supply predictor rasters and a finite positive scale factor")
    if any(not 0 <= value <= 100 for value in percentiles):
        raise ValueError("Percentiles must be between 0 and 100")
    with ExitStack() as files:
        sources = [files.enter_context(rasterio.open(path)) for path in rasters]
        reference = sources[0]
        if any(source.count != reference.count for source in sources):
            raise ValueError("All predictor rasters must have the same band count and order")
        statistics = []
        for band in reference.indexes:
            pixels = np.concatenate([source.read(band, masked=True).compressed() for source in sources])
            values = pixels[np.isfinite(pixels)].astype(np.float64) / scale_factor
            row = {"band": band, "valid_pixels": int(values.size)}
            if values.size:
                row.update(min=float(values.min()), max=float(values.max()),
                           mean=float(values.mean()), std=float(values.std()))
                row["percentiles"] = dict(zip(percentiles, map(float, np.percentile(values, percentiles))))
            else:
                row.update(min=None, max=None, mean=None, std=None, percentiles=dict.fromkeys(percentiles))
            statistics.append(row)
    return statistics


def stack_predictor_bands(inputs: Sequence[tuple], output_path) -> Path:
    """Stack selected one-based bands in input order on an already aligned grid."""
    if not inputs:
        raise ValueError("Supply at least one (raster, bands) pair")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    with ExitStack() as files:
        inputs = [(files.enter_context(rasterio.open(path)), list(bands)) for path, bands in inputs]
        reference = inputs[0][0]
        for source, bands in inputs:
            _check_raster(source)
            if not bands or not set(bands).issubset(source.indexes):
                raise ValueError("Band indices must be between 1 and the source band count")
            if (source.crs != reference.crs or source.shape != reference.shape
                    or not source.transform.almost_equals(reference.transform, precision=1e-9)):
                raise ValueError("Align all input rasters to the same grid before stacking")
            nodata_pair = (source.nodata, reference.nodata)
            both_nan = all(value is not None and math.isnan(value) for value in nodata_pair)
            if source.nodata != reference.nodata and not both_nan:
                raise ValueError("All input rasters must use the same NoData value")
            if any(source.dtypes[band - 1] != reference.dtypes[0] for band in bands):
                raise ValueError("Selected bands must use the same raster dtype")

        profile = {
            "driver": "GTiff", "crs": reference.crs, "transform": reference.transform,
            "width": reference.width, "height": reference.height,
            "count": sum(len(bands) for _, bands in inputs), "dtype": reference.dtypes[0],
            "nodata": reference.nodata, "compress": "deflate", "tiled": True,
            "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_path.parent) as staging, rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            temporary = Path(staging) / output_path.name
            with rasterio.open(temporary, "w", **profile) as output:
                first = 1
                for source, bands in inputs:
                    for band, (description, tags) in enumerate(_band_metadata(source, bands), first):
                        if description:
                            output.set_band_description(band, description)
                        output.update_tags(band, **tags)
                    first += len(bands)
                output.scales = tuple(source.scales[band - 1] for source, bands in inputs for band in bands)
                output.offsets = tuple(source.offsets[band - 1] for source, bands in inputs for band in bands)
                for _, window in output.block_windows():
                    valid = np.ones((int(window.height), int(window.width)), dtype=bool)
                    first = 1
                    for source, bands in inputs:
                        data = source.read(bands, window=window, masked=True)
                        last = first + len(bands)
                        output.write(data.data, indexes=list(range(first, last)), window=window)
                        valid &= ~np.ma.getmaskarray(data).any(axis=0)
                        first = last
                    output.write_mask(valid, window=window)
            os.link(temporary, output_path)
    return output_path


def clip_orthomosaic(
    raster_path,
    grid,
    output_dir,
    *,
    resolution: float,
    tile_ids: Sequence | None = None,
    bands: Sequence[int] | None = None,
    prefix: str = "tile",
    resampling: str = "nearest",
) -> list[Path]:
    """Export reference footprints as GeoTIFFs, retaining all bands by default.

    The grid is a manifest dict or the path to its JSON file. Resolution uses
    the grid CRS units, and band numbers use one-based raster indexing.
    """
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Output resolution must be finite and positive")
    if resampling not in {"nearest", "bilinear", "cubic"}:
        raise ValueError("Choose nearest, bilinear, or cubic resampling")
    grid = _read_grid(grid)
    crs = CRS.from_user_input(grid["crs"])
    tiles = _select_tiles(grid, tile_ids)
    output_dir = Path(output_dir)
    jobs = []
    for tile_id, (left, bottom, right, top) in tiles.items():
        name = f"{prefix}-{tile_id}.tif"
        if Path(name).name != name or "\\" in name:
            raise ValueError("Tile IDs and the prefix must not contain path separators")
        width = _pixel_count(right - left, resolution)
        height = _pixel_count(top - bottom, resolution)
        jobs.append((tile_id, output_dir / name, width, height, from_bounds(left, bottom, right, top, width, height)))
    if existing := next((path for _, path, *_ in jobs if path.exists()), None):
        raise FileExistsError(existing)

    with rasterio.open(raster_path) as source:
        _check_raster(source)
        selected = list(source.indexes if bands is None else bands)
        if not selected or not set(selected).issubset(source.indexes):
            raise ValueError("Band indices must be between 1 and the raster band count")
        envi = source.tags(ns="ENVI")
        raster_tags = source.tags()
        if scale_factor := envi.get("reflectance_scale_factor"):
            raster_tags.setdefault("reflectance_scale_factor", scale_factor)
        add_alpha = source.nodata is None and ColorInterp.alpha not in source.colorinterp
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as staging, rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            for tile_id, target, width, height, affine in jobs:
                temporary = Path(staging) / target.name
                with WarpedVRT(
                    source, crs=crs, transform=affine, width=width, height=height,
                    resampling=Resampling[resampling], add_alpha=add_alpha,
                ) as warped:
                    with rasterio.open(
                        temporary, "w", driver="GTiff", crs=crs, transform=affine,
                        width=width, height=height, count=len(selected), dtype=source.dtypes[0],
                        nodata=source.nodata, compress="deflate",
                    ) as output:
                        output.write(warped.read(selected))
                        if source.nodata is None:
                            alpha_band = warped.colorinterp.index(ColorInterp.alpha) + 1
                            output.write_mask(warped.read(alpha_band) > 0)
                        output.scales = tuple(source.scales[i - 1] for i in selected)
                        output.offsets = tuple(source.offsets[i - 1] for i in selected)
                        output.update_tags(**(raster_tags | {"parent_tile_id": tile_id}))
                        for out_band, (description, tags) in enumerate(_band_metadata(source, selected), 1):
                            if description:
                                output.set_band_description(out_band, description)
                            output.update_tags(out_band, **tags)
                os.link(temporary, target)
                temporary.unlink()
    return [target for _, target, *_ in jobs]


def plot_reference_grid(
    raster_path, grid, output_path, *, bands: Sequence[int], tile_ids: Sequence | None = None,
):
    """Plot the orthomosaic with reference footprints using three RGB bands."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if len(bands) != 3:
        raise ValueError("Supply three display bands in red, green, blue order")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    grid = _read_grid(grid)
    tiles = _select_tiles(grid, tile_ids)
    left = min(box[0] for box in tiles.values())
    bottom = min(box[1] for box in tiles.values())
    right = max(box[2] for box in tiles.values())
    top = max(box[3] for box in tiles.values())
    aspect = (right - left) / (top - bottom)
    width, height = max(1, round(1000 * min(1, aspect))), max(1, round(1000 * min(1, 1 / aspect)))
    affine = from_bounds(left, bottom, right, top, width, height)
    channels = np.full((height, width, 3), np.nan, dtype=np.float32)
    with rasterio.open(raster_path) as source:
        _check_raster(source)
        if not set(bands).issubset(source.indexes):
            raise ValueError("Display bands are outside the raster band range")
        for channel, band in enumerate(bands):
            reproject(
                rasterio.band(source, band), channels[..., channel],
                dst_transform=affine, dst_crs=grid["crs"], dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
    valid = np.isfinite(channels).all(axis=2)
    if not valid.any():
        raise ValueError("The orthomosaic has no valid data within the selected tiles")
    low, high = np.percentile(channels[valid], (2, 98), axis=0)
    rgb = np.clip((channels - low) / np.maximum(high - low, 1e-12), 0, 1)
    rgb[~valid] = 0.94
    figure, ax = plt.subplots(figsize=(8, 7))
    try:
        ax.imshow(rgb, extent=(left, right, bottom, top))
        for tile_id, (west, south, east, north) in tiles.items():
            ax.add_patch(Rectangle((west, south), east - west, north - south, fill=False, edgecolor="white"))
            if len(tiles) <= 40:
                ax.text((west + east) / 2, (south + north) / 2, tile_id, ha="center", va="center",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set(xlabel="Grid X", ylabel="Grid Y")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_path
