
#%%
#!/usr/bin/env python3
"""Clip predictor and mask tiles into an annotated grid (FX10 256 grid shapefile).

This is a thin runner around:
  phase_1_image_processing/step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/
    2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py

It uses the original grid shapefile (with fields `id` and `annotated`) and writes
outputs named by the grid `id`.

Important:
    - Output filenames always use the *grid shapefile* `id` (e.g. 10031), not the
        source raster tile id (e.g. 96).

Outputs:
    - Multispectral predictors (GeoTIFF):  tiles_multispectral_<grid_id>.tif
    - Multispectral masks (GeoTIFF):       mask_tiles_multispectral_<grid_id>.tif
    - FX10 predictors (ENVI):              tiles_hyperspectral_<grid_id>.dat (+.hdr)
    - FX17 predictors (ENVI):              tiles_hyperspectral_<grid_id>.dat (+.hdr)
    - FX10 masks (GeoTIFF):                mask_tiles_hyperspectral_<grid_id>.tif
    - FX17 masks (GeoTIFF):                mask_tiles_hyperspectral_<grid_id>.tif

All outputs preserve input dtype unless `output_type` is explicitly set.

Clip modes:
        - fixed256: keep native raster resolution and export 256x256 crops centered on the
            annotated grid geometry. This is the recommended mode for model training.
        - extent: clip exactly to the shapefile footprint, so output pixel size depends on
            raster resolution and polygon extent.

Set with:
        CLIP_MODE=fixed256
        CLIP_MODE=extent
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from osgeo import gdal

_CLIPPER_PATH = Path(__file__).resolve().parents[1] / (
    "step_2_orthomosaic_to_tiling/c_tiling_3072_multispec/"
    "2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py"
)


def _load_clipper_module():
    spec = importlib.util.spec_from_file_location("multispec_3072_to_256_clipper", str(_CLIPPER_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load clipper module from {_CLIPPER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    clipper = _load_clipper_module()

    input_raster_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/"
        "multispec/res_05/raw/tiles_multispectral"
    )
    clip_grid_shapefile_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/pv_class/"
        "annotations/gridding/grid_annotation_hyspecFX10_256.shp"
    )
    output_raster_folder = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/multispec/10bands"
    )

    input_fx10_envi_tiles = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/"
        "FX10_420_950_envi"
    )
    output_fx10_tiles_256 = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/hyspec/FX10"
    )

    input_fx17_envi_tiles = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_3072/hyspec/"
        "FX17_951_1600_envi"
    )
    output_fx17_tiles_256 = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/predictors/tiles_256/hyspec/FX17"
    )

    input_mask_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/"
        "mask_fvc_noshadow/inference_1cm/downsample_5cm_mode_multispec"
    )
    output_mask_folder = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/"
        "mask_fvc_noshadow/multispec"
    )

    # Hyperspectral-aligned masks (typically downsampled to match FX10/FX17 resolution)
    input_mask_fx10_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/"
        "mask_fvc_noshadow/inference_1cm/downsample_10cm_mode_fx10"
    )
    output_mask_fx10_folder = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/"
        "mask_fvc_noshadow/FX10"
    )

    input_mask_fx17_path = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/"
        "mask_fvc_noshadow/inference_1cm/downsample_10cm_mode_fx17"
    )
    output_mask_fx17_folder = (
        "/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_256/"
        "mask_fvc_noshadow/FX17"
    )

    grid_id_field = "id"
    annotated_field = "annotated"
    annotated_value = 1
    filter_grid_shp_path = None

    clip_mode = os.getenv("CLIP_MODE", "fixed256").strip().lower()
    if clip_mode not in {"fixed256", "extent"}:
        raise ValueError(f"Unsupported CLIP_MODE={clip_mode!r}. Use 'fixed256' or 'extent'.")

    fixed_output_size = 256 if clip_mode == "fixed256" else None
    predictor_fill_value = 0 if fixed_output_size is not None else None
    mask_fill_value = -1 if fixed_output_size is not None else None

    print(
        f"Clip mode: {clip_mode} "
        f"(fixed_output_size={fixed_output_size if fixed_output_size is not None else 'shapefile extent'})"
    )

    os.makedirs(output_raster_folder, exist_ok=True)
    os.makedirs(output_mask_folder, exist_ok=True)
    os.makedirs(output_fx10_tiles_256, exist_ok=True)
    os.makedirs(output_fx17_tiles_256, exist_ok=True)
    os.makedirs(output_mask_fx10_folder, exist_ok=True)
    os.makedirs(output_mask_fx17_folder, exist_ok=True)

    # 1) Predictors (multispectral tiles -> 256 tiles)
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_raster_path,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_raster_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        # Preserve multispectral predictor dtype (do not force Float32)
        output_type=None,
        output_prefix="tiles_multispectral",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=predictor_fill_value,
    )

    # 2) Masks (multispec-derived FVC masks -> 256 tiles)
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_mask_path,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_mask_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        # Preserve the input mask datatype (do not force Float32)
        output_type=None,
        output_prefix="mask_tiles_multispectral",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=mask_fill_value,
    )

    # 3) Hyperspectral predictors (FX10 ENVI tiles -> 256 tiles), preserve ENVI format + dtype
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_fx10_envi_tiles,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_fx10_tiles_256,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        output_type=None,
        output_prefix="tiles_hyperspectral",
        output_format="ENVI",
        output_extension=".dat",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=predictor_fill_value,
    )

    # 4) Hyperspectral predictors (FX17 ENVI tiles -> 256 tiles), preserve ENVI format + dtype
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_fx17_envi_tiles,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_fx17_tiles_256,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        output_type=None,
        output_prefix="tiles_hyperspectral",
        output_format="ENVI",
        output_extension=".dat",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=predictor_fill_value,
    )

    # 5) Masks aligned to FX10 (GeoTIFF), preserve input dtype
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_mask_fx10_path,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_mask_fx10_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        output_type=None,
        output_prefix="mask_tiles_hyperspectral",
        output_format="GTiff",
        output_extension=".tif",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=mask_fill_value,
    )

    # 6) Masks aligned to FX17 (GeoTIFF), preserve input dtype
    clipper.clip_raster_by_annotated_grid(
        input_raster_path=input_mask_fx17_path,
        clip_grid_shp_path=clip_grid_shapefile_path,
        output_raster_folder=output_mask_fx17_folder,
        grid_id_field=grid_id_field,
        annotated_field=annotated_field,
        annotated_value=annotated_value,
        filter_grid_shp_path=filter_grid_shp_path,
        output_type=None,
        output_prefix="mask_tiles_hyperspectral",
        output_format="GTiff",
        output_extension=".tif",
        fixed_output_size=fixed_output_size,
        fixed_output_fill_value=mask_fill_value,
    )


if __name__ == "__main__":
    main()

# %%
