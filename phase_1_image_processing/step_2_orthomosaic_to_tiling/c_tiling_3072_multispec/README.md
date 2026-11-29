# Step 2.2 — Clip rasters by annotated grid (3072 → FX10 256-grid crops)

This folder contains the scripts used to clip tiled rasters (predictors and masks) using an **existing grid shapefile** (typically with fields `id` and `annotated`).

Key idea: **output filenames are derived from the grid shapefile `id`**, not from the source raster filename.
So if the grid feature has `id = 10031`, the output will be `..._10031.tif` (or `..._10031.dat` for ENVI).

## Scripts in this folder

### 1) `2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling.py`
General-purpose clipper that supports both GeoTIFF and ENVI inputs/outputs.

Typical use:
- You have a grid shapefile (e.g. 256-grid) and want to clip a raster by each annotated polygon.
- You want ENVI output and need to preserve ENVI spectral header fields (wavelength/band names/etc).

Notes:
- Uses GDAL/OGR.
- Can write **ENVI** and will attempt to copy over key spectral metadata into the output `.hdr`.

### 2) `2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_envi.py`
ENVI-focused variant of the clipper.

Typical use:
- Your source data is hyperspectral stored as ENVI (e.g. `.dat` + `.hdr`).
- You want ENVI outputs and want to keep spectral metadata consistent.

### 3) `2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_256m.py`
Deterministic, folder-friendly clipper used as the backend for the 3072→256 runner.

Typical use:
- You have a folder of input tiles and a grid shapefile, and you want deterministic output ordering.
- Supports **GeoTIFF** and **ENVI data files** (`.dat`/`.img`) as inputs.
- Supports output naming via `output_prefix`.

Important parameters:
- `grid_id_field`: field name for the numeric id (usually `id`).
- `annotated_field` / `annotated_value`: filter features (usually `annotated = 1`).
- `output_prefix`: controls naming, e.g. `tiles_multispectral` → `tiles_multispectral_<grid_id>.tif`.
- `output_type=None`: preserves input dtype (recommended for masks and often predictors).
- `output_format` / `output_extension`:
  - GeoTIFF: `output_format="GTiff"`, `output_extension=".tif"`
  - ENVI: `output_format="ENVI"`, `output_extension=".dat"` (writes `.dat` + `.hdr`)

## Recommended: “256 crop” runner (end-to-end predictors + masks)

Use the runner:
- [phase_1_image_processing/utils/run_clip_multispec_3072_to_256_fx10grid.py](../../utils/run_clip_multispec_3072_to_256_fx10grid.py)

What it does (current configuration in the script):
- Clips multispectral predictors → `tiles_multispectral_<grid_id>.tif`
- Clips multispectral masks → `mask_tiles_multispectral_<grid_id>.tif`
- Clips FX10 hyperspectral predictors (ENVI) → `tiles_hyperspectral_<grid_id>.dat` (+`.hdr`)
- Clips FX17 hyperspectral predictors (ENVI) → `tiles_hyperspectral_<grid_id>.dat` (+`.hdr`)
- Clips FX10 masks → `mask_tiles_hyperspectral_<grid_id>.tif`
- Clips FX17 masks → `mask_tiles_hyperspectral_<grid_id>.tif`

All outputs are clipped to the grid polygons from:
- `.../grid_annotation_hyspecFX10_256.shp`

### Run

From the repo root:

```bash
/home/nvidia/micromamba/envs/fvc_function/bin/python \
  phase_1_image_processing/utils/run_clip_multispec_3072_to_256_fx10grid.py
```

## 3072 ENVI clip then hyperspectral subset

For the 3072-pixel hyperspectral workflow, first clip the orthomosaic/mosaic to ENVI tiles, then run the band-range subset.

### Step 1: clip the ENVI hyperspectral tiles

Use:
- [2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_envi.py](2_2_clip_shp_gridAnnotation_MULTISPECTRALsampling_envi.py)

This script can write:
- FX10 ENVI tiles to `.../inputs/predictors/tiles_3072/hyspec/FX10_envi`
- FX17 ENVI tiles to `.../inputs/predictors/tiles_3072/hyspec/FX17_envi`

It preserves the source ENVI metadata and band information in the clipped outputs.

### Regenerate site1 5 cm multispectral tiles from the new 614 grid

From the repo root, the exact command used was:

```bash
cd /home/laura/Documents/code/fvc_function

bash scripts/regenerate_site1_multispec_5cm_614.sh
```

This clips:
- input raster: `/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif`
- grid: `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/pv_class/annotations/gridding/grid_annotation_614.shp`

and writes new outputs to separate folders so they do not mix with the older predictor tiles:
- ENVI: `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_envi_614grid`
- GeoTIFF: `/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16_614grid`

Next step:
- Use the ENVI folder above as `REF_5CM_DIR` in [scripts/downsample_site1_labels_low_offset.sh](../../../scripts/downsample_site1_labels_low_offset.sh) so the `1 cm -> 5 cm` majority-vote labels align to the regenerated `614`-grid predictor tiles.
- After regenerating FX10 and FX17 `307`-grid predictors, rerun the full low-offset label workflow for `1 cm -> 5 cm -> 10 cm`.

### Step 2: subset the clipped ENVI tiles by band range

From the repo root:

```bash
cd /home/laura/Documents/code/fvc_function

python phase_1_image_processing/step_5_stackBands_predictors/5_4_stack_hyspec_by_wavelength_ranges_envi.py \
  --mode band-range \
  --input-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_envi \
  --output-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_307px \
  --band-min 10 \
  --band-max 205
```

```bash
cd /home/laura/Documents/code/fvc_function

python phase_1_image_processing/step_5_stackBands_predictors/5_4_stack_hyspec_by_wavelength_ranges_envi.py \
  --mode band-range \
  --input-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_envi \
  --output-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_307px \
  --band-min 3 \
  --band-max 96
```

### Step 3: stack the FX10 and FX17 subset ENVI tiles

From the repo root:

```bash
cd /home/laura/Documents/code/fvc_function

python utils/stack_fx10_fx17_tiles_envi.py \
  --fx10-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_10_205_envi_307px \
  --fx17-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX17_3_96_envi_307px \
  --output-dir /media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_307px \
  --overwrite
```

Expected outputs:
- FX10 subset: 196 bands (`10..205`) in `FX10_10_205_envi_307px`
- FX17 subset: 94 bands (`3..96`) in `FX17_3_96_envi_307px`
- Stacked FX10+FX17 subset cube in `FX10_FX17_subset_envi_307px`
- ENVI metadata preserved and subset in the output `.hdr`

### Expected outputs

- Naming: based on the **grid** `id`.
- Dtype: preserved (the runner passes `output_type=None`).
- Pixel sizes: depend on the raster resolution vs grid polygon size.
  - The `grid_annotation_hyspecFX10_256.shp` polygons are ~2.56 m wide.
  - At 10 cm resolution, that produces ~25×25 px crops; this is expected.
