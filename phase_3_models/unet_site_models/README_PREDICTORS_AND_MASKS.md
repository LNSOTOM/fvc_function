# Predictor bands and mask classes

This model can be reused with different sensors and different semantic classes without editing Python code. Runtime behaviour is controlled mainly by environment variables and by the numeric values already stored in the mask rasters.

## Predictor rasters: how input bands are chosen

Predictor rasters are read with `rasterio` from the configured image folder. The loader reads all bands from each raster first, then optionally selects a subset.

The effective input channel count is:

1. `BAND_INDICES` if provided.
2. `BAND_OPTION=1` for 5 evenly spaced bands.
3. `BAND_OPTION=2` for 10 evenly spaced bands.
4. `BAND_OPTION=all` for all detected raster bands. This is the default.

Examples:

```bash
# MICA / MicaSense multispectral example. Uses all MICA bands detected from the raster.
BAND_OPTION=all SENSOR_PROFILE=mica python phase_3_models/unet_site_models/main_site_specific_models.py

# Use every band in the raster cube. Recommended for FX10/FX17/stacked hyperspectral runs.
BAND_OPTION=all SENSOR_PROFILE=fx10_s224 python phase_3_models/unet_site_models/main_site_specific_models.py

# Use 10 evenly spaced bands from a larger cube.
BAND_OPTION=2 SENSOR_PROFILE=fx10_s224 python phase_3_models/unet_site_models/main_site_specific_models.py

# Use explicit 0-based band indices.
BAND_INDICES=0,10,25,60,95 SENSOR_PROFILE=fx10_s224 python phase_3_models/unet_site_models/main_site_specific_models.py
```

Notes:

- Band indices are 0-based.
- The model input layer is created from the resolved `IN_CHANNELS` value.
- `FVC_DETECTED_CHANNELS` can be set to skip raster scanning, but normally it should be left unset so the code detects the band count from the data.

## Sensor/profile options

The same predictor/mask rules apply to MICA, FX10, FX17, and stacked FX10+FX17 inputs.

## Current workflow entry points

Use these scripts for the current Site 1 MICA and hyperspectral workflows:

| Workflow | Script entry points | Current source folder |
| --- | --- | --- |
| MICA / MicaSense multispectral | `scripts/regenerate_site1_multispec_5cm_614.sh`, then `scripts/prepare_site1_patch_training.sh` | `tiles_multispectral_int16_envi_614grid` |
| FX10 hyperspectral | `scripts/prepare_site1_patch_training.sh`, then `scripts/run_sensor_profiles_in_order.sh` | `FX10_10_215_envi_304px` |
| FX17 hyperspectral | `scripts/prepare_site1_patch_training.sh`, then `scripts/run_sensor_profiles_in_order.sh` | `FX17_7_96_envi_304px` |
| FX10+FX17 stacked hyperspectral | `scripts/prepare_site1_patch_training.sh`, then `scripts/run_sensor_profiles_in_order.sh` | `FX10_FX17_215_trim_envi_304px` |

For manual patch export from the 304 px hyperspectral source folders, use `SENSOR=fx10_215`, `SENSOR=fx17_trim`, or `SENSOR=fx10_fx17_215_trim`.

## Current mask reference workflow

Site 1 masks are created with majority-vote label downsampling in `scripts/downsample_site1_labels_low_offset.sh`, which calls `phase_2_reference_data/step_5_downsampling_labels/downsampling_labels_majvote.py`. The workflow first aligns the 1 cm clean annotation masks to the MICA 5 cm predictor grid, then aligns those 5 cm masks to each 10 cm hyperspectral predictor grid.

| Sensor family | Mask output folder | Reference predictor grid |
| --- | --- | --- |
| MICA / MicaSense multispectral | `downsample_5cm_mode_multispec_614grid` | `tiles_multispectral_int16_envi_614grid` |
| FX10 hyperspectral | `downsample_10cm_mode_fx10_215_from_5cm_304px` | `FX10_10_215_envi_304px` |
| FX17 hyperspectral | `downsample_10cm_mode_fx17_from_5cm_304px` | `FX17_7_96_envi_304px` |
| FX10+FX17 stacked hyperspectral | `downsample_10cm_mode_fx10_fx17_215_trim_from_5cm_304px` | `FX10_FX17_215_trim_envi_304px` |

Use `TARGET_LAYOUT_10CM=304 bash scripts/downsample_site1_labels_low_offset.sh` to regenerate the current 304 px hyperspectral mask references. The script validates that each output mask has the same width, height, and transform as its reference predictor tile.

## Tile counts by sensor and scale

The current site1 training data uses 15 original/base annotated tiles. Patch-based folders contain multiple patch files per original tile, so the number of image/mask pairs loaded by the model can be larger than 15.

The base tile IDs are:

```text
22, 25, 26, 34, 54, 55, 65, 71, 93, 96, 109, 113, 157, 182, 205
```

The sweep keeps patches from the same original tile together by using `GROUP_SPLIT_BY_TILE_ID=1`. The default split is 8 base tiles for training, 3 for validation, and 4 for testing.

| Sensor/profile family | Scale/source folder | Files loaded | Base tiles | Patch files per base tile | Train/val/test samples |
| --- | --- | ---: | ---: | ---: | --- |
| MICA / MicaSense | `s304_crop608` exported patches | 135 | 15 | 9 | 72 / 27 / 36 |
| FX10 | `s152` | 135 | 15 | 9 | 72 / 27 / 36 |
| FX17 | `s152` | 135 | 15 | 9 | 72 / 27 / 36 |
| FX10+FX17 stacked | `s152` | 135 | 15 | 9 | 72 / 27 / 36 |
| FX10 | `s224` | 60 | 15 | 4 | 32 / 12 / 16 |
| FX17 | `s224` | 60 | 15 | 4 | 32 / 12 / 16 |
| FX10+FX17 stacked | `s224` | 60 | 15 | 4 | 32 / 12 / 16 |
| FX10 | `s304` | 15 | 15 | 1 | 8 / 3 / 4 |
| FX17 | `s304` | 15 | 15 | 1 | 8 / 3 / 4 |
| FX10+FX17 stacked | `s304` | 15 | 15 | 1 | 8 / 3 / 4 |

Notes:

- The current sweep has MICA `s304_crop608` profiles, not separate MICA `s152` or `s224` profiles.
- MICA `s304_crop608` behaves like a 9-patch-per-base-tile export: 15 base tiles × 9 patches = 135 samples.
- HySpec `s152` also uses 9 patches per base tile.
- HySpec `s224` uses 4 patches per base tile.
- HySpec `s304` uses one file per base tile.
- Augmented profiles use the same original/base tile split, then add generated augmentation samples only to the training subset.

### Augmentation sample counts

The sweep uses `NUM_AUG_PER_IMAGE=1` for augmented profiles, so it creates one generated augmentation for every original training patch in each block. Validation and test samples are not augmented.

The standard sensor-profile sweep applies the default conservative augmentation only: horizontal flips, vertical flips, 90-degree rotations, and mild coherent spectral brightness/contrast jitter. `ENABLE_SHADOW_ROBUST_AUGMENTATION` is not set in `scripts/run_sensor_profiles_in_order.sh`, so stronger shadow-robust transforms are not part of the standard MICA/FX10/FX17/FX10+FX17 sweep. Dedicated MICA robust scripts set `ENABLE_SHADOW_ROBUST_AUGMENTATION=1`; in `scripts/run_mica_robust_variants_s304.sh`, class-aware shadow augmentation is disabled by default with `ENABLE_CLASS_AWARE_SHADOW_AUGMENTATION=0`.

| Sensor/profile family | Scale/source folder | Original training samples | Generated augmentation samples | Total training samples in augmented profiles | Validation/test samples |
| --- | --- | ---: | ---: | ---: | --- |
| MICA / MicaSense | `s304_crop608` exported patches | 72 | 72 | 144 | 27 / 36 |
| FX10 | `s152` | 72 | 72 | 144 | 27 / 36 |
| FX17 | `s152` | 72 | 72 | 144 | 27 / 36 |
| FX10+FX17 stacked | `s152` | 72 | 72 | 144 | 27 / 36 |
| FX10 | `s224` | 32 | 32 | 64 | 12 / 16 |
| FX17 | `s224` | 32 | 32 | 64 | 12 / 16 |
| FX10+FX17 stacked | `s224` | 32 | 32 | 64 | 12 / 16 |
| FX10 | `s304` | 8 | 8 | 16 | 3 / 4 |
| FX17 | `s304` | 8 | 8 | 16 | 3 / 4 |
| FX10+FX17 stacked | `s304` | 8 | 8 | 16 | 3 / 4 |

For example, the current `fx10_aug_s224` run shows `32 original + 32 augmented = 64 total` for each block. The non-augmented `fx10_s224` profile uses the same base split but trains on only the 32 original training samples per block.

### Direct `SENSOR_PROFILE` values

Use these when calling `main_site_specific_models.py` directly or when building your own script:

| Sensor family | Base profiles | Meaning |
| --- | --- | --- |
| MICA / MicaSense multispectral | `mica`, `multispec`, `mica_aug` | MicaSense/multispectral inputs. `multispec` is an alias for `mica`. |
| MICA spectral experiments | `mica_spectral`, `mica_spectral_weights`, `mica_spec_transformer`, `mica_spec_transformer_weights` | MICA without augmentation but with spectral/transformer variants. |
| MICA augmented spectral experiments | `mica_aug_spectral`, `mica_aug_spectral_weights`, `mica_aug_spec_transformer`, `mica_aug_spec_transformer_weights` | MICA augmentation plus spectral/transformer variants. |
| FX10 hyperspectral | `fx10`, `fx10_aug`, `fx10_spectral`, `fx10_spectral_weights`, `fx10_spec_transformer`, `fx10_spec_transformer_weights`, `fx10_aug_spectral`, `fx10_aug_spectral_weights`, `fx10_aug_spec_transformer`, `fx10_aug_spec_transformer_weights` | FX10-only hyperspectral inputs. |
| FX17 hyperspectral | `fx17`, `fx17_aug`, `fx17_spectral`, `fx17_spectral_weights`, `fx17_spec_transformer`, `fx17_spec_transformer_weights`, `fx17_aug_spectral`, `fx17_aug_spectral_weights`, `fx17_aug_spec_transformer`, `fx17_aug_spec_transformer_weights` | FX17-only hyperspectral inputs. |
| Stacked FX10+FX17 | `fx10_fx17`, `fx10_fx17_aug`, `fx10_fx17_spectral`, `fx10_fx17_spectral_weights`, `fx10_fx17_spec_transformer`, `fx10_fx17_spec_transformer_weights`, `fx10_fx17_aug_spectral`, `fx10_fx17_aug_spectral_weights`, `fx10_fx17_aug_spec_transformer`, `fx10_fx17_aug_spec_transformer_weights` | Stacked FX10+FX17 hyperspectral inputs. |

### Sweep `START_AT` names

The sweep script uses concrete run names. These are the usual entry points:

| Start point | Runs from there |
| --- | --- |
| `mica_s304_crop608` | Full sweep from the first MICA profile, then all HySpec profiles. |
| `mica_aug_s304_crop608` | MICA augmented variants, then all HySpec profiles. |
| `fx10_s152` | HySpec `s152` profiles, then `s224` and `s304`. |
| `fx10_s224` | HySpec `s224` profiles, then `s304`. |
| `fx10_s304` | HySpec `s304` profiles only. |

For the HySpec sweep, each scale (`s152`, `s224`, `s304`) follows this pattern for `fx10`, `fx17`, and `fx10_fx17`:

- normal: `<sensor>_<scale>`
- augmentation: `<sensor>_aug_<scale>`
- spectral augmentation: `<sensor>_aug_spectral_<scale>`
- spectral augmentation with weights: `<sensor>_aug_spectral_weights_<scale>`
- spectral transformer: `<sensor>_aug_spec_transformer_<scale>`
- spectral transformer with weights: `<sensor>_aug_spec_transformer_weights_<scale>`

Examples:

```bash
# Full sweep from MICA.
START_AT=mica_s304_crop608 bash scripts/run_sensor_profiles_in_order.sh

# Start at FX10 s224 and continue through all s224/s304 FX10, FX17, and FX10+FX17 variants.
START_AT=fx10_s224 bash scripts/run_sensor_profiles_in_order.sh
```

## Mask rasters: how classes are chosen

Masks are read from the first band of each mask raster. Mask pixels must contain integer class IDs. Ignore/no-data pixels must be `-1` or a raster NoData/NaN value that the loader converts to `-1`.

The default class schema is:

| Name | Mask value |
| --- | ---: |
| `BE` | 0 |
| `NPV` | 1 |
| `PV` | 2 |

This is the current/default model setup. If you do not set `FVC_CLASS_LABELS` or `FVC_EXTRA_CLASS_LABELS`, the model output head is 3 channels and training only uses mask values `0`, `1`, and `2`. Any other mask values are ignored as `-1`.

In the extended project schema, `SI=3` means shadow and `WI=4` means water. Use `RK` for rock and `SW` for snow if those classes are needed.

By default, the original schema is always kept as `BE=0`, `NPV=1`, `PV=2`.

To allow more classes while preserving the original three labels, set `FVC_EXTRA_CLASS_LABELS`. Extra classes are appended after `PV`, starting at class ID `3`.

```bash
# Four-class example. Keeps BE=0, NPV=1, PV=2 and appends SI/shadow=3.
FVC_EXTRA_CLASS_LABELS="SI" \
SENSOR_PROFILE=fx10_s224 \
python phase_3_models/unet_site_models/main_site_specific_models.py

# Five-class example. Keeps BE=0, NPV=1, PV=2 and appends SI/shadow=3, WI/water=4.
FVC_EXTRA_CLASS_LABELS="SI,WI" \
SENSOR_PROFILE=fx10_s224 \
python phase_3_models/unet_site_models/main_site_specific_models.py

# Seven-class example. Keeps BE=0, NPV=1, PV=2, SI/shadow=3, WI/water=4, RK/rock=5, SW/snow=6.
FVC_EXTRA_CLASS_LABELS="SI,WI,RK,SW" \
SENSOR_PROFILE=mica \
python phase_3_models/unet_site_models/main_site_specific_models.py

# Advanced full override only if your dataset does not use BE/NPV/PV.
FVC_CLASS_LABELS="soil=0,grass=1,tree=2,water=3" \
SENSOR_PROFILE=my_profile \
python phase_3_models/unet_site_models/main_site_specific_models.py
```

Rules:

- Class indices must start at `0` and be contiguous: `0,1,2,...`.
- Recommended for this project: keep `BE=0`, `NPV=1`, `PV=2`, and add extra classes with `FVC_EXTRA_CLASS_LABELS`.
- The training code does not remap mask pixels. If your masks use `1,2,3`, remap them to `0,1,2` before training or make a small preprocessing step.
- Any mask value not configured in `FVC_CLASS_LABELS`/`FVC_EXTRA_CLASS_LABELS` is ignored as `-1` during training.
- Use `STRICT_MASK_CLASSES=1` to fail fast if a mask contains an unexpected class value.
- Use `FVC_OUT_CHANNELS=N` only when you need to force the output head size. Normally leave it unset so the code derives it from the configured labels and mask values.
- Seven or more classes are allowed as long as the mask values are contiguous from `0`. For seven classes in this project, keep `BE/NPV/PV` as `0/1/2`, use `SI=3` for shadow, `WI=4` for water, `RK=5` for rock, and `SW=6` for snow.

### Class weights with custom classes

Weighted profiles in the sweep default to the original three-class weights only when no custom class labels are set. For four, five, seven, or other extended schemas, provide one weight per class if you want weighted loss:

```bash
FVC_EXTRA_CLASS_LABELS="SI,WI,RK,SW" \
CLASS_WEIGHTS="1,2,1,1,3,1,1" \
START_AT=mica_s304_crop608 \
bash scripts/run_sensor_profiles_in_order.sh
```

If `FVC_CLASS_LABELS` or `FVC_EXTRA_CLASS_LABELS` is set but `CLASS_WEIGHTS` is not set, the sweep does not inject the old `1,2,1` weights because that would be wrong for non-three-class datasets.

## Recommended custom-dataset checklist

1. Put predictor rasters and mask rasters in matching folders.
2. Confirm predictor and mask filenames share the same tile IDs so the dataset can pair them.
3. Confirm every mask has integer values matching the default labels plus any `FVC_EXTRA_CLASS_LABELS`, and ignore pixels as `-1`/NoData.
4. Run a precheck or a short training run with `STRICT_MASK_CLASSES=1`.
5. Check the log for:
   - `Detected ... spectral bands`
   - `IN_CHANNELS (Spectral): ...`
   - `Configured class labels: ...`
   - `OUT_CHANNELS determined based on unique classes in masks: ...`

## Docker / Brev example

```bash
docker compose -f docker-compose.gpu.yml run --rm \
  -e START_AT=mica_s304_crop608 \
  -e BAND_OPTION=all \
  -e FVC_EXTRA_CLASS_LABELS="SI,WI,RK,SW" \
  -e STRICT_MASK_CLASSES=1 \
  fvc-sensor-sweep
```
