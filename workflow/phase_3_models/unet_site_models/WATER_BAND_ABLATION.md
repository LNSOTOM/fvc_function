# Water-absorption band-exclusion ablation (FX10+FX17, 296 bands)

This experiment addresses the examiner's concern that interpolating the noisy
atmospheric water-absorption bands (1320.9–1419.62 nm) during reflectance
preprocessing may introduce artificial spectral relationships into CNN
modelling. It compares segmentation of PV / NPV / BE with and without those
bands under otherwise identical experimental conditions.

- **Experiment A (baseline):** all 296 bands of the combined Specim FX10+FX17
  stack (FX10: 206 bands, 421.345–978.565 nm, original bands 10–215; FX17:
  90 bands, 978.850–1604.130 nm, original bands 7–96).
- **Experiment B (excluded):** every band whose ENVI-header centre wavelength
  satisfies 1320.9 ≤ λ ≤ 1419.62 nm is removed. The remaining bands keep
  their original order; nothing is interpolated, reconstructed, or spectrally
  resampled, and spatial dimensions, labels and pixel locations are unchanged.
  The model trains a fresh spectral-adapter input layer (296-band input
  weights are never reused).

## How band selection works

All indices are derived from the ENVI `.hdr` wavelength metadata at runtime —
no indices are hard-coded anywhere:

- [`wavelength_band_selection.py`](wavelength_band_selection.py) parses the
  header (converting µm → nm when needed), runs QA checks (duplicated
  wavelengths, unexpected ordering, bands flagged `interpolated` in band names
  vs. bands flagged in the sensor-calibration `bbl` list), verifies the
  FX10→FX17 ordering and 296-band layout, and computes the retained/excluded
  index split.
- [`config_param.py`](config_param.py) consumes the selection when
  `EXCLUDE_WATER_BANDS=1`: it sets `SELECTED_BAND_INDICES`, updates
  `IN_CHANNELS` automatically from the number of retained bands, propagates
  the selection to DataLoader workers (`FVC_WATER_BAND_INDICES`), and saves
  `water_band_exclusion.json`/`.npz` (exclusion mask + retained wavelength
  list) into the checkpoint directory. If no `CHECKPOINT_DIR_OVERRIDE` is set
  it writes to a separate `*_exclwater` directory so baseline checkpoints are
  never overwritten.
- The existing loader (`dataset/image_preprocessing.py`) applies
  `selected_band_indices` with a plain index take — band order is preserved
  and spatial dimensions are untouched, so masks stay pixel-aligned.

Configuration flags:

| Variable | Default | Meaning |
|---|---|---|
| `EXCLUDE_WATER_BANDS` | `0` | Enable wavelength-driven band exclusion |
| `WATER_BAND_RANGE_NM` | `1320.9,1419.62` | Excluded interval in nm |
| `WATER_BAND_HDR_PATH` | first `.hdr` in `IMAGE_FOLDER` | Explicit header source |
| `GLOBAL_SEED` | unset | Optional `pl.seed_everything` for repeated runs |

`EXCLUDE_WATER_BANDS=1` cannot be combined with an explicit `BAND_INDICES`
override (the configuration refuses to start, to avoid ambiguity).

Normalisation note: the training pipeline uses raw int16 reflectance counts
(with an optional fixed per-image scale factor for 0–1 float inputs); it does
not compute dataset-level mean/std statistics, so there is no normalisation
leakage from validation/test data in either experiment.

## Commands

Inspect the exclusion (indices, wavelengths, QA report) without training:

```bash
cd phase_3_models/unet_site_models
python wavelength_band_selection.py \
  /path/to/FX10_FX17_215_trim_envi_152_crop304_ov76 \
  --range-nm 1320.9 1419.62 --scan-tile --save-dir /tmp/exclusion_report
```

Validate paths and print the exclusion report before launching training:

```bash
PRECHECK_ONLY=1 bash scripts/run_water_band_ablation.sh
```

Run both experiments (A then B) with identical split, labels, patch size,
architecture, optimiser, loss, class weights, epochs and augmentation:

```bash
bash scripts/run_water_band_ablation.sh
# one case only:
RUN_CASES=baseline bash scripts/run_water_band_ablation.sh
RUN_CASES=excluded bash scripts/run_water_band_ablation.sh
# repeated runs across seeds (recommended to quantify variability):
SEEDS="42,43,44" bash scripts/run_water_band_ablation.sh
```

Outputs per case (and per seed when `SEEDS` lists several) are written to
`${OUTPUT_ROOT}/FX10_FX17_215_water_bands_{baseline,excluded}[_seed<N>]/`:
checkpoints, `best_model_metrics_block_*.txt`, `block_*_best_val_metrics.json`
(per-class IoU/F1, accuracy, confusion matrix), confusion-matrix plots, and —
for Experiment B — `water_band_exclusion.json`/`.npz`. The runner refuses to
overwrite directories that already contain checkpoints.

Compare the experiments and generate the thesis figures:

```bash
python phase_3_models/unet_site_models/water_band_ablation_analysis.py \
  --baseline-dir ${OUTPUT_ROOT}/FX10_FX17_215_water_bands_baseline \
  --excluded-dir ${OUTPUT_ROOT}/FX10_FX17_215_water_bands_excluded \
  --image-dir  <FX10_FX17 tile folder> \
  --mask-dir   <matching mask folder>
```

This writes to `<excluded-dir>/ablation_analysis/` (or `--out-dir`):

1. `mean_class_spectra.png` — PV/NPV/BE mean reflectance ± 1 std with the
   excluded region highlighted
2. `band_retention_diagram.png` — original 296-band vs reduced input layout
3. `metric_comparison.png` — class-wise IoU and F1 with ΔIoU annotations
4. `confusion_matrices.png` — row-normalised matrices + change matrix
   (NPV–BE discrimination focus)
5. `band_correlation.png` — band-correlation matrices for the original and
   reduced inputs
6. `delta_metrics.csv` and `summary.md` — ΔIoU = IoU_excluded − IoU_baseline
   per class, overall accuracy, NPV→BE confusion change, and per-seed
   consistency

## Tests

```bash
cd phase_3_models/unet_site_models
python -m pytest tests/test_water_band_exclusion.py -v
```

The tests build synthetic ENVI headers/rasters matching the documented
FX10+FX17 layout and verify: unit conversion to nm, correct retained/excluded
indices (0- and 1-based), preserved band order with no interpolation, QA flag
detection (duplicates, ordering, `interpolated`/`bbl` flags), metadata
persistence, and loader behaviour (reduced channel count with unchanged
spatial dimensions, so labels remain aligned).

## Interpreting the results (thesis framing)

Compare mean per-class IoU/F1 across blocks and seeds, not single runs, and
report the across-run standard deviation alongside each Δ:

- **NPV IoU improves and NPV→BE confusion drops consistently across seeds** →
  evidence that the interpolated water-absorption bands injected noise or
  artificial spectral structure that hampered NPV discrimination.
- **Differences within one standard deviation of the run-to-run variability** →
  the interpolated bands are spectrally redundant for this task; the model's
  spectral adapter neither benefits from nor is harmed by them. This is a
  defensible answer to the examiner without claiming improvement.
- **Performance drops after exclusion** → the interval carries usable signal
  (even if partially interpolated, e.g. via spatial structure or inter-band
  covariance), and removal loses information; report this honestly.

Guardrails:

- Do not assume a priori that excluding bands improves accuracy, or that
  interpolation necessarily introduced harmful artifacts.
- The spectral adapter reduces dimensionality but does not demonstrably
  eliminate multicollinearity; distinguish *reduced spectral dimensionality*
  from *statistically demonstrated decorrelation* — use the band-correlation
  figures for the latter.
- Do not use spectral continuity as a justification for retaining the
  interpolated wavelengths; the CNN operates on the retained subset directly
  and does not require a continuous wavelength sequence.
