# hyperFVC: manuscript methods and results

Portable **marimo** viewer structured around the Methods, Experiments and Results
of `elsarticle-template-harv.tex`. Tables are parsed from the captured TeX and
figures are copied from its references. The text in the viewer is a curated
summary; consult the manuscript for complete wording, citations and context.
The folder can be copied to a new repository without importing the parent
project's Python packages. Nothing in the original pipeline is moved or deleted.

The captured TeX was modified **2026-11-02 00:51 UTC** and its accompanying PDF
**2026-11-01 14:32 UTC**. The PDF is older and has not been verified to match
the TeX. The viewer uses the TeX snapshot as its authority and does not claim
the figures or tables were recomputed.

## Open

From this folder, with Python 3.12:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/marimo edit app.py
```

If the operating system does not provide `ensurepip`, use
`uv venv .venv` and `uv pip install --python .venv/bin/python -r requirements.txt`
instead. The latter was used to validate this deliverable.
`requirements.lock` records the exact tested viewer environment; install with
`uv pip install --python .venv/bin/python -r requirements.lock` to reproduce it.

For read-only presentation: `.venv/bin/marimo run app.py`.
For a static, non-reactive snapshot of the initial overview:

```bash
.venv/bin/marimo export html app.py -o report.html
```

Use the left sidebar to choose **Methods** or **Results** and then a topic. The
main area has a **Paper** tab (summary, tables and figures) and a **Reuse code &
checkpoints** tab. Layout styling lives in `viewer.css`. The HTML
export is a static overview, not a replacement for the interactive app.

## Two presentation modes

| Mode | Notebook | Use it for | Command |
| --- | --- | --- | --- |
| **Static / presentation** | `app.py` | Paper methods, tables, figures, reuse guides; HTML export | `.venv/bin/marimo run app.py` |
| **Interactive / live analysis** | `analysis.py` | Explore ENVI tiles or whole orthomosaics, wavelengths, indices, spectra and FVC predictions | `.venv/bin/marimo run analysis.py` |

The live notebook needs extra packages (NumPy, pandas, Altair, ONNX Runtime and rasterio):

```bash
uv pip install --python .venv/bin/python -r requirements-analysis.txt
```

`analysis.py` is a normal marimo notebook: open it with
`.venv/bin/marimo edit analysis.py` to add your own analysis cells. It needs a
running Python kernel, so its HTML export is a frozen snapshot only.

When `~/.local/share/hyperfvc/paper-tile65` contains the paper tile 65 header
and data, the FX10–FX17 M5 ONNX model, and its external `.onnx.data` weights,
the **Paper tile 65 + M5** preset loads them automatically. It applies the
152-pixel model to the 304 × 304 tile using 76-pixel overlap and majority
voting. This tile is selected by default when available, even if the whole-site
presets are present. These are local copies from `I:\calperumResearch\data_model`, not
live-synchronised files. If the preset directory is incomplete, the sidebar
lists the missing files; use **Refresh available presets** after placing them there.
Use **Tile** as the analysis extent to reproduce the paper tile's masking and
class counts. Whole-orthomosaic mode instead excludes pixels with any missing
band and zeros them before inference, even when the input is a single tile.

Choose **Custom (path or upload)** to analyse other data. In the sidebar choose
**Path** (an `.hdr` path; the `.dat`/`.bin`/`.img` beside it is found
automatically) or **Upload** (`.hdr` + data file). Optionally give an `.onnx`
model, e.g. exported with
`phase_3_models/unet_site_models/export_checkpoint_to_onnx.py`, and
press **Run ONNX inference**. If the ONNX model uses an external `.onnx.data`
weights file, use **Path** and keep both files together. For the paper's
FX10–FX17 152-pixel model in custom mode, set **Patch size** to 152 and
**Patch overlap** to 76; overlapping predictions are combined by majority
vote. The custom defaults (0, 0) retain automatic model sizing without
overlap. Tabs:

- **Viewer** – RGB preview and PV/NPV/BE map with class fractions.
- **Wavelengths & indices** – RGB wavelength sliders and only the five
  Results indices: kNDVI, NDRE, PSRI, MSI and BSI, calculated with the
  manuscript's formulas and nearest FX10–FX17 bands.
- **Spectra** – drag a box on the map to compare the selection with the mean
  spectrum of each predicted class.
- **Paper tables** – interactive charts of the manuscript tables (± SD bars).

### Whole-orthomosaic inference

The **Site 1 whole orthomosaic + M5** and **Site 2 repaired whole orthomosaic
+ M5** presets appear when their local ENVI `.hdr` and `.dat` files and the
paper M5 model with its external `.onnx.data` file are present. They use
copies from the I: drive; they do not update automatically when the originals
change. Site 1 is copied from
`I:\calperumResearch\site1_1_DD0001\hypspec\`, and Site 2 uses the
scanline-repaired mosaic from
`I:\calperumResearch\SASMDD0013\20240310\imagery\hyspec\fx10_fx17\`.
Put the pairs in `~/.local/share/hyperfvc/orthomosaics/site1/` and `site2/`
respectively, preserving their filenames. A missing-file warning lists any
incomplete preset. After adding files, use **Refresh available presets**;
this resets the current preset and its inputs.

Select a site preset and **Whole orthomosaic**, check the output path, and
press **Run whole orthomosaic**. The image is a downsampled overview of the
entire input; predictions and class fractions update as contexts finish.
The output is a full-resolution, georeferenced GeoTIFF with class colors,
nodata, counts and inference settings in its metadata. Existing output files
are not overwritten; choose another path to rerun. **Cancel inference** stops
the job without publishing a partial output. Select a saved matching output
path to view its prediction again.

The presets run the 152 × 152 model with 76-pixel overlap inside each
304 × 304 context. Patches vote within each context, but adjacent contexts
do not overlap, so this is not the same as a globally overlapping patch grid.
Any pixel with a missing band is nodata, and invalid input pixels are zeroed
before inference. This can differ from tile-mode masking. Wavelength maps and
spectra in whole-scene mode are derived from the downsampled overview; class
shares use all processed valid pixels. The displayed percentages are predicted
pixel proportions, not ground truth, accuracy or F1; during a running job they
cover only the pixels processed so far.

Without a model, the map uses a transparent index-threshold heuristic (NDVI for
PV, NDII for NPV vs BE) with adjustable thresholds; these internal heuristic
indices are not among the selectable paper-index maps. It is **not** the paper's
CNN. ONNX input follows `inference_FVCmapping.py` (0–1 floats ×10000, int16
range). Incomplete patches are zero-padded. Match patch size, overlap, sensor
bands and scaling to the model's training and evaluation configuration.

### Reuse the implementation

Every section/topic has a **Reuse code & checkpoints** tab, filtered to that topic:

1. Select **Reusable module** to open a notebook-style guide with an
   **inputs → module → outputs** diagram.
2. Read **Cell 1: configuration**, **Cell 2: example code**, and
   **Cell 3: expected output**. Reference images come from the paper or saved
   research notebooks and are labelled; they are not computed by the guide.
   The examples are displayed, not executed.
3. Use **Download module source** or expand **Source preview and public symbols**.
   Downloads contain one file, not its full dependency tree; run from the
   repository root in the project modelling environment.
4. Select a **Related checkpoint location** to inspect saved-model filenames,
   sizes, original selection records and available RF training provenance.
   The inventory is metadata captured at a stated time, not live verification,
   binary validation or identification of the exact paper checkpoint.

The three local FX10–FX17 RF fold models are in the original repository at
`future_work/random_forest_baseline/Data/Model_pkls/`, totalling about 355 MiB.
They are **not copied** into this package. The corresponding data-drive run
and MICA RF models are also catalogued. Reuse trusted RF models via
`evaluate_random_forest_zero_shot.py --model-dir ...` with matching band order,
scaling, folds and the training-compatible scikit-learn environment. Mount or
copy Windows paths before using them from Linux.

The source panel explicitly flags known differences between current reusable
defaults and the paper: direct versus chained mask majority voting, the extra
1.5 NPV weight in the sensitivity script, and pure versus validated mixed FP16.
These panels do not alter the manuscript results.

## Contents

- `app.py`: manuscript-guided Methods, Results, overview and reproduction.
- `paper/`: captured TeX and PDF, referenced paper figures and a hash manifest.
- `paper.py`: reads the reported numeric tables directly from the captured TeX.
- `paper_sections.py`: curated, reviewed summaries pinned to the TeX SHA-256.
- `reuse.py`: topic-to-implementation mappings and source-integrity checks.
- `reuse_guides.py`: notebook-style code examples and labelled visual context.
- `data/reuse.json`: source hashes/public symbols and external checkpoint
  inventories; no model binaries or executable serialized objects.
- `refresh_reuse.py`: refresh the source checksums and checkpoint metadata
  without loading or copying models (includes the Jetson code).
- `archive_app.py`: the previous broader experiment/notebook explorer, retained
  for research use but not presented as manuscript results.
- `data/bundle.json` and `assets/`: original dataset CSV contents, selected fold
  metrics, notebook/cell provenance and saved notebook figures for the archive.
- Workflow source: the viewer reads the preprocessing, label preparation,
  modelling, inference, analysis, scripts, configuration and documentation from
  the repository root (no copy is kept here). `export_pages.py` writes a
  `workflow/` copy, with notebook outputs cleared, into the exported site only.
- `build_bundle.py`: repeatable extraction logic with a recorded build timestamp;
  does not execute notebooks, train models, or copy raw imagery/checkpoints.

To open the archived exploratory viewer separately:

```bash
.venv/bin/marimo run archive_app.py --port 2721
```

### Refresh the manuscript snapshot

The current source is pinned to a reviewed TeX hash. If the manuscript changes,
first review the summaries and source-label mappings in `paper_sections.py` and
`paper.py`, update `REVIEWED_TEX_SHA256`, and then run:

```bash
python3 refresh_paper.py \
  --manuscript-dir /path/to/ISPRS-Open-Journal-of-Photogrammetry-and-Remote-Sensing---Hyspec
python3 -m unittest discover -s . -p 'test_results.py'
```

The refresh requires the referenced figures and PDF, captures their hashes,
and fails if the TeX hash has not been reviewed. If reported results change,
update the explicit expected values in the tests after verification. Refresh
copies files; it does not compile the PDF or verify that it matches the TeX.

### Refresh reusable modules and checkpoint inventory

Run from this package folder:

```bash
python3 refresh_reuse.py --repo /path/to/fvc_function \
  --windows-data-root 'I:\calperumResearch\data_model'
```

Omit `--windows-data-root` if the drive is unavailable; the manifest then
explicitly reports that Windows artifacts were not inspected. A failed
Windows lookup raises an error rather than claiming success. The scan inspects
run folders (including `before/`) and immediate fold/export/engine/checkpoint
children, not every nested output. Locations outside that scope are not
asserted to be absent. No pickle/joblib/PyTorch model is deserialized.

The notebook archive is historical evidence. It can include incomplete tables,
failed cells, stale paths and different experimental vintages. Saved errors are
shown explicitly. Tables are converted to plain rows rather than executing saved
HTML. Notebook truncation/ellipsis is retained, not filled with invented values.

Dataset best-validation JSONs provide **per-fold**, not pooled, BE/NPV/PV metrics.
`before/` runs are labelled historical and separated from current runs. CSVs
retain their original split/fine-tuning/zero-shot names and columns. Do not rank
incomparable protocols together. Model names are retained verbatim; M1-M5 labels
must be verified against run configuration, not guessed from a name.

## Data checked

The requested dataset is `I:\calperumResearch\data_model`. Its top level contains
`predictors/`, `masks/`, `annotation_site2_SASMDD0013/`, and
`outputs_ecosystems/medium/`. Windows-host access is used during extraction;
the Linux `/mnt/i` directory was not mounted at inspection time.

The app needs **no access to this drive** after extraction. Dataset ingestion
includes `block_*_best_val_metrics.json` through depth 2 (large per-pixel
`all_preds`/`all_trues` arrays are excluded) and summary/metric/comparison CSVs,
at most 2 MiB each, in run folders and up to two child-directory levels.
Current and `before/` run folders are searched; bulky augmentation/image/mask,
TensorBoard, checkpoint and cache directories are not traversed. CSVs rejected
by the size/name policy are recorded explicitly.
This is not a recursive copy of the complete data store.
Metric provenance hashes cover the bounded JSON header used for extraction,
not the full per-pixel file; CSV hashes cover the complete original file.
Unexpected header field ordering or more than 64 KiB of header raises an error.

To rebuild from the original repository using Windows-host PowerShell:

```bash
python3 build_bundle.py \
  --repo /path/to/fvc_function \
  --windows-data-root 'I:\calperumResearch\data_model'
```

The default PowerShell executable is the standard Windows/WSL path; override with
`--powershell` if needed. Rebuilds overwrite generated files with matching names;
they never delete originals or prune stale generated files.

## Reproduce the scientific workflow

1. From the repository root, read `README.md`,
   `docs/REPRODUCTION.md`, and `phase_3_models/README_RUNBOOK.md`.
2. Create the modelling environment from `environment.yml` (the viewer's small
   environment is deliberately separate).
3. Configure `configs/paths.yaml` and the existing documented overrides for
   predictor/mask/checkpoint directories. Run `python utils/fvc_paths.py --check`.
4. Follow phases 1, 2, then 3, retaining aligned grids and ignore/NoData semantics.
   Run `python phase_3_models/unet_site_models/validate_setup.py` before training.
5. Use existing drivers, split files and per-run settings for export, augmentation,
   training, inference and external evaluation. Raw data and weights stay external.

**Important:** `data_model/` is a reorganized store, not the original
`calperumResearch/<site>/inputs/...` layout. Merely setting `FVC_DATA_ROOT` to it
does not recreate that layout. Map actual per-site predictor and label folders
using the existing overrides before running drivers. Some original analysis
notebooks still contain historical absolute paths. The source consolidation
does not claim these notebooks or GPU training were rerun successfully.
The checked predictor directories are literally `site1_SADMDD0001` and
`site2_SASMDD0013`; the former spelling must not be silently corrected.
The app's Reproduce section lists the inspected directory hierarchy.

Spectral interpretation is limited to the evidence already in the source
notebooks: reflectance quality, class-conditioned spectra, band selection,
permutation importance, indices, and explicitly labelled simulations/proxies.
The [Tetracorder guide](https://friederikekoerting.info/spectral-toolkit/tetracorder/index.html)
is a reading reference only; this package neither runs Tetracorder nor treats
feature depth, attention or index values as calibrated concentration estimates.

## Validation and transfer

```bash
python3 -m unittest discover -s . -p 'test_results.py'
.venv/bin/marimo check app.py
```

Copy this entire folder, excluding `.venv/`, caches and optional `report.html`.
Keep `paper/`, `data/` and `assets/` together, inside the repository (the viewer
reads the workflow source from the repository root). Review data-release permissions,
dependencies/licences, source paths and snapshot size before publishing.
No new Git repository or commit is created automatically.

PNG files (`paper/figures/`, `assets/`) are git-ignored. Hashes remain in
`paper/manifest.json`, `data/bundle.json` and `data/reuse.json`. In a fresh clone
the viewer shows a placeholder for each missing image; regenerate them with
`refresh_paper.py`, `build_bundle.py` and `refresh_reuse.py`. Tests verify image
hashes only when the images are present.
