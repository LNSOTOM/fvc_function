# FVC U-Net pixel visualisation

These tools adapt the layer-inspection ideas from
[CNN Explainer](https://github.com/poloclub/cnn-explainer) and
[torch-vis](https://github.com/SanjithKumar2/torch-vis) to semantic segmentation.
Unlike a classifier view, the target is one class logit at one output coordinate
`(class, y, x)`.

## What the views mean

- **Prediction and probability maps** show the model output at every pixel.
- **Input spatial attribution** uses `|input * gradient|` for the selected output
  logit. It estimates which input locations have strong local influence.
- **Band attribution** sums the same quantity over space for each spectral band.
- **Layer attribution** applies `|activation * gradient|` inside a selected
  encoder or decoder layer.
- **Channel ablation** zeros one feature channel during a new forward pass. The
  ablated-minus-baseline probability map is a causal intervention on the model,
  whereas gradient attribution alone is not causal proof.

Attribution magnitude does not indicate whether a feature supports or opposes a
class. It also describes local sensitivity around one input, not a global rule
learned by the model.

## Interactive web app

Run from the repository root. Match `--sensor-profile` and any class-label or
band-selection environment variables to the checkpoint's training run.
The loader validates the network weights; training-only loss and metric buffers
are not needed for explanation and are not restored. For transformer checkpoints,
also set `USE_SPECTRAL_TRANSFORMER=1` before starting the app.

```bash
/home/uqlsoto1/micromamba/envs/fvc_function/bin/python \
  phase_3_models/unet_site_models/visualization/web_app.py \
  --checkpoint /path/to/block_1_epoch_10.pth \
  --raster /path/to/predictor_tile.tif \
  --sensor-profile mica_aug \
  --patch-size 256
```

Open <http://127.0.0.1:8050>, click a prediction-map pixel, choose a class and
layer, then use **Ablate selected channel** to measure the downstream change.
The default host is local-only; use `--host 0.0.0.0` only when remote access is
intended and protected.

## Notebook

Open `../notebooks/unet_pixel_explainer.ipynb`, select the `fvc_function`
kernel, edit the checkpoint/raster/profile configuration cell, and run cells in
order. The notebook and web app use the same implementation in
`pixel_explainer.py`.

The notebook includes `mica` (304-pixel patch, block 2 epoch 79) and `hyspec`
(296-band FX10–FX17, 152-pixel patch, block 1 epoch 67) experiment options.
The paths are local examples; edit them if the datasets move. Select
`EXPERIMENT` and rerun all code cells when switching. Each model uses its own
sensor profile; attribution magnitudes are not directly comparable across
models, and patch pixel coordinates are not cross-sensor geographic alignment.

To run the hyperspectral model in a second app alongside MICA, use port 8051:

```bash
MODEL_VARIANT= USE_SPECTRAL_TRANSFORMER=1 SPECTRAL_EXPERIMENT_MODE=enhanced \
micromamba run -n fvc_function python \
  phase_3_models/unet_site_models/visualization/web_app.py \
  --sensor-profile fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
  --checkpoint /home/laura/Documents/data_model/outputs_ecosystems/medium/before/FX10_FX17_215_trim_aug_spec_transformer_weights_s152/block_1_epoch_67.pth \
  --raster /home/laura/Documents/data_model/predictors/hyspec/FX10_FX17_215_trim_envi_152_crop304_ov76/tiles_hyperspectral_54_r01_c01.dat \
  --patch-size 152 --device cuda --port 8051
```

The notebook also includes `pca10`: ten PCA components, 152-pixel patches,
block 2 epoch 76 (lowest recorded validation loss 0.2222). This reuses the
combined-sensor profile with `IMAGE_FOLDER_OVERRIDE` pointing at the PCA raster
directory so configuration detects 10 input channels rather than 296.
The notebook sets this override to the selected raster directory for every
experiment and clears the detected-channel cache before reloading configuration.
PCA attribution is in component space, not a wavelength-importance estimate.

Run PCA-10 in a third app on port 8052:

```bash
MODEL_VARIANT= USE_SPECTRAL_TRANSFORMER=1 SPECTRAL_EXPERIMENT_MODE=enhanced \
IMAGE_FOLDER_OVERRIDE=/home/laura/Documents/data_model/predictors/hyspec/FX10_FX17_215_trim_pca10_envi_152_crop304_ov76 \
micromamba run -n fvc_function python \
  phase_3_models/unet_site_models/visualization/web_app.py \
  --sensor-profile fx10_fx17_215_trim_aug_spec_transformer_weights_s152 \
  --checkpoint /home/laura/Documents/data_model/outputs_ecosystems/medium/FX10_FX17_215_trim_pca10_aug_spec_transformer_weights_s152/block_2_epoch_76.pth \
  --raster /home/laura/Documents/data_model/predictors/hyspec/FX10_FX17_215_trim_pca10_envi_152_crop304_ov76/tiles_hyperspectral_54_r01_c01.dat \
  --input-kind pca --patch-size 152 --device cuda --port 8052
```

If the kernel died while loading the model, restart it and run the cells in
order after updating the code. Previously, importing the training augmentation
module through `UNetModule` could replace the running kernel process while
bootstrapping shared-library paths. That bootstrap now runs only when the
augmentation script is executed directly, not when imported by the notebook or
web app. Replace the placeholder checkpoint and raster paths before loading.

## Memory guidance

Start with a 256-pixel patch and inspect one layer at a time. Backpropagation
retains the selected activation and its gradient, so large hyperspectral patches
or deep layers can require substantial GPU memory. Switch to `--device cpu` or a
smaller `--patch-size` if needed.

## M1 baseline experiment

`MODEL_VARIANT=M1` opts into the baseline spatial U-Net for a **new training
run**, not a conversion of the M5 checkpoint above. It sets the default spectral
mode to `no_spectral`, disables the adapter, transformer, hierarchical spectral
attention and spectral fusion, and uses unweighted focal loss (`alpha=1`,
`gamma=2`, `ignore_index=-1`) in both the manual loop and Lightning module.
Conflicting spectral, class-weight, auxiliary-head or pretrained-weight settings
raise an error rather than silently changing the experiment.

The backbone remains `[64, 128, 256, 512]` with a 1024-channel bottleneck, CNN
dropout 0.3 and three output logits (BE, NPV, PV for the default class schema).
This is **not** the five-level/2048-channel backbone in the proposed Table 6.
Input bands remain sensor-configured. Keep the same exported 304-pixel MICA
patches, augmentation and split settings as the comparison run.

Preflight from the repository root:

```bash
MODEL_VARIANT=M1 SENSOR_PROFILE=mica_aug PATCH_SIZE=304 \
  micromamba run -n fvc_function python \
  phase_3_models/unet_site_models/validate_setup.py
```

For training, prefix your existing
`bash scripts/prepare_site1_patch_training.sh` command with
`MODEL_VARIANT=M1 SENSOR=multispec SENSOR_PROFILE=mica_aug`.
Keep its existing image/mask, patch-export and split arguments; use
`RUN_EXPORT=0` to reuse already-exported patches and `RUN_TRAIN=1` to train.
The orchestration already defaults to 120 epochs, Adam at `1e-4` with weight
decay `1e-4`, OneCycleLR, CUDA AMP (initial scale 1024, growth interval 2000),
gradient accumulation 2 and clipping norm 1.0. Batch size defaults to 4 and
remains overridable. These are defaults, not recovered training metadata for
an arbitrary checkpoint.

M1 appends `_M1` to the checkpoint directory (including an explicit override,
unless it already ends in `_M1`) to avoid mixing baseline and spectral runs.
The normal image/mask paths, augmentation policy and split-cache paths remain
unchanged unless you explicitly override them. M1 adds no new augmentation.
Existing runs without `MODEL_VARIANT` retain their behavior.

Once an M1 checkpoint is trained, start the app with `MODEL_VARIANT=M1`,
`--sensor-profile mica_aug`, its checkpoint path and `--patch-size 304`.
Do not set `USE_SPECTRAL_TRANSFORMER=1` or pass the M5 checkpoint. For a notebook,
set these environment variables **before importing configuration**, then reload
the configuration/explainer cells or restart the kernel.
