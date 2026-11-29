"""Topic-to-source mappings; inspecting these resources never imports model code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from io_compat import read_bytes


MODEL = "phase_3_models/unet_site_models/"
RF = "future_work/random_forest_baseline/"
MODULES = {
    "paths": {
        "name": "Project path resolver",
        "path": "utils/fvc_paths.py",
        "purpose": "Resolve data roots and site layouts using configs/paths.yaml and environment overrides.",
        "inputs": "Configured data roots and site names.",
        "outputs": "Resolved predictor, mask and output paths.",
    },
    "labels": {
        "name": "Rasterise FVC labels",
        "path": "phase_2_reference_data/step_2_fvc_classes_combined/rasterize_fvc_labels.py",
        "purpose": "Rasterise FVC polygons with an MSAVI-derived bare-ground mask on a reference grid.",
        "inputs": "Reference raster, polygons and bare-ground mask.",
        "outputs": "Aligned categorical BE/NPV/PV masks.",
    },
    "resample_labels": {
        "name": "Majority-vote label alignment",
        "path": "phase_2_reference_data/step_5_downsampling_labels/downsampling_labels_majvote.py",
        "purpose": "Align and downsample categorical masks.",
        "inputs": "Source annotation masks and target predictor grids.",
        "outputs": "Remapped masks and alignment checks.",
        "caution": "Current code defaults to direct 1 cm -> 10 cm voting; the manuscript describes 1 -> 5 -> 10 cm. These are not equivalent. Review settings/provenance before reproducing the paper.",
    },
    "resolution": {
        "name": "MICA 5 cm to 10 cm control",
        "path": "phase_1_image_processing/step_1_rasterReprojection/downsample_micasense_5cm_to_10cm.py",
        "purpose": "Prepare the matched-resolution multispectral predictor.",
        "inputs": "Calibrated MICA imagery and configured output grid.",
        "outputs": "10 cm MICA rasters.",
    },
    "patches": {
        "name": "Patch export and training driver",
        "path": "scripts/prepare_site1_patch_training.sh",
        "purpose": "Orchestrate paired patch export using existing crop/overlap controls.",
        "inputs": "SRC_IMAGE_DIR, SRC_MASK_DIR, crop, patch size and overlap.",
        "outputs": "Paired exported patches; training only when requested.",
        "caution": "Review PATCH_ONLY/RUN_TRAIN and output paths before running; downloading this script does not copy its dependencies.",
    },
    "config": {
        "name": "Sensor and model configuration",
        "path": MODEL + "config_param.py",
        "purpose": "Source of truth for sensor profiles, class labels and environment-driven toggles.",
        "inputs": "SENSOR_PROFILE, data paths, spectral/attention flags and class weights.",
        "outputs": "Resolved model and training settings.",
    },
    "architecture": {
        "name": "U-Net and spectral modules",
        "path": MODEL + "model/unet_model_architecture.py",
        "purpose": "Reuse the spatial backbone, spectral adapters and channel-attention components.",
        "inputs": "Matching input-channel order and architecture configuration.",
        "outputs": "Three-class logits and supported intermediate spectral weights.",
    },
    "training": {
        "name": "Site-specific model training",
        "path": MODEL + "main_site_specific_models.py",
        "purpose": "Train and evaluate configured models with the original workflow.",
        "inputs": "Aligned image/mask patches, spatial splits and project model environment.",
        "outputs": "Checkpoints, split manifests and metrics.",
        "caution": "A reusable entry point, not a one-click paper reproduction. Match the saved configuration and splits.",
    },
    "augmentation": {
        "name": "Paired training augmentation",
        "path": MODEL + "dataset/data_augmentation.py",
        "purpose": "Reuse paired geometric and sensor-specific radiometric transformations.",
        "inputs": "Reflectance patches, masks and augmentation configuration.",
        "outputs": "Augmented predictor/mask pairs with ignore semantics preserved.",
    },
    "weights": {
        "name": "NPV-weight sensitivity experiment",
        "path": "scripts/run_npv_weight_sensitivity.py",
        "purpose": "Prepare, train and summarise controlled NPV-weight experiments.",
        "inputs": "Fixed architecture/splits, seed and requested NPV weights.",
        "outputs": "Per-fold validation/test metrics and summaries.",
        "caution": "Current defaults include weight 1.5 as well as 1, 2 and 3. The paper reports the 1/2/3 comparison; select the intended subset explicitly.",
    },
    "rf_train": {
        "name": "Random Forest: train and evaluate",
        "path": RF + "Scripts/run_random_forest_baseline.py",
        "purpose": "Train fold-matched per-pixel RF baselines and compute held-out metrics.",
        "inputs": "--image-dir, --mask-dir, --split-root, --output-dir; BE/NPV/PV class order.",
        "outputs": "random_forest_fold_<fold>.joblib, experiment.json and metrics.",
        "caution": "Preserve the training band order, reflectance scaling and fold splits. Do not mix 296-band FX10-FX17 models with MICA predictors.",
    },
    "rf_zero": {
        "name": "Random Forest: frozen-model zero-shot evaluation",
        "path": RF + "Scripts/evaluate_random_forest_zero_shot.py",
        "purpose": "Evaluate saved fold models on explicit external image/mask pairs without training.",
        "inputs": "--model-dir, paired --image/--mask, --folds and --output-dir.",
        "outputs": "zero_shot_per_fold_metrics.csv, zero_shot_summary.csv and JSON.",
        "caution": "Loads joblib models: use only trusted files and the training-compatible scikit-learn environment.",
    },
    "rf_few_shot": {
        "name": "Random Forest: few-shot target-site adaptation",
        "path": RF + "Scripts/adapt_random_forest_few_shot.py",
        "purpose": "Adapt a saved source-site RF fold model to a target site using a small "
                   "labelled adaptation set, comparing zero-shot, warm-start and target-only RF.",
        "inputs": "--model-path (source .joblib), paired --adapt/--val/--test image+mask lists.",
        "outputs": "few_shot_adaptation.json: zero_shot/warm_start/target_only metrics per setting.",
        "caution": "The pilot protocol reuses tiles already scored under zero-shot evaluation "
                   "(2,4 adapt / 7 val / 8,15 test of the same five SASMDD0013 tiles): exploratory "
                   "adaptation on previously-seen tiles, not a new blind external test.",
    },
    "finetune_site13": {
        "name": "CNN: few-shot target-site fine-tuning (site 13)",
        "path": "scripts/run_site13_mica_finetune.sh",
        "purpose": "Continue training a frozen source-site (SASMDD0001) MICA checkpoint on a "
                   "small number of labelled SASMDD0013 tiles, then evaluate on the remainder.",
        "inputs": "MICA_RESOLUTION (05 or 10); PRETRAINED_WEIGHTS_PATH source checkpoint; "
                   "SITE13_TRAIN_IDS/VAL_IDS/TEST_IDS (2,4 adapt / 7 val / 8,15 test by default).",
        "outputs": "Fine-tuned checkpoint under OUTPUT_ROOT/model, plus protocol.json provenance "
                   "and a training.log; run the existing inference module against that checkpoint "
                   "to get predictions.",
        "caution": "Same exploratory-adaptation caveat as the RF few-shot script above: the five "
                   "SASMDD0013 tiles were already used for zero-shot evaluation. Run with "
                   "PRECHECK_ONLY=1 first to verify the checkpoint and splits before training.",
    },
    "rf_checkpoints": {
        "name": "Random Forest checkpoint provenance",
        "path": RF + "Data/Model_pkls/README.md",
        "purpose": "Locate the three local fold models and their original data-drive provenance.",
        "inputs": "Trusted model binaries and matching experiment.json.",
        "outputs": "Guidance for reusing existing RF models rather than retraining.",
        "caution": "Each local file exceeds 100 MB. Models remain outside this portable package; use the checkpoint inventory below.",
    },
    "pca": {
        "name": "Fold-specific training-only PCA",
        "path": "scripts/generate_fold_specific_pca10.py",
        "purpose": "Fit PCA on training tiles only and transform tiles using fold-specific bases.",
        "inputs": "Training split lists, hyperspectral predictors and configured PCA settings.",
        "outputs": "Fold-specific transformed predictor tiles and metadata.",
    },
    "ss3fcn": {
        "name": "SS3FCN baseline architecture",
        "path": MODEL + "model/ss3fcn.py",
        "purpose": "Reuse the spectral-spatial CNN baseline in the project training harness.",
        "inputs": "Configured spectral input channels and training protocol.",
        "outputs": "BE/NPV/PV segmentation logits.",
    },
    "inference": {
        "name": "Streaming raster inference",
        "path": MODEL + "inference_FVCmapping_streaming.py",
        "purpose": "Predict large rasters one window at a time.",
        "inputs": "Raster, checkpoint and matching architecture/channel configuration.",
        "outputs": "Georeferenced class raster.",
    },
    "uncertainty": {
        "name": "Streaming Monte Carlo uncertainty",
        "path": MODEL + "inference_tile_uncertainty_streaming.py",
        "purpose": "Reuse the existing MC-dropout implementation for one raster.",
        "inputs": "Predictor, compatible checkpoint, dropout passes and valid-pixel mask.",
        "outputs": "Raw epistemic-uncertainty raster.",
    },
    "external": {
        "name": "Independent external-mask evaluation",
        "path": MODEL + "metrics/evaluate_external_validation.py",
        "purpose": "Evaluate frozen prediction rasters against reviewed external references.",
        "inputs": "PRED_DIR, MASK_DIR, CLASS_LABELS and optional OUTPUT_CSV/provenance settings.",
        "outputs": "Per-tile metrics, aggregate diagnostics and confusion matrices.",
    },
    "spectra": {
        "name": "Predicted-class reflectance spectra",
        "path": MODEL + "post_inference/cnn_class_mean_spectra.py",
        "purpose": "Extract class-conditioned spectra from matching predictor/prediction rasters.",
        "inputs": "Reflectance cube, aligned class raster and wavelength metadata.",
        "outputs": "Class-mean spectral tables and figures.",
    },
    "indices": {
        "name": "Spectral-index distributions",
        "path": MODEL + "post_inference/spectral_index_class_distribution.py",
        "purpose": "Calculate spectral indices and summaries by predicted class.",
        "inputs": "Original reflectance predictors, prediction tiles and wavelength metadata.",
        "outputs": "Index maps, selected-band metadata and class-wise distributions.",
    },
    "importance": {
        "name": "Learned spectral relevance",
        "path": MODEL + "post_inference/spectral_relevance_best_model.py",
        "purpose": "Extract and visualise trained-model spectral relevance.",
        "inputs": "Compatible trained checkpoint, predictor and model configuration.",
        "outputs": "Per-wavelength relevance diagnostics.",
    },
    "permutation": {
        "name": "Spectral permutation importance",
        "path": MODEL + "post_inference/spectral_permutation_importance.py",
        "purpose": "Measure metric degradation after jointly permuting spectral regions.",
        "inputs": "Trained model, labelled predictors, spectral regions and repeat/seed settings.",
        "outputs": "Class-wise metric-drop tables and plots.",
    },
    "stratified": {
        "name": "Uncertainty/confusion-stratified spectra",
        "path": MODEL + "post_inference/uncertainty_stratified_spectra.py",
        "purpose": "Compare reflectance among uncertainty strata and confusion groups.",
        "inputs": "Aligned predictor, prediction, uncertainty and optional reference rasters.",
        "outputs": "Stratified spectral summaries and figures.",
    },
    "onnx": {
        "name": "Hyperspectral ONNX export driver",
        "path": "scripts/export_hyspec_best_onnx_docker.sh",
        "purpose": "Export a selected hyperspectral checkpoint through the existing Docker workflow.",
        "inputs": "Configured checkpoint, matching model settings and Docker runtime.",
        "outputs": "ONNX export and associated metadata.",
    },
    "trt": {
        "name": "TensorRT build and benchmark",
        "path": "jetsonOrinAGX/scripts/build_and_benchmark_trt.py",
        "purpose": "Build engines from ONNX and record timing/size diagnostics using trtexec.",
        "inputs": "ONNX models, JetPack/TensorRT and configured sensor model directories.",
        "outputs": "TensorRT engines, benchmark logs and parsed summaries.",
        "caution": "This builder also tries pure FP16. The paper excludes non-finite engines and reports validated mixed precision; timing alone does not establish parity.",
    },
    "trt_precision": {
        "name": "TensorRT precision-control helper",
        "path": "jetsonOrinAGX/scripts/trt_force_last_layers_fp32.py",
        "purpose": "Support precision-constrained engine construction.",
        "inputs": "ONNX graph, TensorRT environment and precision constraints.",
        "outputs": "Precision-constrained engine; validate finite logits and prediction parity separately.",
    },
    "trt_parity": {
        "name": "TensorRT parity notebook",
        "path": "jetsonOrinAGX/notebooks/03_trt_parity.ipynb",
        "purpose": "Inspect the original deployment parity workflow.",
        "inputs": "Matching PyTorch, ONNX and TensorRT artifacts with representative input patches.",
        "outputs": "Parity diagnostics; source notebook outputs are cleared in the workflow snapshot.",
    },
}

TOPIC_MODULES = {
    "Methods": {
        "Study context and objectives": ("paths", "labels", "resolution"),
        "Data and reference labels": ("paths", "labels", "resample_labels", "resolution", "patches"),
        "Model variants and augmentation": ("config", "architecture", "augmentation", "training"),
        "Spatial design and evaluation": ("patches", "resolution", "config", "inference", "uncertainty", "external"),
        "Spectral analysis and deployment": ("spectra", "indices", "importance", "permutation", "stratified", "onnx", "trt", "trt_precision", "trt_parity"),
    },
    "Results": {
        "M1–M5 ablation and class weights": ("config", "training", "architecture", "weights"),
        "Baseline methods": ("rf_train", "rf_zero", "rf_checkpoints", "pca", "ss3fcn", "training"),
        "Resolution, patches and uncertainty": ("resolution", "patches", "inference", "uncertainty"),
        "Zero-shot cross-site validation": (
            "external", "rf_zero", "rf_checkpoints", "inference",
            "finetune_site13", "rf_few_shot",
        ),
        "Spectral characterisation": ("spectra", "indices", "importance", "permutation", "stratified"),
        "Edge deployment": ("onnx", "trt", "trt_precision", "trt_parity"),
    },
    "Discussion": {
        "NPV-aware segmentation & baselines": (
            "config", "architecture", "training", "weights",
            "rf_train", "rf_zero", "pca", "ss3fcn",
        ),
        "Resolution, patch scale & cross-site transfer": (
            "resolution", "patches", "inference", "external", "rf_zero",
            "finetune_site13", "rf_few_shot",
        ),
        "Spectral interpretability": ("spectra", "indices", "importance", "permutation", "stratified"),
        "Edge-inference feasibility": ("onnx", "trt", "trt_precision", "trt_parity"),
        "Limitations, future work & conclusions": tuple(MODULES),
    },
}


def module_ids(section: str, topic: str | None) -> tuple[str, ...]:
    if section in {"Overview", "Reproduce"}:
        return tuple(MODULES)
    return TOPIC_MODULES[section][topic]


async def source_bytes(root: Path, manifest: dict, module_id: str) -> bytes:
    record = manifest["modules"][module_id]
    path = root / "workflow" / MODULES[module_id]["path"]
    content = await read_bytes(root, path)
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError(f"Reusable source changed; refresh its manifest: {path}")
    return content


async def load_reuse(root: Path) -> dict:
    manifest = json.loads((await read_bytes(root, root / "data/reuse.json")).decode("utf-8"))
    if (
        manifest["schema_version"] != 1
        or set(manifest["modules"]) != set(MODULES)
        or "examples" not in manifest
    ):
        raise ValueError("Reusable-module manifest is outdated; run refresh_reuse.py.")
    return manifest


def checkpoint_families(ids: tuple[str, ...]) -> set[str]:
    result = set()
    if any(key.startswith("rf_") for key in ids):
        result.add("Random Forest")
    if any(key in ids for key in (
        "config", "training", "architecture", "weights", "ss3fcn", "inference",
        "uncertainty", "importance", "permutation", "onnx", "finetune_site13",
    )):
        result.add("CNN")
    if any(key in ids for key in ("onnx", "trt", "trt_precision", "trt_parity")):
        result.add("Deployment")
    return result
