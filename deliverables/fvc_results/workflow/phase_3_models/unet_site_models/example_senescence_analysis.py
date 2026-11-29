#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Example: Linking Senescence Detection to Your FVC Model (10-band or FX10/FX17)

This script shows how to:
1. Configure senescence traits for either:
   - 10-band multispectral (band_mapping)
   - Hyperspectral (wavelengths_nm), including FX10 / FX17 ranges
2. Analyze which spectral bands detect PV ↔ NPV separation (senescence/drying)
3. Compute sensor-aware senescence traits
4. Visualize results

NOTE: This is analysis code. Your model must still be trained with the same number of input channels
as the imagery you pass in (10 vs 224 vs 112 vs concatenated FX10+FX17).
"""

import os
import json
import numpy as np
import torch

from model.senescence_analysis import (
    SenescenceDetector,
    create_senescence_aware_loss,
)
import config_param


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message and "cuda" in message


# ==============================================================================
# MODE SELECT
# ==============================================================================
# Choose ONE:
#   MODE = "10B"      -> 10-band multispectral mapping
#   MODE = "MICA"     -> alias for 10-band multispectral mapping
#   MODE = "MULTISPEC"-> alias for 10-band multispectral mapping
#   MODE = "FX10"     -> hyperspectral FX10 (VIS–NIR)
#   MODE = "FX17"     -> hyperspectral FX17 (NIR–SWIR)
#   MODE = "FX10+FX17"-> concatenated hyperspectral cube with combined wavelength list
MODE = os.environ.get("SENESCENCE_MODE", "10B").upper()
if MODE in {"MICA", "MULTISPEC"}:
    MODE = "10B"


# ==============================================================================
# 10-band multispectral setup (your existing mapping)
# ==============================================================================
# Wavelengths example: [444, 475, 531, 560, 650, 668, 705, 717, 740, 842]
BAND_MAPPING_10B = {
    "blue": 1,      # ~475 nm
    "green": 3,     # ~560 nm
    "red": 5,       # ~668 nm
    "red_edge": 7,  # ~717 nm (or choose 705/740 depending on your sensor)
    "nir": 9,       # ~842 nm
}
BAND_NAMES_10B = ["Blue-444", "Blue", "Green-531", "Green", "Red-650", "Red", "RE-705", "RE-717", "RE-740", "NIR"]


# ==============================================================================
# FX10 / FX17 wavelength grids (given your sensor specs)
# ==============================================================================
# FX10: nominally 224 bands from 397.765 to 1003.915 nm
# FX17: nominally 112 bands from 937.33 to 1719.595 nm
# In this repo, the pipeline can subset or drop bands (e.g., FX10 may be 196).
# When running in FX10/FX17 mode, size the wavelength grid to match IN_CHANNELS
# so trait extraction and printed summaries align with the actual tensor shape.
_in_ch = int(getattr(config_param, "IN_CHANNELS", 0) or 0)

_fx10_n = _in_ch if (MODE == "FX10" and _in_ch >= 20) else 224
_fx17_n = _in_ch if (MODE == "FX17" and _in_ch >= 20) else 112

FX10_WAVELENGTHS_NM = np.linspace(397.765, 1003.915, _fx10_n).astype(np.float32)
FX17_WAVELENGTHS_NM = np.linspace(937.33, 1719.595, _fx17_n).astype(np.float32)

# Combined (naive concat). You may prefer to drop overlap (937–1003 nm) once you know your registration strategy.
FX10_FX17_WAVELENGTHS_NM = np.concatenate([FX10_WAVELENGTHS_NM, FX17_WAVELENGTHS_NM]).astype(np.float32)


def band_names_from_wavelengths(wls_nm: np.ndarray, every: int = 10):
    """Human-readable band labels (don't print all 336 labels)."""
    names = []
    for i, wl in enumerate(wls_nm):
        if (i % every) == 0 or i == len(wls_nm) - 1:
            names.append(f"{wl:.0f}nm")
        else:
            names.append("")  # keep spacing aligned
    return names


def get_safe_band_label(idx: int, band_names: list, num_bands: int) -> str:
    """
    Safely get band label, handling index out of range.
    
    Args:
        idx: Band index
        band_names: List of band names (may be shorter than num_bands)
        num_bands: Actual number of bands in the data
    
    Returns:
        Band label string
    """
    if band_names and idx < len(band_names) and band_names[idx] != "":
        return band_names[idx]
    return f"band_{idx}"


# ==============================================================================
# Build detector according to mode
# ==============================================================================
if MODE == "10B":
    senescence_detector = SenescenceDetector(
        class_labels=config_param.class_labels,
        band_mapping=BAND_MAPPING_10B,
    )
    BAND_NAMES = BAND_NAMES_10B

elif MODE == "FX10":
    senescence_detector = SenescenceDetector(
        class_labels=config_param.class_labels,
        wavelengths_nm=FX10_WAVELENGTHS_NM,
    )
    BAND_NAMES = band_names_from_wavelengths(FX10_WAVELENGTHS_NM, every=12)

elif MODE == "FX17":
    senescence_detector = SenescenceDetector(
        class_labels=config_param.class_labels,
        wavelengths_nm=FX17_WAVELENGTHS_NM,
    )
    BAND_NAMES = band_names_from_wavelengths(FX17_WAVELENGTHS_NM, every=8)

elif MODE in ("FX10+FX17", "FX10FX17"):
    senescence_detector = SenescenceDetector(
        class_labels=config_param.class_labels,
        wavelengths_nm=FX10_FX17_WAVELENGTHS_NM,
    )
    BAND_NAMES = band_names_from_wavelengths(FX10_FX17_WAVELENGTHS_NM, every=18)

else:
    raise ValueError(f"Unknown MODE: {MODE}. Choose from: 10B, MICA, MULTISPEC, FX10, FX17, FX10+FX17")

print(f"🔬 Senescence analysis mode: {MODE}")


# ==============================================================================
# Analysis wrapper
# ==============================================================================
def analyze_senescence_from_model(model, dataloader, save_dir: str = "./senescence_results"):
    """
    Run senescence spectral analysis on a trained model.
    
    Args:
        model: Trained UNet model
        dataloader: DataLoader with validation imagery
        save_dir: Where to save plots/results
    
    Returns:
        dict: Averaged analysis results across batches
    """
    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device

    def _clone_dataloader(batch_size: int, pin_memory: bool):
        return torch.utils.data.DataLoader(
            dataloader.dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=dataloader.num_workers,
            pin_memory=pin_memory,
        )

    def _run_batches(active_model, active_device, active_loader):
        results = []
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(active_loader):
                images = images.to(active_device, non_blocking=active_device.type == "cuda")
                masks = masks.to(active_device, non_blocking=active_device.type == "cuda")

                result = senescence_detector.analyze_senescence_spectral_signature(
                    model=active_model,
                    images=images,
                    masks=masks,
                )
                results.append(result)

                if batch_idx >= 4:
                    break
        return results, active_model, active_device

    current_loader = dataloader
    current_batch_size = int(getattr(dataloader, "batch_size", 1) or 1)

    try:
        batch_results, model, device = _run_batches(model, device, current_loader)
    except Exception as exc:
        if device.type != "cuda" or not _is_cuda_oom(exc):
            raise

        retried_on_gpu = False
        while current_batch_size > 1:
            next_batch_size = max(1, current_batch_size // 2)
            if next_batch_size == current_batch_size:
                break
            print(
                f"⚠️ CUDA OOM during senescence analysis at batch_size={current_batch_size}; "
                f"retrying on GPU with batch_size={next_batch_size}."
            )
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            current_batch_size = next_batch_size
            current_loader = _clone_dataloader(current_batch_size, pin_memory=True)
            try:
                batch_results, model, device = _run_batches(model, device, current_loader)
                retried_on_gpu = True
                break
            except Exception as retry_exc:
                if not _is_cuda_oom(retry_exc):
                    raise
                exc = retry_exc

        if not retried_on_gpu:
            print("⚠️ CUDA OOM persisted; clearing cache and retrying on CPU.")
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            model = model.cpu()
            device = torch.device("cpu")
            current_loader = _clone_dataloader(current_batch_size, pin_memory=False)
            batch_results, model, device = _run_batches(model, device, current_loader)

    averaged = {}
    all_keys = sorted({key for result in batch_results for key in result.keys()})
    for key in all_keys:
        vals = [r[key] for r in batch_results if key in r]
        if not vals:
            continue
        if isinstance(vals[0], np.ndarray):
            averaged[key] = np.mean(vals, axis=0)
        else:
            averaged[key] = np.mean(vals)

    num_bands = config_param.IN_CHANNELS
    if "global_band_gate" in averaged:
        num_bands = len(averaged["global_band_gate"])
    elif "PV_band_sensitivity" in averaged:
        num_bands = len(averaged["PV_band_sensitivity"])
    elif "senescence_sensitivity" in averaged:
        num_bands = len(averaged["senescence_sensitivity"])
    
    # Generate band names list matching actual band count
    if num_bands != len(BAND_NAMES):
        print(f"⚠️  Band count mismatch: mode expects {len(BAND_NAMES)}, model has {num_bands}")
        print(f"    Auto-generating labels for {num_bands} bands...")
        
        # Auto-detect wavelengths or generate generic labels
        if MODE == "FX17" or num_bands == 112:
            actual_band_names = band_names_from_wavelengths(FX17_WAVELENGTHS_NM, every=8)
        elif MODE == "FX10" or num_bands == 224:
            actual_band_names = band_names_from_wavelengths(FX10_WAVELENGTHS_NM, every=12)
        elif MODE == "FX10+FX17" or num_bands == 336:
            actual_band_names = band_names_from_wavelengths(FX10_FX17_WAVELENGTHS_NM, every=18)
        else:
            # Generic fallback
            actual_band_names = [f"band_{i}" for i in range(num_bands)]
    else:
        actual_band_names = BAND_NAMES
    
    # Plot
    save_path = os.path.join(save_dir, "senescence_spectral_analysis.png")
    senescence_detector.plot_senescence_analysis(
        results=averaged,
        band_names=actual_band_names,
        save_path=save_path,
    )

    if "PV_band_sensitivity" in averaged and "NPV_band_sensitivity" in averaged:
        importance_save_path = os.path.join(save_dir, "senescence_band_importance_per_band.png")
        senescence_detector.plot_spectral_band_importance_detail(
            results=averaged,
            band_names=actual_band_names,
            save_path=importance_save_path,
        )

    if "senescence_sensitivity" in averaged:
        sensitivity_save_path = os.path.join(save_dir, "senescence_sensitivity_per_band.png")
        senescence_detector.plot_senescence_sensitivity_detail(
            results=averaged,
            band_names=actual_band_names,
            save_path=sensitivity_save_path,
        )

    senescence_detector.save_band_importance_csvs(averaged, actual_band_names, save_dir)
    senescence_detector.save_sensitivity_csvs(averaged, actual_band_names, save_dir)

    print("🔬 Analyzing senescence spectral signatures...")
    print(f"📊 Senescence analysis plot saved to {save_path}")
    if "global_band_gate" in averaged:
        print("📊 Grouped global adapter-gate summary included in senescence_spectral_analysis.png")
    if "PV_band_sensitivity" in averaged and "NPV_band_sensitivity" in averaged:
        print(f"📊 Detailed class-conditioned band-sensitivity plot saved to {importance_save_path}")
    if "senescence_sensitivity" in averaged:
        print(f"📊 Detailed sensitivity plot saved to {sensitivity_save_path}")

    results_json_path = os.path.join(save_dir, "senescence_results.json")
    with open(results_json_path, "w") as f:
        json.dump(convert_to_builtin(averaged), f, indent=2)
    print(f"💾 Senescence summary saved to {results_json_path}")
    
    # Print a compact summary
    print("\n" + "=" * 70)
    print("SENESCENCE / PV↔NPV SEPARATION SUMMARY")
    print("=" * 70)

    if "global_band_gate" in averaged:
        gate = averaged["global_band_gate"]
        top_gate_idx = np.argsort(gate)[-8:][::-1]
        print("\nTop global adapter-gate bands (class-agnostic):")
        for k, idx in enumerate(top_gate_idx, 1):
            label = get_safe_band_label(idx, actual_band_names, num_bands)
            print(f"  {k:2d}. {label:10s}  {gate[idx]:+.6f}")

    if "senescence_sensitivity" in averaged:
        sens = averaged["senescence_sensitivity"]
        top_idx = np.argsort(np.abs(sens))[-8:][::-1]
        print("\nTop |sensitivity| bands (masked-logit gradient NPV-PV):")
        for k, idx in enumerate(top_idx, 1):
            direction = "NPV" if sens[idx] > 0 else "PV"
            label = get_safe_band_label(idx, actual_band_names, num_bands)
            print(f"  {k:2d}. {label:10s}  {sens[idx]:+.8f}  favors {direction}")

        # Save a machine-readable version next to the PNG
        try:
            import csv

            csv_path = os.path.join(save_dir, "senescence_sensitivity_top8.csv")
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["rank", "band_index", "band_label", "sensitivity", "abs_sensitivity", "favors"])
                for k, idx in enumerate(top_idx, 1):
                    direction = "NPV" if sens[idx] > 0 else "PV"
                    label = get_safe_band_label(idx, actual_band_names, num_bands)
                    writer.writerow([k, int(idx), label, float(sens[idx]), float(abs(sens[idx])), direction])
            print(f"Saved top sensitivity table to: {csv_path}")
        except Exception as e:
            print(f"Warning: could not save sensitivity CSV. Reason: {e}")

    # Traits: show what you actually have (depends on sensor)
    print("\nTrait means (PV vs NPV) [available subset]:")
    for t in [
        "NDVI",
        "NDRE",
        "PSRI",
        "PWI_900_970",
        "NDWI_860_1240",
        "MSI_1600_817",
        "f1450_depth",
        "f1450_area",
        "ANMB1450",
        "NPVSI_BLUE_NIR",
        "NPVSI_BLUE_RE",
        "NPVSI_BLUE_SWIR_RE",
    ]:
        pk, nk = f"{t}_PV_mean", f"{t}_NPV_mean"
        if pk in averaged and nk in averaged:
            print(f"  {t:12s}: PV={averaged[pk]:+.4f}  NPV={averaged[nk]:+.4f}  Δ={averaged[pk]-averaged[nk]:+.4f}")

    print("\nTrait means (BE vs NPV) [available subset]:")
    for t in [
        "NDVI",
        "NDRE",
        "PSRI",
        "PWI_900_970",
        "NDWI_860_1240",
        "MSI_1600_817",
        "f1450_depth",
        "f1450_area",
        "ANMB1450",
        "NPVSI_BLUE_NIR",
        "NPVSI_BLUE_RE",
        "NPVSI_BLUE_SWIR_RE",
    ]:
        bk, nk = f"{t}_BE_mean", f"{t}_NPV_mean"
        if bk in averaged and nk in averaged:
            print(f"  {t:12s}: BE={averaged[bk]:+.4f}  NPV={averaged[nk]:+.4f}  Δ={averaged[bk]-averaged[nk]:+.4f}")

    print(f"\nTransition fraction (ambiguous PV↔NPV): {averaged.get('transition_fraction','n/a')}")
    print("=" * 70 + "\n")

    return averaged


def convert_to_builtin(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist() if obj.numel() > 1 else obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: convert_to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_builtin(v) for v in obj]
    return obj


# ==============================================================================
# Optional: training loss wrapper (unchanged)
# ==============================================================================
def get_senescence_aware_criterion(alpha_pv_npv: float = 2.0):
    from metrics.loss_functions import FocalLoss
    base = FocalLoss(alpha=1, gamma=2, ignore_index=-1)
    return create_senescence_aware_loss(alpha_pv_npv=alpha_pv_npv)(base)


if __name__ == "__main__":
    print("=" * 70)
    print("SENESCENCE DETECTION PIPELINE FOR FVC (10-band or FX10/FX17)")
    print("=" * 70)
    print(f"Mode: {MODE}")
    if MODE == "10B":
        print(f"10-band mapping keys: {list(BAND_MAPPING_10B.keys())}")
    else:
        wls = {"FX10": FX10_WAVELENGTHS_NM, "FX17": FX17_WAVELENGTHS_NM, "FX10+FX17": FX10_FX17_WAVELENGTHS_NM}[MODE]
        print(f"Wavelength range: {wls.min():.1f}–{wls.max():.1f} nm  (bands={len(wls)})")
    print("=" * 70)
