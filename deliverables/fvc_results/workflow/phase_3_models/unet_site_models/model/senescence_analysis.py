#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Senescence Detection and Analysis for FVC Classification (Sensor-aware)

Supports:
  • 10-band multispectral inputs (via band_mapping)
  • Hyperspectral inputs (via wavelengths_nm), including Specim FX10 (VIS–NIR) and FX17 (NIR–SWIR)

Key additions vs the original version:
  • Sensor-aware traits for PV↔NPV separation:
      - FX10: NDVI, NDRE, PSRI, PWI(900/970), SAVI
      - FX17: NDWI(860,1240), MSI(1600/817), and 1450 nm water absorption feature metrics
  • Continuum removal metrics around 1450 nm when SWIR coverage exists
  • Backwards-compatible API: SenescenceIndices.compute_all_indices still works for 10-band mapping
"""

from __future__ import annotations

import os
import csv
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------

def _ensure_bchw(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Ensure tensor is (B,C,H,W). Return (x_bchw, squeezed_flag)."""
    if x.ndim == 3:
        return x.unsqueeze(0), True
    if x.ndim == 4:
        return x, False
    raise ValueError(f"Expected (C,H,W) or (B,C,H,W). Got {tuple(x.shape)}")


def _safe_div(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return a / (b + eps)


def _nidx(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalized difference index (a-b)/(a+b)."""
    return (a - b) / (a + b + eps)


def _to_numpy_1d(arr: Union[np.ndarray, List[float], torch.Tensor]) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        out = arr
    elif isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    return out.astype(np.float32).reshape(-1)


def _num_channels(bands: torch.Tensor) -> int:
    """Return channel dimension C for (B,C,H,W) or (C,H,W)."""
    if bands.ndim == 4:
        return int(bands.shape[1])
    if bands.ndim == 3:
        return int(bands.shape[0])
    raise ValueError(f"Expected (C,H,W) or (B,C,H,W). Got {tuple(bands.shape)}")


def _match_wavelengths_to_bands(
    wavelengths_nm: Union[np.ndarray, List[float], torch.Tensor],
    bands: torch.Tensor,
) -> np.ndarray:
    """Ensure wavelength vector length matches the band/channel count.

    In practice, some pipelines subset or drop bands (e.g., FX10 not always 224).
    When wavelengths length != C, we resample wavelengths linearly over the same
    min/max range to length C. This keeps wavelength-based trait lookups (e.g.,
    ~670 nm, ~860 nm) stable and prevents out-of-bounds indexing.
    """
    wls = _to_numpy_1d(wavelengths_nm)
    c = _num_channels(bands)
    if wls.shape[0] == c:
        return wls
    if wls.size == 0:
        raise ValueError("wavelengths_nm is empty.")
    wl_min, wl_max = float(np.min(wls)), float(np.max(wls))
    return np.linspace(wl_min, wl_max, c, dtype=np.float32)


def nearest_wl_index(wavelengths_nm: Union[np.ndarray, List[float], torch.Tensor], target_nm: float) -> int:
    wls = _to_numpy_1d(wavelengths_nm)
    return int(np.argmin(np.abs(wls - float(target_nm))))


def get_band_by_index(bands: torch.Tensor, idx: int) -> torch.Tensor:
    """bands: (B,C,H,W) or (C,H,W) -> returns (B,H,W) or (H,W)."""
    if bands.ndim == 4:
        return bands[:, idx, :, :]
    return bands[idx, :, :]


def get_band_by_wavelength(
    bands: torch.Tensor,
    wavelengths_nm: Union[np.ndarray, List[float], torch.Tensor],
    target_nm: float,
) -> Tuple[torch.Tensor, int, float]:
    """
    Return (band, idx, wl_at_idx)
    """
    # Make this robust to cases where the dataset/model has fewer (or more)
    # channels than the nominal wavelength grid.
    wls = _match_wavelengths_to_bands(wavelengths_nm, bands)
    idx = nearest_wl_index(wls, target_nm)
    wl = float(wls[idx])
    band = get_band_by_index(bands, idx)
    return band, idx, wl


# -----------------------------------------------------------------------------
# Continuum removal feature metrics (for SWIR, e.g. FX17)
# -----------------------------------------------------------------------------

def continuum_remove_feature(
    bands: torch.Tensor,
    wavelengths_nm: Union[np.ndarray, List[float], torch.Tensor],
    wl_min: float,
    wl_max: float,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """
    Continuum removal + feature metrics for a spectral window [wl_min, wl_max].

    Outputs:
      - depth: (B,H,W) max(1 - CR) in window
      - area:  (B,H,W) integral of (1 - CR) across window (trapezoid)
      - anmb:  (B,H,W) area / depth (shape-normalised metric)
    """
    x, squeezed = _ensure_bchw(bands)
    device = x.device

    wls = _match_wavelengths_to_bands(wavelengths_nm, x)

    mask = (wls >= wl_min) & (wls <= wl_max)
    idxs = np.where(mask)[0]
    if idxs.size < 3:
        raise ValueError(f"Need >=3 bands in [{wl_min},{wl_max}] nm for continuum removal, got {idxs.size}.")

    xw = x[:, idxs, :, :]  # (B,W,H,W)
    wl_w = torch.from_numpy(wls[idxs]).to(device)  # (W,)

    # Continuum line between endpoints
    wl0, wl1 = wl_w[0], wl_w[-1]
    y0 = xw[:, 0, :, :]
    y1 = xw[:, -1, :, :]
    t = (wl_w - wl0) / (wl1 - wl0 + eps)
    t = t.view(1, -1, 1, 1)

    cont = y0.unsqueeze(1) + (y1 - y0).unsqueeze(1) * t  # (B,W,H,W)
    cr = xw / (cont + eps)
    absorb = torch.clamp(1.0 - cr, min=0.0)

    depth = torch.amax(absorb, dim=1)  # (B,H,W)

    dlam = (wl_w[1:] - wl_w[:-1]).view(1, -1, 1, 1)  # (1,W-1,1,1)
    area = torch.sum(0.5 * (absorb[:, 1:, :, :] + absorb[:, :-1, :, :]) * dlam, dim=1)

    anmb = area / (depth + eps)

    if squeezed:
        depth, area, anmb = depth.squeeze(0), area.squeeze(0), anmb.squeeze(0)

    return {"depth": depth, "area": area, "anmb": anmb}


# -----------------------------------------------------------------------------
# Indices / Traits
# -----------------------------------------------------------------------------

class SenescenceIndices:
    """
    BACKWARDS-COMPATIBLE multispectral indices (10-band mode).

    Your existing pipeline imports:
      from model.senescence_analysis import SenescenceIndices
    and calls:
      SenescenceIndices.compute_all_indices(bands, band_mapping)
    That still works.
    """

    @staticmethod
    def compute_ndvi(red: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        return _nidx(nir, red)

    @staticmethod
    def compute_psri(blue: torch.Tensor, red: torch.Tensor, red_edge: torch.Tensor) -> torch.Tensor:
        return _safe_div((red - blue), red_edge)

    @staticmethod
    def compute_ndwi_green_nir(green: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        # Legacy NDWI used in your original file
        return _nidx(green, nir)

    @staticmethod
    def compute_cri(blue: torch.Tensor, green: torch.Tensor) -> torch.Tensor:
        return (1.0 / (blue + 1e-8)) - (1.0 / (green + 1e-8))

    @staticmethod
    def compute_savi(red: torch.Tensor, nir: torch.Tensor, L: float = 0.5) -> torch.Tensor:
        return ((nir - red) / (nir + red + L + 1e-8)) * (1 + L)

    @staticmethod
    def compute_all_indices(bands: torch.Tensor, band_mapping: Dict[str, int]) -> Dict[str, torch.Tensor]:
        """
        10-band / multispectral mode. Requires keys:
          'blue', 'green', 'red', 'nir'
        Optional:
          'red_edge'
        """
        indices: Dict[str, torch.Tensor] = {}

        blue = get_band_by_index(bands, band_mapping["blue"])
        green = get_band_by_index(bands, band_mapping["green"])
        red = get_band_by_index(bands, band_mapping["red"])
        nir = get_band_by_index(bands, band_mapping["nir"])

        indices["NDVI"] = SenescenceIndices.compute_ndvi(red, nir)
        indices["NDWI"] = SenescenceIndices.compute_ndwi_green_nir(green, nir)
        indices["CRI"] = SenescenceIndices.compute_cri(blue, green)
        indices["SAVI"] = SenescenceIndices.compute_savi(red, nir)

        if "red_edge" in band_mapping:
            red_edge = get_band_by_index(bands, band_mapping["red_edge"])
            indices["PSRI"] = SenescenceIndices.compute_psri(blue, red, red_edge)

        return indices


class SenescenceTraits:
    """
    Sensor-aware traits for both multispectral (band_mapping) and hyperspectral (wavelengths_nm).

    Minimal trait set for PV vs NPV (senescence/drying):
      - NDVI, SAVI
      - NDRE + PSRI (if red-edge available)
      - PWI(900/970) (if ~970 available)
      - NDWI(860,1240), MSI(1600/817) (if SWIR available)
      - 1450 nm absorption feature metrics (if SWIR window exists)
    """

    @staticmethod
    def ndvi(red: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        return _nidx(nir, red)

    @staticmethod
    def savi(red: torch.Tensor, nir: torch.Tensor, L: float = 0.5) -> torch.Tensor:
        return ((nir - red) / (nir + red + L + 1e-8)) * (1 + L)

    @staticmethod
    def ndre(re: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        return _nidx(nir, re)

    @staticmethod
    def psri(blue: torch.Tensor, red: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        return _safe_div((red - blue), re)

    @staticmethod
    def pwi(r900: torch.Tensor, r970: torch.Tensor) -> torch.Tensor:
        return _safe_div(r900, r970)

    @staticmethod
    def ndwi_860_1240(r860: torch.Tensor, r1240: torch.Tensor) -> torch.Tensor:
        return _nidx(r860, r1240)

    @staticmethod
    def msi_1600_817(r1600: torch.Tensor, r817: torch.Tensor) -> torch.Tensor:
        return _safe_div(r1600, r817)

    @staticmethod
    def npvsi_blue_nir(blue: torch.Tensor, nir: torch.Tensor) -> torch.Tensor:
        return _safe_div(blue, nir)

    @staticmethod
    def npvsi_blue_re(blue: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        return _safe_div(blue, re)

    @staticmethod
    def npvsi_blue_swir_re(blue: torch.Tensor, swir: torch.Tensor, re: torch.Tensor) -> torch.Tensor:
        avg_signal = (blue + swir) / 2.0
        return _nidx(avg_signal, re)

    @staticmethod
    def compute(
        bands: torch.Tensor,
        *,
        band_mapping: Optional[Dict[str, int]] = None,
        wavelengths_nm: Optional[Union[np.ndarray, List[float], torch.Tensor]] = None,
        compute_feature_1450: bool = True,
        feature1450_window: Tuple[float, float] = (1300.0, 1650.0),
    ) -> Dict[str, torch.Tensor]:
        """
        bands: (B,C,H,W) or (C,H,W)
        Provide either band_mapping (10 bands) OR wavelengths_nm (hyperspectral).
        """
        traits: Dict[str, torch.Tensor] = {}

        if wavelengths_nm is None and band_mapping is None:
            raise ValueError("Provide either band_mapping (10 bands) or wavelengths_nm (hyperspectral).")

        # --- Multispectral / 10-band
        if wavelengths_nm is None and band_mapping is not None:
            blue = get_band_by_index(bands, band_mapping["blue"])
            red = get_band_by_index(bands, band_mapping["red"])
            nir = get_band_by_index(bands, band_mapping["nir"])

            traits["NDVI"] = SenescenceTraits.ndvi(red, nir)
            traits["SAVI"] = SenescenceTraits.savi(red, nir)
            traits["NPVSI_BLUE_NIR"] = SenescenceTraits.npvsi_blue_nir(blue, nir)

            if "red_edge" in band_mapping:
                re = get_band_by_index(bands, band_mapping["red_edge"])
                traits["NDRE"] = SenescenceTraits.ndre(re, nir)
                traits["PSRI"] = SenescenceTraits.psri(blue, red, re)
                traits["NPVSI_BLUE_RE"] = SenescenceTraits.npvsi_blue_re(blue, re)

            # Optional: keep your legacy NDWI(green,NIR) if mapping includes green
            if "green" in band_mapping:
                green = get_band_by_index(bands, band_mapping["green"])
                traits["NDWI_green_nir"] = _nidx(green, nir)

            return traits

        # --- Hyperspectral (FX10/FX17/combined)
        wls = _to_numpy_1d(wavelengths_nm)
        wl_min, wl_max = float(wls.min()), float(wls.max())

        blue, _, _ = get_band_by_wavelength(bands, wls, 500.0)
        red,  _, _ = get_band_by_wavelength(bands, wls, 670.0)
        re,   _, _ = get_band_by_wavelength(bands, wls, 720.0)
        nir,  _, _ = get_band_by_wavelength(bands, wls, 860.0)

        blue_416, _, _ = get_band_by_wavelength(bands, wls, 416.0)
        re_713, _, _ = get_band_by_wavelength(bands, wls, 713.0)
        nir_901, _, _ = get_band_by_wavelength(bands, wls, 901.0)

        traits["NDVI"] = SenescenceTraits.ndvi(red, nir)
        traits["SAVI"] = SenescenceTraits.savi(red, nir)
        traits["NDRE"] = SenescenceTraits.ndre(re, nir)
        traits["PSRI"] = SenescenceTraits.psri(blue, red, re)
        traits["NPVSI_BLUE_NIR"] = SenescenceTraits.npvsi_blue_nir(blue_416, nir_901)
        traits["NPVSI_BLUE_RE"] = SenescenceTraits.npvsi_blue_re(blue_416, re_713)

        # Water stress around 970 nm (available in FX10 and FX17 overlap region)
        if wl_max >= 975.0 and wl_min <= 900.0:
            r900, _, _ = get_band_by_wavelength(bands, wls, 900.0)
            r970, _, _ = get_band_by_wavelength(bands, wls, 970.0)
            traits["PWI_900_970"] = SenescenceTraits.pwi(r900, r970)

        # SWIR moisture indices (FX17)
        if wl_max >= 1240.0:
            r1240, _, _ = get_band_by_wavelength(bands, wls, 1240.0)
            traits["NDWI_860_1240"] = SenescenceTraits.ndwi_860_1240(nir, r1240)

        if wl_max >= 1303.0:
            r1303, _, _ = get_band_by_wavelength(bands, wls, 1303.0)
            traits["NPVSI_BLUE_SWIR_RE"] = SenescenceTraits.npvsi_blue_swir_re(blue_416, r1303, re_713)

        if wl_max >= 1600.0:
            r1600, _, _ = get_band_by_wavelength(bands, wls, 1600.0)
            r817,  _, _ = get_band_by_wavelength(bands, wls, 817.0)
            traits["MSI_1600_817"] = SenescenceTraits.msi_1600_817(r1600, r817)

        # 1450 nm water absorption feature metrics
        if compute_feature_1450 and (wl_min <= feature1450_window[0]) and (wl_max >= feature1450_window[1]):
            feat = continuum_remove_feature(bands, wls, feature1450_window[0], feature1450_window[1])
            traits["f1450_depth"] = feat["depth"]
            traits["f1450_area"] = feat["area"]
            traits["ANMB1450"] = feat["anmb"]

        return traits


# -----------------------------------------------------------------------------
# Detector / analysis
# -----------------------------------------------------------------------------

class SenescenceDetector:
    """
    Analyzes model predictions and spectral traits to interpret PV↔NPV separation.

    Backwards compatible initialisation:
      SenescenceDetector(band_mapping=..., class_labels=...)

    Preferred initialisation:
      SenescenceDetector(class_labels=..., band_mapping=...)
      SenescenceDetector(class_labels=..., wavelengths_nm=...)
    """

    def __init__(
        self,
        class_labels: Optional[Dict[str, int]] = None,
        band_mapping: Optional[Dict[str, int]] = None,
        wavelengths_nm: Optional[Union[np.ndarray, List[float], torch.Tensor]] = None,
        **kwargs,
    ):
        # Allow legacy keyword usage: SenescenceDetector(band_mapping=..., class_labels=...)
        if class_labels is None:
            class_labels = kwargs.get('class_labels', None)
        if band_mapping is None:
            band_mapping = kwargs.get('band_mapping', None)
        if wavelengths_nm is None:
            wavelengths_nm = kwargs.get('wavelengths_nm', None)

        if class_labels is None:
            raise ValueError('class_labels must be provided')
        self.band_mapping = band_mapping
        self.wavelengths_nm = wavelengths_nm

        self.class_labels = class_labels
        self.be_index = class_labels.get("BE", 0)
        self.pv_index = class_labels.get("PV", 2)
        self.npv_index = class_labels.get("NPV", 1)

        if self.band_mapping is None and self.wavelengths_nm is None:
            raise ValueError("Provide band_mapping (10 bands) or wavelengths_nm (hyperspectral).")

    def identify_senescent_pixels(
        self,
        predictions: torch.Tensor,
        probabilities: torch.Tensor,
        threshold: float = 0.3,
    ) -> torch.Tensor:
        """
        Identify pixels likely in PV↔NPV transition (ambiguous boundary):
          pv_prob > threshold and npv_prob > threshold
        """
        pv_prob = probabilities[:, self.pv_index, :, :]
        npv_prob = probabilities[:, self.npv_index, :, :]
        return ((pv_prob > threshold) & (npv_prob > threshold)).float()

    def compute_senescence_severity(self, bands: torch.Tensor) -> torch.Tensor:
        """
        Severity proxy (0..1) using whichever traits are available.
        - For 10 bands: NDVI + (legacy) NDWI(green,NIR) if present
        - For hyperspectral: NDVI + NDWI(860,1240) + MSI + ANMB1450 when available
        """
        traits = SenescenceTraits.compute(
            bands,
            band_mapping=self.band_mapping,
            wavelengths_nm=self.wavelengths_nm,
            compute_feature_1450=True,
        )

        # Helper: simple min-max normalisation per batch/tensor
        def norm01(x: torch.Tensor) -> torch.Tensor:
            x_min = torch.nanmin(x)
            x_max = torch.nanmax(x)
            return (x - x_min) / (x_max - x_min + 1e-8)

        comps = []
        weights = []

        if "NDVI" in traits:
            comps.append(1.0 - norm01(traits["NDVI"]))  # low NDVI -> more senescent
            weights.append(0.35)

        if "NDWI_860_1240" in traits:
            comps.append(1.0 - norm01(traits["NDWI_860_1240"]))
            weights.append(0.35)
        elif "NDWI_green_nir" in traits:
            comps.append(1.0 - norm01(traits["NDWI_green_nir"]))
            weights.append(0.35)

        if "MSI_1600_817" in traits:
            comps.append(norm01(traits["MSI_1600_817"]))  # high MSI -> dryer
            weights.append(0.15)

        if "ANMB1450" in traits:
            comps.append(norm01(traits["ANMB1450"]))
            weights.append(0.15)

        if not comps:
            raise RuntimeError("No traits available to compute severity (check mapping / wavelengths).")

        wsum = float(np.sum(weights))
        severity = torch.zeros_like(comps[0])
        for c, w in zip(comps, weights):
            severity = severity + (w / wsum) * c

        return torch.clamp(severity, 0.0, 1.0)

    def analyze_senescence_spectral_signature(
        self,
        model: nn.Module,
        images: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, Union[np.ndarray, float]]:
        """
        Analyze:
          • global spectral adapter gate (class-agnostic)
          • PV vs NPV masked-logit gradient sensitivity per band
          • PV / NPV / BE trait means (sensor-aware traits)
        """
        model.eval()
        results: Dict[str, Union[np.ndarray, float]] = {}

        # Gradient-based sensitivity analysis requires floating point inputs.
        # Training/inference may use int16 storage to save memory, so upcast here.
        if isinstance(images, torch.Tensor) and not images.dtype.is_floating_point:
            images = images.float()

        if masks.ndim == 4:
            masks = masks.squeeze(1)

        def _masked_logit_band_sensitivity(
            grad_images: torch.Tensor,
            grad_logits: torch.Tensor,
            class_mask: torch.Tensor,
            class_idx: int,
        ) -> Optional[np.ndarray]:
            if not class_mask.any():
                return None

            class_logits = grad_logits[:, class_idx, :, :]
            score = class_logits[class_mask].mean()
            grads = torch.autograd.grad(score, grad_images, retain_graph=True, allow_unused=False)[0]
            band_sensitivity = grads.abs().mean(dim=(0, 2, 3))
            return band_sensitivity.detach().cpu().numpy()

        with torch.no_grad():
            logits = model(images)  # This populates spectral_attention_weights
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            # Store transition fraction (useful summary)
            trans = self.identify_senescent_pixels(preds, probs, threshold=0.30)
            results["transition_fraction"] = float(trans.mean().item())

            # Global adapter gate (class-agnostic, per-channel)
            # Handle both wrapped (UNetModule) and unwrapped (UNetModel) cases
            unet_model = model.model if hasattr(model, 'model') else model
            
            if hasattr(unet_model, "spectral_attention_weights") and len(unet_model.spectral_attention_weights) > 0:
                print(f"✅ Found spectral attention weights: {list(unet_model.spectral_attention_weights.keys())}")
                
                input_attention = unet_model.spectral_attention_weights.get("input", None)
                if input_attention is not None:
                    print(f"   Input attention shape: {input_attention.shape}")
                    
                    if isinstance(input_attention, torch.Tensor) and input_attention.ndim == 4:
                        input_attention = input_attention[:, :, 0, 0]
                    elif isinstance(input_attention, torch.Tensor) and input_attention.ndim == 2:
                        # Already (B, C) format
                        pass

                    results["global_band_gate"] = input_attention.detach().mean(dim=0).cpu().numpy()
                    print(f"   Global band gate: {results['global_band_gate'].shape}")
                else:
                    print("⚠️  'input' key not found in spectral_attention_weights")
            else:
                print("⚠️  Model has no spectral_attention_weights or it's empty")
                print(f"   hasattr check (wrapper): {hasattr(model, 'spectral_attention_weights')}")
                print(f"   hasattr check (unet_model): {hasattr(unet_model, 'spectral_attention_weights')}")
                if hasattr(unet_model, 'spectral_attention_weights'):
                    print(f"   Keys: {list(unet_model.spectral_attention_weights.keys())}")

        with torch.enable_grad():
            grad_images = images.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            grad_logits = model(grad_images)

            pv_mask = (masks == self.pv_index)
            npv_mask = (masks == self.npv_index)

            pv_sensitivity = _masked_logit_band_sensitivity(grad_images, grad_logits, pv_mask, self.pv_index)
            npv_sensitivity = _masked_logit_band_sensitivity(grad_images, grad_logits, npv_mask, self.npv_index)

            if pv_sensitivity is not None:
                results["PV_band_sensitivity"] = pv_sensitivity
                print(f"   PV masked-logit sensitivity: {pv_sensitivity.shape}")
            if npv_sensitivity is not None:
                results["NPV_band_sensitivity"] = npv_sensitivity
                print(f"   NPV masked-logit sensitivity: {npv_sensitivity.shape}")
            if pv_sensitivity is not None and npv_sensitivity is not None:
                results["senescence_sensitivity"] = npv_sensitivity - pv_sensitivity
                print(
                    f"   Gradient sensitivity range: "
                    f"[{results['senescence_sensitivity'].min():.6f}, {results['senescence_sensitivity'].max():.6f}]"
                )

            model.zero_grad(set_to_none=True)

        # Traits (sensor-aware)
        traits = SenescenceTraits.compute(
            images,
            band_mapping=self.band_mapping,
            wavelengths_nm=self.wavelengths_nm,
            compute_feature_1450=True,
        )
        
        print(f"✅ Computed {len(traits)} spectral traits: {list(traits.keys())}")

        for tname, tmap in traits.items():
            # Ensure per-batch shape
            if tmap.ndim == 2:
                tmap_b = tmap.unsqueeze(0)
            else:
                tmap_b = tmap

            be_vals = []
            pv_vals = []
            npv_vals = []
            for b in range(images.shape[0]):
                be_pix = tmap_b[b][masks[b] == self.be_index]
                pv_pix = tmap_b[b][masks[b] == self.pv_index]
                npv_pix = tmap_b[b][masks[b] == self.npv_index]
                if be_pix.numel() > 0:
                    be_vals.append(be_pix.mean().item())
                if pv_pix.numel() > 0:
                    pv_vals.append(pv_pix.mean().item())
                if npv_pix.numel() > 0:
                    npv_vals.append(npv_pix.mean().item())

            if be_vals:
                results[f"{tname}_BE_mean"] = float(np.mean(be_vals))
            if pv_vals:
                results[f"{tname}_PV_mean"] = float(np.mean(pv_vals))
            if npv_vals:
                results[f"{tname}_NPV_mean"] = float(np.mean(npv_vals))

        return results

    def _recommended_group_size(self, num_bands: int) -> int:
        if num_bands > 20:
            if self.wavelengths_nm is not None:
                    return 5
            return 10
        return 1

    def _group_labels(self, band_names: Optional[List[str]], length: int, group_size: int) -> List[str]:
        labels = []
        for i in range(int(np.ceil(length / group_size))):
            start_idx = i * group_size
            end_idx = min((i + 1) * group_size, length)
            if band_names and start_idx < len(band_names):
                start_label = str(band_names[start_idx]).replace("nm", "")
                if end_idx - 1 < len(band_names):
                    end_label = str(band_names[end_idx - 1]).replace("nm", "")
                    if start_label and end_label:
                        labels.append(f"{start_label}-{end_label}")
                    elif start_label:
                        labels.append(start_label)
                    else:
                        labels.append(f"{start_idx}-{end_idx-1}")
                else:
                    labels.append(start_label if start_label else f"{start_idx}-{end_idx-1}")
            else:
                labels.append(f"{start_idx}-{end_idx-1}")
        return labels

    def _band_label(self, idx: int, band_names: Optional[List[str]]) -> str:
        if band_names and idx < len(band_names) and band_names[idx]:
            return str(band_names[idx])
        return f"band_{idx}"

    def _wavelength_axis(self, num_bands: int) -> Optional[np.ndarray]:
        if self.wavelengths_nm is None:
            return None
        wls = _to_numpy_1d(self.wavelengths_nm)
        if wls.size == 0:
            return None
        if wls.shape[0] == num_bands:
            return wls
        return np.linspace(float(np.min(wls)), float(np.max(wls)), num_bands, dtype=np.float32)

    def _wavelength_label(self, idx: int, band_names: Optional[List[str]], wavelengths_nm: Optional[np.ndarray]) -> str:
        if wavelengths_nm is not None and idx < len(wavelengths_nm):
            return f"{int(round(float(wavelengths_nm[idx])))}nm"
        return self._band_label(idx, band_names)

    def _detail_tick_positions(self, num_bands: int) -> List[int]:
        if num_bands > 40:
            tick_step = max(1, num_bands // 20)
            tick_positions = list(range(0, num_bands, tick_step))
            if tick_positions[-1] != num_bands - 1:
                tick_positions.append(num_bands - 1)
            return tick_positions
        return list(range(num_bands))

    def save_band_importance_csvs(
        self,
        results: Dict[str, Union[np.ndarray, float]],
        band_names: Optional[List[str]],
        save_dir: str,
    ) -> None:
        has_global_gate = "global_band_gate" in results
        has_class_sensitivity = "PV_band_sensitivity" in results and "NPV_band_sensitivity" in results
        if not has_global_gate and not has_class_sensitivity:
            return

        os.makedirs(save_dir, exist_ok=True)
        if has_class_sensitivity:
            pv_att = np.asarray(results["PV_band_sensitivity"])
            npv_att = np.asarray(results["NPV_band_sensitivity"])
            num_bands = len(pv_att)
        else:
            pv_att = None
            npv_att = None
            num_bands = len(np.asarray(results["global_band_gate"]))
        group_size = self._recommended_group_size(num_bands)
        wavelengths_nm = self._wavelength_axis(num_bands)

        if has_class_sensitivity and pv_att is not None and npv_att is not None:
            per_band_path = os.path.join(save_dir, "senescence_band_importance_per_band.csv")
            with open(per_band_path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "band_index",
                    "wavelength_nm",
                    "band_label",
                    "pv_masked_logit_sensitivity",
                    "npv_masked_logit_sensitivity",
                    "npv_minus_pv_sensitivity",
                ])
                for idx in range(num_bands):
                    writer.writerow([
                        idx,
                        float(wavelengths_nm[idx]) if wavelengths_nm is not None else None,
                        self._band_label(idx, band_names),
                        float(pv_att[idx]),
                        float(npv_att[idx]),
                        float(npv_att[idx] - pv_att[idx]),
                    ])
            print(f"💾 Per-band class-sensitivity CSV saved to {per_band_path}")

            grouped_class_path = os.path.join(save_dir, "senescence_band_importance_grouped_class_conditioned.csv")
            grouped_labels = self._group_labels(band_names, num_bands, group_size)
            with open(grouped_class_path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "group_index",
                    "group_label",
                    "start_band",
                    "end_band",
                    "pv_masked_logit_sensitivity_mean",
                    "npv_masked_logit_sensitivity_mean",
                    "npv_minus_pv_sensitivity_mean",
                ])
                for group_idx, label in enumerate(grouped_labels):
                    start_idx = group_idx * group_size
                    end_idx = min((group_idx + 1) * group_size, num_bands)
                    writer.writerow([
                        group_idx,
                        label,
                        start_idx,
                        end_idx - 1,
                        float(np.mean(pv_att[start_idx:end_idx])),
                        float(np.mean(npv_att[start_idx:end_idx])),
                        float(np.mean(npv_att[start_idx:end_idx] - pv_att[start_idx:end_idx])),
                    ])
            print(f"💾 Grouped class-sensitivity CSV saved to {grouped_class_path}")

        if has_global_gate:
            gate = np.asarray(results["global_band_gate"])
            grouped_path = os.path.join(save_dir, "senescence_band_importance_grouped.csv")
            grouped_labels = self._group_labels(band_names, num_bands, group_size)
            with open(grouped_path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["group_index", "group_label", "start_band", "end_band", "global_gate_mean"])
                for group_idx, label in enumerate(grouped_labels):
                    start_idx = group_idx * group_size
                    end_idx = min((group_idx + 1) * group_size, num_bands)
                    writer.writerow([
                        group_idx,
                        label,
                        start_idx,
                        end_idx - 1,
                        float(np.mean(gate[start_idx:end_idx])),
                    ])
            print(f"💾 Grouped global-gate CSV saved to {grouped_path}")

    def save_sensitivity_csvs(
        self,
        results: Dict[str, Union[np.ndarray, float]],
        band_names: Optional[List[str]],
        save_dir: str,
    ) -> None:
        if "senescence_sensitivity" not in results:
            return

        os.makedirs(save_dir, exist_ok=True)
        sens = np.asarray(results["senescence_sensitivity"])
        num_bands = len(sens)
        group_size = self._recommended_group_size(num_bands)
        wavelengths_nm = self._wavelength_axis(num_bands)

        per_band_path = os.path.join(save_dir, "senescence_sensitivity_per_band.csv")
        with open(per_band_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["band_index", "wavelength_nm", "band_label", "sensitivity", "favors"])
            for idx in range(num_bands):
                value = float(sens[idx])
                writer.writerow([
                    idx,
                    float(wavelengths_nm[idx]) if wavelengths_nm is not None else None,
                    self._band_label(idx, band_names),
                    value,
                    "NPV" if value > 0 else "PV",
                ])
        print(f"💾 Per-band sensitivity CSV saved to {per_band_path}")

        grouped_path = os.path.join(save_dir, "senescence_sensitivity_grouped.csv")
        grouped_labels = self._group_labels(band_names, num_bands, group_size)
        with open(grouped_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["group_index", "group_label", "start_band", "end_band", "sensitivity_mean", "favors"])
            for group_idx, label in enumerate(grouped_labels):
                start_idx = group_idx * group_size
                end_idx = min((group_idx + 1) * group_size, num_bands)
                value = float(np.mean(sens[start_idx:end_idx]))
                writer.writerow([
                    group_idx,
                    label,
                    start_idx,
                    end_idx - 1,
                    value,
                    "NPV" if value > 0 else "PV",
                ])
        print(f"💾 Grouped sensitivity CSV saved to {grouped_path}")

    def plot_spectral_band_importance_detail(
        self,
        results: Dict[str, Union[np.ndarray, float]],
        band_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ):
        """Plot full-resolution per-band PV vs NPV masked-logit sensitivity."""
        if "PV_band_sensitivity" not in results or "NPV_band_sensitivity" not in results:
            return

        pv_att = np.asarray(results["PV_band_sensitivity"])
        npv_att = np.asarray(results["NPV_band_sensitivity"])
        num_bands = len(pv_att)
        x = np.arange(num_bands)
        width = 0.42
        wavelengths_nm = self._wavelength_axis(num_bands)

        fig, ax = plt.subplots(figsize=(20, 6.5))
        ax.bar(x - width / 2, pv_att, width, label="PV", color="green", alpha=0.75)
        ax.bar(x + width / 2, npv_att, width, label="NPV", color="brown", alpha=0.75)

        tick_positions = self._detail_tick_positions(num_bands)
        tick_labels = [self._wavelength_label(i, band_names, wavelengths_nm) for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)

        ax.set_title("Class-Conditioned Spectral Sensitivity Per Band: PV vs NPV", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Wavelength (nm)", fontsize=12)
        ax.set_ylabel("Masked-Logit Sensitivity", fontsize=12)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"📊 Detailed band-importance plot saved to {save_path}")
        plt.show()

    def plot_senescence_analysis(
        self,
        results: Dict[str, Union[np.ndarray, float]],
        band_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ):
        """
        Plot:
          1) global spectral adapter gate (if present) - grouped for hyperspectral
          2) grouped class-conditioned PV vs NPV sensitivities (if present)
          3) class-conditioned senescence sensitivity difference (if present) - grouped for hyperspectral
          4) PV vs NPV trait means for a core subset
          5) BE vs NPV trait means for a core subset
        """
        fig = plt.figure(figsize=(20, 24.5))
        gs = fig.add_gridspec(6, 2, hspace=1.15, wspace=0.3, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.8])

        if "global_band_gate" in results:
            num_bands = len(results["global_band_gate"])
        elif "PV_band_sensitivity" in results:
            num_bands = len(results["PV_band_sensitivity"])
        elif "senescence_sensitivity" in results:
            num_bands = len(results["senescence_sensitivity"])
        else:
            num_bands = 0
        group_size = self._recommended_group_size(num_bands)

        if "global_band_gate" in results:
            ax1 = fig.add_subplot(gs[0, :])
            gate = np.asarray(results["global_band_gate"])
            if group_size > 1:
                n_groups = int(np.ceil(len(gate) / group_size))
                gate_grouped = np.zeros(n_groups)
                group_labels = self._group_labels(band_names, len(gate), group_size)
                for i in range(n_groups):
                    start_idx = i * group_size
                    end_idx = min((i + 1) * group_size, len(gate))
                    gate_grouped[i] = np.mean(gate[start_idx:end_idx])
                x = np.arange(len(gate_grouped))
                ax1.bar(x, gate_grouped, width=0.7, label="Global gate", color="steelblue", alpha=0.8)
                ax1.set_xticks(x)
                ax1.set_xticklabels(group_labels, rotation=45, ha="right", fontsize=9)
                ax1.set_title(f"Global Spectral Gate (adapter SE weights, grouped by {group_size} bands)", fontsize=14, fontweight="bold", pad=10)
            else:
                x = np.arange(len(gate))
                ax1.bar(x, gate, width=0.7, label="Global gate", color="steelblue", alpha=0.8)
                ax1.set_xticks(x)
                ax1.set_xticklabels([self._band_label(i, band_names) for i in x], rotation=45, ha="right")
                ax1.set_title("Global Spectral Gate (adapter SE weights)", fontsize=14, fontweight="bold", pad=10)
            ax1.set_xlabel("")
            ax1.set_ylabel("Gate Weight", fontsize=12)
            ax1.legend()
            ax1.grid(axis="y", alpha=0.3)

        if "PV_band_sensitivity" in results and "NPV_band_sensitivity" in results:
            ax2 = fig.add_subplot(gs[1, :])
            pv_sens = np.asarray(results["PV_band_sensitivity"])
            npv_sens = np.asarray(results["NPV_band_sensitivity"])
            if group_size > 1:
                n_groups = int(np.ceil(len(pv_sens) / group_size))
                pv_grouped = np.zeros(n_groups)
                npv_grouped = np.zeros(n_groups)
                group_labels = self._group_labels(band_names, len(pv_sens), group_size)
                for i in range(n_groups):
                    start_idx = i * group_size
                    end_idx = min((i + 1) * group_size, len(pv_sens))
                    pv_grouped[i] = np.mean(pv_sens[start_idx:end_idx])
                    npv_grouped[i] = np.mean(npv_sens[start_idx:end_idx])
                x = np.arange(len(pv_grouped))
                width = 0.35
                ax2.bar(x - width / 2, pv_grouped, width, label="PV", color="green", alpha=0.75)
                ax2.bar(x + width / 2, npv_grouped, width, label="NPV", color="brown", alpha=0.75)
                ax2.set_xticks(x)
                ax2.set_xticklabels(group_labels, rotation=45, ha="right", fontsize=9)
                ax2.set_title(f"Class-Conditioned PV vs NPV Spectral Sensitivity (grouped by {group_size} bands)", fontsize=14, fontweight="bold", pad=10)
            else:
                x = np.arange(len(pv_sens))
                width = 0.35
                ax2.bar(x - width / 2, pv_sens, width, label="PV", color="green", alpha=0.75)
                ax2.bar(x + width / 2, npv_sens, width, label="NPV", color="brown", alpha=0.75)
                ax2.set_xticks(x)
                ax2.set_xticklabels([self._band_label(i, band_names) for i in x], rotation=45, ha="right")
                ax2.set_title("Class-Conditioned PV vs NPV Spectral Sensitivity", fontsize=14, fontweight="bold", pad=10)
            ax2.axhline(y=0, color="black", linestyle="--", linewidth=1)
            ax2.set_xlabel("")
            ax2.set_ylabel("Masked-Logit Sensitivity", fontsize=12)
            ax2.legend()
            ax2.grid(axis="y", alpha=0.3)

        if "senescence_sensitivity" in results:
            ax3 = fig.add_subplot(gs[2, :])
            sens = np.asarray(results["senescence_sensitivity"])
            if group_size > 1:
                n_groups = int(np.ceil(len(sens) / group_size))
                sens_grouped = np.zeros(n_groups)
                group_labels = self._group_labels(band_names, len(sens), group_size)
                for i in range(n_groups):
                    start_idx = i * group_size
                    end_idx = min((i + 1) * group_size, len(sens))
                    sens_grouped[i] = np.mean(sens[start_idx:end_idx])
                colors = ["green" if v < 0 else "brown" for v in sens_grouped]
                ax3.bar(range(len(sens_grouped)), sens_grouped, color=colors, alpha=0.7)
                ax3.set_xticks(range(len(sens_grouped)))
                ax3.set_xticklabels(group_labels, rotation=45, ha="right", fontsize=9)
                ax3.set_title(f"Senescence-sensitive bands from masked-logit gradients (positive → favors NPV) (grouped by {group_size} bands)", fontsize=14, fontweight="bold", pad=10)
                _vals = sens_grouped
            else:
                colors = ["green" if v < 0 else "brown" for v in sens]
                ax3.bar(range(len(sens)), sens, color=colors, alpha=0.7)
                ax3.set_xticks(range(len(sens)))
                ax3.set_xticklabels([self._band_label(i, band_names) for i in range(len(sens))], rotation=45, ha="right")
                ax3.set_title("Senescence-sensitive bands from masked-logit gradients (positive → favors NPV)", fontsize=14, fontweight="bold", pad=10)
                _vals = sens
            ax3.axhline(y=0, color="black", linestyle="--", linewidth=1)
            max_abs = float(np.max(np.abs(_vals))) if len(_vals) else 0.0
            if max_abs > 0:
                ax3.set_ylim(-max_abs * 1.2, max_abs * 1.2)
            ax3.set_xlabel("Spectral Band / Wavelength", fontsize=12)
            ax3.set_ylabel("Sensitivity (NPV - PV)", fontsize=12)
            ax3.grid(axis="y", alpha=0.3)

        def _format_signed_value(value: float) -> str:
            abs_value = abs(value)
            if abs_value == 0:
                return "+0"
            if abs_value >= 1e4 or abs_value < 1e-2:
                return f"{value:+.2e}"
            return f"{value:+.3f}"

        def _plot_trait_pair(
            ax,
            left_label: str,
            right_label: str,
            left_color: str,
            right_color: str,
            title: str,
            *,
            normalize: bool,
        ):
            core = [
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
            ]
            used = []
            left_vals = []
            right_vals = []
            for t in core:
                lk, rk = f"{t}_{left_label}_mean", f"{t}_{right_label}_mean"
                if lk in results and rk in results:
                    used.append(t)
                    left_vals.append(results[lk])
                    right_vals.append(results[rk])
            if used:
                left_arr = np.asarray(left_vals, dtype=np.float64)
                right_arr = np.asarray(right_vals, dtype=np.float64)
                diff_arr = right_arr - left_arr

                if normalize:
                    trait_scale = np.maximum(np.maximum(np.abs(left_arr), np.abs(right_arr)), 1e-8)
                    left_plot = left_arr / trait_scale
                    right_plot = right_arr / trait_scale
                else:
                    left_plot = left_arr
                    right_plot = right_arr

                x = np.arange(len(used))
                width = 0.35
                ax.bar(x - width/2, left_plot, width, label=left_label, color=left_color, alpha=0.7)
                ax.bar(x + width/2, right_plot, width, label=right_label, color=right_color, alpha=0.7)
                ax.set_xticks(x)
                ax.set_xticklabels(used, rotation=30, ha="right")
                ax.axhline(y=0, color="black", linestyle="--", linewidth=1)
                if normalize:
                    ax.set_ylim(-1.15, 1.15)
                    ax.set_ylabel("Normalized mean", fontsize=10)
                    ax.set_title(f"{title} (normalized)", fontsize=12, fontweight="bold", pad=12)
                else:
                    max_abs = float(np.max(np.abs(np.concatenate([left_plot, right_plot])))) if len(left_plot) else 0.0
                    if max_abs > 0:
                        ax.set_ylim(-max_abs * 1.15, max_abs * 1.25)
                    ax.set_ylabel("Raw mean", fontsize=10)
                    ax.set_title(f"{title} (raw values)", fontsize=12, fontweight="bold", pad=12)
                ax.grid(axis="y", alpha=0.3)
                note = "Per-trait normalized" if normalize else "Mixed trait scales"
                ax.text(
                    0.99,
                    0.03,
                    f"{note}\nSigned labels show {right_label} - {left_label}",
                    transform=ax.transAxes,
                    fontsize=8,
                    va="bottom",
                    ha="right",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.65, edgecolor="none"),
                )
                ax.text(
                    0.38,
                    -0.43,
                    left_label,
                    transform=ax.transAxes,
                    fontsize=8,
                    fontweight="bold",
                    color=left_color,
                    ha="center",
                    va="top",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
                    clip_on=False,
                )
                ax.text(
                    0.62,
                    -0.43,
                    right_label,
                    transform=ax.transAxes,
                    fontsize=8,
                    fontweight="bold",
                    color=right_color,
                    ha="center",
                    va="top",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
                    clip_on=False,
                )

                y_min, y_max = ax.get_ylim()
                label_y = y_max - 0.06 * (y_max - y_min)
                for idx, diff_val in enumerate(diff_arr):
                    ax.text(
                        x[idx],
                        label_y,
                        _format_signed_value(float(diff_val)),
                        ha="center",
                        va="top",
                        rotation=90,
                        fontsize=7,
                        color="black",
                    )
            else:
                ax.text(0.5, 0.5, f"No {left_label} vs {right_label} trait data available", ha='center', va='center', fontsize=12)
                ax.axis('off')

        ax4 = fig.add_subplot(gs[3, 0])
        _plot_trait_pair(ax4, "PV", "NPV", "green", "brown", "Trait means: PV vs NPV", normalize=True)

        ax5 = fig.add_subplot(gs[3, 1])
        _plot_trait_pair(ax5, "BE", "NPV", "tan", "brown", "Trait means: BE vs NPV", normalize=True)

        ax6 = fig.add_subplot(gs[4, 0])
        _plot_trait_pair(ax6, "PV", "NPV", "green", "brown", "Trait means: PV vs NPV", normalize=False)

        ax7 = fig.add_subplot(gs[4, 1])
        _plot_trait_pair(ax7, "BE", "NPV", "tan", "brown", "Trait means: BE vs NPV", normalize=False)

        ax8 = fig.add_subplot(gs[5, :])
        ax8.axis("off")
        band_info = f"\nTotal bands: {num_bands}"
        if group_size > 1:
            band_info += f"\nGrouped by: {group_size} bands/group"
        interpretation = (
            "PV↔NPV separation cues\n"
            f"{band_info}\n\n"
            "Top panel = global adapter gate (class-agnostic)\n"
            "Second panel = grouped PV vs NPV masked-logit sensitivities\n"
            "Third panel = grouped NPV - PV sensitivity difference\n"
            "Fourth row = normalized trait panels for mixed-scale comparison\n"
            "Fifth row = raw trait panels for absolute magnitudes\n"
            "Trait labels = signed difference (right class minus left class)\n\n"
            "FX10 (VIS–NIR):\n"
            " • NDRE / PSRI → chlorophyll decline\n"
            " • PWI(900/970) → early water stress\n\n"
            "BE↔NPV diagnostic:\n"
            " • NDVI / NDRE gap → vegetation vs residue separation\n"
            " • PSRI / moisture cues → senescent residue vs exposed soil\n\n"
            "FX17 (NIR–SWIR):\n"
            " • NDWI(860,1240), MSI(1600/817) → moisture loss\n"
            " • f1450 depth / area / ANMB1450 → 1450 nm water absorption\n\n"
            f"Transition fraction (ambiguous PV↔NPV): {results.get('transition_fraction','n/a'):.4f}\n"
        )
        ax8.text(
            0.02,
            0.92,
            interpretation,
            fontsize=10,
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
            verticalalignment="top",
        )

        plt.suptitle("Senescence Analysis: Spectral Signatures", fontsize=16, fontweight="bold", y=0.985)
        if save_path:
            plt.tight_layout(rect=[0, 0, 1, 0.965], h_pad=2.8)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"📊 Senescence analysis plot saved to {save_path}")
        plt.show()

    def plot_senescence_sensitivity_detail(
        self,
        results: Dict[str, Union[np.ndarray, float]],
        band_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ):
        """Plot full-resolution class-conditioned sensitivity (NPV - PV) as a separate figure."""
        if "senescence_sensitivity" not in results:
            return

        sens = np.asarray(results["senescence_sensitivity"])
        num_bands = len(sens)
        x = np.arange(num_bands)
        colors = ["green" if v < 0 else "brown" for v in sens]
        wavelengths_nm = self._wavelength_axis(num_bands)

        fig, ax = plt.subplots(figsize=(20, 6.5))
        ax.bar(x, sens, color=colors, alpha=0.75, width=0.9)
        ax.axhline(y=0, color="black", linestyle="--", linewidth=1)

        tick_positions = self._detail_tick_positions(num_bands)
        tick_labels = [self._wavelength_label(i, band_names, wavelengths_nm) for i in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)

        max_abs = float(np.max(np.abs(sens))) if len(sens) else 0.0
        if max_abs > 0:
            ax.set_ylim(-max_abs * 1.15, max_abs * 1.15)

        ax.set_title("Class-Conditioned Senescence Sensitivity Per Band (positive → favors NPV)", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Wavelength (nm)", fontsize=12)
        ax.set_ylabel("Masked-Logit Sensitivity (NPV - PV)", fontsize=12)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"📊 Detailed sensitivity plot saved to {save_path}")
        plt.show()


def create_senescence_aware_loss(alpha_pv_npv: float = 2.0):
    """
    Create a loss function that emphasizes PV↔NPV discrimination.
    """
    class SenescenceAwareLoss(nn.Module):
        def __init__(self, base_criterion, alpha=alpha_pv_npv):
            super().__init__()
            self.base_criterion = base_criterion
            self.alpha = alpha

        def forward(self, outputs, targets):
            base_loss = self.base_criterion(outputs, targets)

            preds = torch.argmax(outputs, dim=1)
            pv_as_npv = (targets == 2) & (preds == 1)
            npv_as_pv = (targets == 1) & (preds == 2)
            confusion_penalty = (pv_as_npv.float() + npv_as_pv.float()).mean()

            return base_loss + self.alpha * confusion_penalty

    return SenescenceAwareLoss


if __name__ == "__main__":
    print("Senescence Detection and Analysis Utilities (sensor-aware)")
    print("• 10-band mode: provide band_mapping")
    print("• Hyperspectral mode: provide wavelengths_nm (FX10/FX17/combined)")
