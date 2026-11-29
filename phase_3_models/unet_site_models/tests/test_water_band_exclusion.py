#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the water-absorption band-exclusion ablation.

Covers:
- ENVI wavelength parsing with unit conversion to nanometres
- exclusion-index computation for the combined FX10+FX17 296-band layout
- preservation of band order (no interpolation/resampling)
- QA checks (duplicates, ordering, interpolated/bad band flags)
- metadata persistence (JSON + NPZ)
- loader integration: reduced channel count with unchanged spatial
  dimensions, so ground-truth labels remain spatially aligned

Run with the project environment, from phase_3_models/unet_site_models:
    python -m pytest tests/test_water_band_exclusion.py -v
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from wavelength_band_selection import (  # noqa: E402
    DEFAULT_WATER_BAND_RANGE_NM,
    compute_water_band_exclusion,
    detect_sensor_segments,
    find_envi_header,
    read_wavelengths_nm,
    run_spectral_qa_checks,
    save_band_selection_metadata,
    verify_fx10_fx17_layout,
)


# ---------------------------------------------------------------------------
# Synthetic FX10+FX17 wavelength grid matching the documented layout:
# FX10: 206 bands, 421.345–978.565 nm; FX17: 90 bands, 978.850–1604.130 nm.
# ---------------------------------------------------------------------------

def synthetic_fx10_fx17_wavelengths():
    fx10 = np.linspace(421.345, 978.565, 206)
    fx17 = np.linspace(978.850, 1604.130, 90)
    return np.concatenate([fx10, fx17])


def write_envi_pair(tmp_path, wavelengths_nm, units="Nanometers", scale=1.0,
                    band_names=None, bbl=None, data=None, height=8, width=8):
    """Write a minimal BSQ ENVI data/header pair readable by rasterio."""
    n_bands = len(wavelengths_nm)
    if data is None:
        rng = np.random.default_rng(0)
        data = rng.integers(0, 10000, size=(n_bands, height, width)).astype(np.int16)
    data_path = tmp_path / "tiles_hyperspectral_1.dat"
    data.tofile(data_path)

    wl_values = ", ".join(f"{w * scale:.6f}" for w in wavelengths_nm)
    lines = [
        "ENVI",
        "samples = %d" % width,
        "lines = %d" % height,
        "bands = %d" % n_bands,
        "header offset = 0",
        "file type = ENVI Standard",
        "data type = 2",
        "interleave = bsq",
        "byte order = 0",
        f"wavelength units = {units}",
        "wavelength = { " + wl_values + " }",
    ]
    if band_names is not None:
        lines.append("band names = { " + ", ".join(band_names) + " }")
    if bbl is not None:
        lines.append("bbl = { " + ", ".join(str(int(v)) for v in bbl) + " }")
    hdr_path = tmp_path / "tiles_hyperspectral_1.hdr"
    hdr_path.write_text("\n".join(lines) + "\n")
    return data_path, hdr_path, data


# ---------------------------------------------------------------------------
# Wavelength parsing and unit conversion
# ---------------------------------------------------------------------------

class TestHeaderParsing:
    def test_reads_nanometre_wavelengths(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        _, hdr_path, _ = write_envi_pair(tmp_path, wl)
        parsed, info = read_wavelengths_nm(hdr_path)
        assert parsed.shape == (296,)
        np.testing.assert_allclose(parsed, wl, atol=1e-4)
        assert info["converted_from"] is None

    def test_converts_micrometres_to_nanometres(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        _, hdr_path, _ = write_envi_pair(tmp_path, wl, units="Micrometers", scale=1e-3)
        parsed, info = read_wavelengths_nm(hdr_path)
        np.testing.assert_allclose(parsed, wl, atol=1e-3)
        assert "micrometres" in info["converted_from"]

    def test_infers_micrometres_from_magnitude(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        _, hdr_path, _ = write_envi_pair(tmp_path, wl, units="Unknown", scale=1e-3)
        parsed, info = read_wavelengths_nm(hdr_path)
        np.testing.assert_allclose(parsed, wl, atol=1e-3)
        assert info["converted_from"] is not None

    def test_finds_header_from_folder(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        write_envi_pair(tmp_path, wl)
        hdr = find_envi_header(tmp_path)
        assert hdr.suffix == ".hdr"


# ---------------------------------------------------------------------------
# Exclusion-index computation
# ---------------------------------------------------------------------------

class TestWaterBandExclusion:
    def test_excluded_bands_fall_inside_interval(self):
        wl = synthetic_fx10_fx17_wavelengths()
        result = compute_water_band_exclusion(wl, DEFAULT_WATER_BAND_RANGE_NM)
        lo, hi = DEFAULT_WATER_BAND_RANGE_NM
        excluded_wl = np.asarray(result["excluded_wavelengths_nm"])
        assert excluded_wl.size > 0
        assert np.all((excluded_wl >= lo) & (excluded_wl <= hi))
        retained_wl = np.asarray(result["retained_wavelengths_nm"])
        assert not np.any((retained_wl >= lo) & (retained_wl <= hi))

    def test_counts_are_consistent(self):
        wl = synthetic_fx10_fx17_wavelengths()
        result = compute_water_band_exclusion(wl)
        assert result["num_bands_total"] == 296
        assert (result["num_bands_retained"] + result["num_bands_excluded"]) == 296
        assert len(result["retained_indices"]) == result["num_bands_retained"]
        assert sum(result["keep_mask"]) == result["num_bands_retained"]

    def test_excluded_indices_are_fx17_only_and_contiguous(self):
        # For this layout, 1320.9–1419.62 nm lies entirely within FX17.
        wl = synthetic_fx10_fx17_wavelengths()
        result = compute_water_band_exclusion(wl)
        excluded = result["excluded_indices_0based"]
        assert all(idx >= 206 for idx in excluded)
        assert excluded == list(range(excluded[0], excluded[-1] + 1))
        one_based = result["excluded_indices_1based"]
        assert one_based == [i + 1 for i in excluded]

    def test_retained_order_preserved_without_resampling(self):
        wl = synthetic_fx10_fx17_wavelengths()
        result = compute_water_band_exclusion(wl)
        retained_wl = np.asarray(result["retained_wavelengths_nm"])
        # Strictly increasing and every retained wavelength is an original one
        assert np.all(np.diff(retained_wl) > 0)
        assert set(np.round(retained_wl, 6)).issubset(set(np.round(wl, 6)))

    def test_empty_exclusion_outside_sensor_range(self):
        wl = synthetic_fx10_fx17_wavelengths()
        result = compute_water_band_exclusion(wl, (2000.0, 2100.0))
        assert result["num_bands_excluded"] == 0
        assert result["num_bands_retained"] == 296

    def test_invalid_range_raises(self):
        wl = synthetic_fx10_fx17_wavelengths()
        with pytest.raises(ValueError):
            compute_water_band_exclusion(wl, (1500.0, 1400.0))


# ---------------------------------------------------------------------------
# QA checks and layout verification
# ---------------------------------------------------------------------------

class TestQaChecks:
    def test_clean_metadata_has_no_warnings(self):
        wl = synthetic_fx10_fx17_wavelengths()
        qa = run_spectral_qa_checks(wl)
        assert qa["duplicated_wavelength_indices"] == []
        assert qa["non_monotonic_indices"] == []
        assert qa["warnings"] == []

    def test_detects_duplicates_and_bad_ordering(self):
        wl = synthetic_fx10_fx17_wavelengths().copy()
        wl[10] = wl[11]
        wl[50], wl[51] = wl[51], wl[50]
        qa = run_spectral_qa_checks(wl)
        assert 10 in qa["duplicated_wavelength_indices"]
        assert qa["non_monotonic_indices"]
        assert qa["warnings"]

    def test_flags_interpolated_and_bbl_bad_bands(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        band_names = [f"Band {i + 1}" for i in range(296)]
        band_names[250] = "Interpolated Band 251"
        bbl = [1] * 296
        bbl[3] = 0
        _, hdr_path, _ = write_envi_pair(tmp_path, wl, band_names=band_names, bbl=bbl)
        parsed, info = read_wavelengths_nm(hdr_path)
        qa = run_spectral_qa_checks(parsed, band_names=info["band_names"],
                                    bbl_good=info["bbl_good"])
        assert qa["interpolated_band_indices"] == [250]
        assert qa["bbl_bad_band_indices"] == [3]

    def test_verify_fx10_fx17_layout(self):
        wl = synthetic_fx10_fx17_wavelengths()
        ok, messages = verify_fx10_fx17_layout(wl)
        assert ok, messages
        ok_bad, _ = verify_fx10_fx17_layout(wl[:-1])
        assert not ok_bad

    def test_detect_sensor_segments(self):
        wl = synthetic_fx10_fx17_wavelengths()
        segments = detect_sensor_segments(wl)
        assert len(segments) == 2
        assert segments[0]["num_bands"] == 206
        assert segments[1]["num_bands"] == 90


# ---------------------------------------------------------------------------
# Metadata persistence
# ---------------------------------------------------------------------------

class TestMetadataPersistence:
    def test_saves_json_and_npz(self, tmp_path):
        wl = synthetic_fx10_fx17_wavelengths()
        exclusion = compute_water_band_exclusion(wl)
        json_path = save_band_selection_metadata(tmp_path / "ckpt", exclusion, wl)
        assert os.path.exists(json_path)
        with open(json_path) as f:
            payload = json.load(f)
        assert payload["num_bands_total"] == 296
        assert payload["excluded_indices_0based"] == exclusion["excluded_indices_0based"]
        npz = np.load(str(tmp_path / "ckpt" / "water_band_exclusion.npz"))
        assert npz["keep_mask"].sum() == exclusion["num_bands_retained"]
        np.testing.assert_allclose(
            npz["retained_wavelengths_nm"], exclusion["retained_wavelengths_nm"]
        )


# ---------------------------------------------------------------------------
# Loader integration: reduced channels, aligned labels
# ---------------------------------------------------------------------------

class TestLoaderIntegration:
    @pytest.fixture()
    def envi_tile(self, tmp_path, monkeypatch):
        # Disable patch crop/pad and reflectance autoscaling for exactness
        monkeypatch.setenv("PATCH_SIZE", "0")
        monkeypatch.setenv("AUTO_SCALE_FLOAT_REFLECTANCE", "0")
        monkeypatch.delenv("BAND_PERMUTATION_MODE", raising=False)
        wl = synthetic_fx10_fx17_wavelengths()
        data_path, hdr_path, data = write_envi_pair(tmp_path, wl, height=8, width=8)
        return wl, data_path, data

    def test_reduced_input_has_correct_channels_and_alignment(self, envi_tile):
        from dataset.image_preprocessing import load_raw_multispectral_image

        wl, data_path, data = envi_tile
        exclusion = compute_water_band_exclusion(wl)
        retained = exclusion["retained_indices"]

        image, profile = load_raw_multispectral_image(
            str(data_path), selected_band_indices=retained, patch_size_override=None
        )
        # Correct channel count, unchanged spatial dimensions
        assert image.shape == (exclusion["num_bands_retained"], 8, 8)
        # Pixel locations unchanged: retained bands match the original stack
        np.testing.assert_array_equal(image, data[retained])
        # A label grid defined on (H, W) therefore remains aligned
        mask = np.arange(64).reshape(8, 8)
        assert mask.shape == image.shape[1:]

    def test_full_input_unchanged_when_exclusion_disabled(self, envi_tile):
        from dataset.image_preprocessing import load_raw_multispectral_image

        wl, data_path, data = envi_tile
        image, _ = load_raw_multispectral_image(
            str(data_path), selected_band_indices=None, patch_size_override=None
        )
        assert image.shape == (296, 8, 8)
        np.testing.assert_array_equal(image, data)

    def test_no_interpolation_of_missing_bands(self, envi_tile):
        """Excluded wavelengths must be absent, not reconstructed."""
        from dataset.image_preprocessing import load_raw_multispectral_image

        wl, data_path, data = envi_tile
        exclusion = compute_water_band_exclusion(wl)
        image, _ = load_raw_multispectral_image(
            str(data_path),
            selected_band_indices=exclusion["retained_indices"],
            patch_size_override=None,
        )
        excluded = exclusion["excluded_indices_0based"]
        assert image.shape[0] == 296 - len(excluded)
        # The channel that replaces the first excluded position must be the
        # next retained source band, not an interpolated value.
        first_excluded = excluded[0]
        np.testing.assert_array_equal(
            image[first_excluded], data[excluded[-1] + 1]
        )
