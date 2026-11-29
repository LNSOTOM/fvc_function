#!/usr/bin/env python3

import glob
import math
import os
import sys
from dataclasses import dataclass

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(ROOT_DIR, "analyse_perclass_exports")
OUTPUT_BASE = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/outputs_ecosystems/medium"

UNET_ROOT = os.path.join(ROOT_DIR, "..", "phase_3_models", "unet_site_models")
if UNET_ROOT not in sys.path:
    sys.path.insert(0, UNET_ROOT)

FX10_FX17_METRIC_RANKING = os.path.join(EXPORT_DIR, "fx10_fx17_extensions_only_ranking.csv")
FX10_FX17_MODEL_RANKING = os.path.join(EXPORT_DIR, "fx10_fx17_extensions_only_model_driven_senescence_ranking.csv")

RECURRENT_WAVELENGTHS_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_recurring_wavelengths.csv")
CANDIDATE_INDICES_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_candidate_indices.csv")
MICA_APPROX_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_to_mica_compact_indices.csv")
DIRECT_SCORING_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_candidate_direct_scores.csv")
DIRECT_SCORING_SUMMARY_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_candidate_direct_scores_summary.csv")
DIRECT_SCORING_HEATMAP_OUT = os.path.join(EXPORT_DIR, "fx10_fx17_candidate_heatmap.png")

MICA_BANDS_NM = [444, 475, 531, 560, 650, 668, 705, 717, 740, 842]
FX10_FX17_RANGE_NM = (397.765, 1719.595)

FX10_FX17_NATIVE_IMAGE_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_152/hyspec/FX10_FX17_subset_envi_152_clean"
FX10_FX17_NATIVE_MASK_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_152/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx10_fx17_from_5cm_clean"
FX10_FX17_S224_IMAGE_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_224_crop304/hyspec/FX10_FX17_subset_envi_224_crop304_clean"
FX10_FX17_S224_MASK_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_224_crop304/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx10_fx17_from_5cm_clean"
FX10_FX17_S304_IMAGE_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/hyspec/FX10_FX17_subset_envi_304px_clean"
FX10_FX17_S304_MASK_DIR = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx10_fx17_from_5cm_clean_304px"

CLASS_NAMES = {0: "BE", 1: "NPV", 2: "PV"}


@dataclass(frozen=True)
class CandidateBand:
    wavelength_nm: int
    score: float


@dataclass(frozen=True)
class RunningStats:
    count: int = 0
    sum: float = 0.0
    sumsq: float = 0.0


def _update_running_stats(current: RunningStats, values: np.ndarray) -> RunningStats:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return current

    return RunningStats(
        count=current.count + int(finite.size),
        sum=current.sum + float(finite.sum()),
        sumsq=current.sumsq + float(np.square(finite, dtype=np.float64).sum()),
    )


def _stats_mean_std(current: RunningStats) -> tuple[float, float]:
    if current.count == 0:
        return float("nan"), float("nan")
    mean = current.sum / current.count
    if current.count <= 1:
        return mean, 0.0
    variance = max((current.sumsq / current.count) - mean * mean, 0.0)
    return mean, math.sqrt(variance)


def _cohens_d(stats_a: RunningStats, stats_b: RunningStats) -> float:
    mean_a, std_a = _stats_mean_std(stats_a)
    mean_b, std_b = _stats_mean_std(stats_b)
    if stats_a.count == 0 or stats_b.count == 0:
        return float("nan")
    pooled_num = max(stats_a.count - 1, 0) * (std_a ** 2) + max(stats_b.count - 1, 0) * (std_b ** 2)
    pooled_den = max(stats_a.count + stats_b.count - 2, 1)
    pooled_std = math.sqrt(max(pooled_num / pooled_den, 0.0))
    if pooled_std == 0.0:
        return 0.0
    return (mean_a - mean_b) / pooled_std


def _fisher_score(stats_by_class: dict[int, RunningStats]) -> float:
    valid = {cls: stats for cls, stats in stats_by_class.items() if stats.count > 0}
    if len(valid) < 2:
        return float("nan")

    total_count = sum(stats.count for stats in valid.values())
    overall_mean = sum(stats.sum for stats in valid.values()) / total_count
    between = 0.0
    within = 0.0
    for stats in valid.values():
        mean, std = _stats_mean_std(stats)
        between += stats.count * ((mean - overall_mean) ** 2)
        within += stats.count * (std ** 2)
    if within == 0.0:
        return 0.0
    return between / within


def normalize_series(series: pd.Series, inverse: bool = False) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().all():
        return pd.Series(0.0, index=series.index)

    minimum = numeric.min()
    maximum = numeric.max()
    if pd.isna(minimum) or pd.isna(maximum) or minimum == maximum:
        return pd.Series(0.0, index=series.index)

    scaled = (numeric - minimum) / (maximum - minimum)
    if inverse:
        scaled = 1.0 - scaled
    return scaled.fillna(0.0)


def load_top_fx10_fx17_directories(top_k: int = 6) -> list[str]:
    ordered_dirs: list[str] = []
    for ranking_path in [FX10_FX17_METRIC_RANKING, FX10_FX17_MODEL_RANKING]:
        if not os.path.exists(ranking_path):
            continue
        ranking_df = pd.read_csv(ranking_path)
        if "Directory" not in ranking_df.columns:
            continue
        for directory in ranking_df["Directory"].head(top_k).tolist():
            if directory not in ordered_dirs:
                ordered_dirs.append(directory)

    if ordered_dirs:
        return ordered_dirs

    fallback = sorted(
        os.path.basename(path)
        for path in glob.glob(os.path.join(OUTPUT_BASE, "FX10_FX17*"))
        if os.path.isdir(path)
    )
    return fallback


def aggregate_band_statistics(selected_dirs: list[str]) -> pd.DataFrame:
    records = []

    for directory in selected_dirs:
        pattern = os.path.join(OUTPUT_BASE, directory, "senescence_analysis_block_*", "senescence_band_importance_per_band.csv")
        for csv_path in sorted(glob.glob(pattern)):
            block_name = os.path.basename(os.path.dirname(csv_path))
            frame = pd.read_csv(csv_path)
            if not {"wavelength_nm", "pv_masked_logit_sensitivity", "npv_masked_logit_sensitivity"}.issubset(frame.columns):
                continue

            frame["wavelength_nm"] = pd.to_numeric(frame["wavelength_nm"], errors="coerce")
            frame["pv_masked_logit_sensitivity"] = pd.to_numeric(frame["pv_masked_logit_sensitivity"], errors="coerce")
            frame["npv_masked_logit_sensitivity"] = pd.to_numeric(frame["npv_masked_logit_sensitivity"], errors="coerce")
            frame = frame.dropna(subset=["wavelength_nm", "pv_masked_logit_sensitivity", "npv_masked_logit_sensitivity"])
            if frame.empty:
                continue

            frame["wavelength_nm"] = frame["wavelength_nm"].round().astype(int)
            frame["npv_minus_pv"] = frame["npv_masked_logit_sensitivity"] - frame["pv_masked_logit_sensitivity"]
            frame["abs_npv_minus_pv"] = frame["npv_minus_pv"].abs()

            top_count = max(8, int(math.ceil(len(frame) * 0.05)))
            frame["is_top_delta"] = False
            frame.loc[frame["abs_npv_minus_pv"].nlargest(top_count).index, "is_top_delta"] = True

            for _, row in frame.iterrows():
                records.append(
                    {
                        "Directory": directory,
                        "Block": block_name,
                        "wavelength_nm": int(row["wavelength_nm"]),
                        "pv_sensitivity": float(row["pv_masked_logit_sensitivity"]),
                        "npv_sensitivity": float(row["npv_masked_logit_sensitivity"]),
                        "npv_minus_pv": float(row["npv_minus_pv"]),
                        "abs_npv_minus_pv": float(row["abs_npv_minus_pv"]),
                        "is_top_delta": bool(row["is_top_delta"]),
                    }
                )

    if not records:
        return pd.DataFrame()

    frame = pd.DataFrame(records)
    grouped = frame.groupby("wavelength_nm").agg(
        record_count=("wavelength_nm", "size"),
        top_delta_count=("is_top_delta", "sum"),
        mean_pv_sensitivity=("pv_sensitivity", "mean"),
        mean_npv_sensitivity=("npv_sensitivity", "mean"),
        mean_npv_minus_pv=("npv_minus_pv", "mean"),
        mean_abs_npv_minus_pv=("abs_npv_minus_pv", "mean"),
    ).reset_index()

    grouped["total_response"] = grouped["mean_pv_sensitivity"] + grouped["mean_npv_sensitivity"]
    grouped["top_delta_fraction"] = grouped["top_delta_count"] / grouped["record_count"]

    grouped["Score_RecordCount"] = normalize_series(grouped["record_count"])
    grouped["Score_TopDeltaFraction"] = normalize_series(grouped["top_delta_fraction"])
    grouped["Score_MeanNPV"] = normalize_series(grouped["mean_npv_sensitivity"])
    grouped["Score_MeanPV"] = normalize_series(grouped["mean_pv_sensitivity"])
    grouped["Score_NPVminusPV"] = normalize_series(grouped["mean_npv_minus_pv"])
    grouped["Score_TotalResponse"] = normalize_series(grouped["total_response"])

    grouped["NPV_Band_Score"] = (
        0.40 * grouped["Score_NPVminusPV"]
        + 0.25 * grouped["Score_TopDeltaFraction"]
        + 0.20 * grouped["Score_RecordCount"]
        + 0.15 * grouped["Score_MeanNPV"]
    )

    grouped["PV_Proxy_Score"] = (
        0.35 * grouped["Score_MeanPV"]
        + 0.35 * normalize_series(grouped["mean_npv_minus_pv"], inverse=True)
        + 0.20 * grouped["Score_TotalResponse"]
        + 0.10 * grouped["Score_RecordCount"]
    )

    grouped = grouped.sort_values(
        by=["NPV_Band_Score", "record_count", "mean_abs_npv_minus_pv"],
        ascending=False,
    ).reset_index(drop=True)
    return grouped


def choose_cluster_representatives(
    stats_df: pd.DataFrame,
    score_column: str,
    wavelength_min: int,
    wavelength_max: int,
    cluster_gap_nm: int = 25,
    limit: int = 4,
) -> list[CandidateBand]:
    subset = stats_df[(stats_df["wavelength_nm"] >= wavelength_min) & (stats_df["wavelength_nm"] <= wavelength_max)].copy()
    if subset.empty:
        return []

    subset = subset.sort_values("wavelength_nm")
    representatives: list[CandidateBand] = []
    current_cluster = [subset.iloc[0]]

    def flush_cluster(cluster_rows):
        cluster_df = pd.DataFrame(cluster_rows)
        best = cluster_df.sort_values(score_column, ascending=False).iloc[0]
        representatives.append(CandidateBand(int(best["wavelength_nm"]), float(best[score_column])))

    for _, row in subset.iloc[1:].iterrows():
        prev_wl = float(current_cluster[-1]["wavelength_nm"])
        if float(row["wavelength_nm"]) - prev_wl > cluster_gap_nm:
            flush_cluster(current_cluster)
            current_cluster = [row]
        else:
            current_cluster.append(row)
    flush_cluster(current_cluster)

    representatives.sort(key=lambda item: item.score, reverse=True)
    return representatives[:limit]


def choose_best_band_in_window(stats_df: pd.DataFrame, score_column: str, wavelength_min: int, wavelength_max: int) -> CandidateBand | None:
    subset = stats_df[(stats_df["wavelength_nm"] >= wavelength_min) & (stats_df["wavelength_nm"] <= wavelength_max)].copy()
    if subset.empty:
        return None

    best = subset.sort_values(score_column, ascending=False).iloc[0]
    return CandidateBand(int(best["wavelength_nm"]), float(best[score_column]))


def mica_nearest(wavelength_nm: int) -> tuple[int, int]:
    best = min(MICA_BANDS_NM, key=lambda target: abs(target - wavelength_nm))
    return best, abs(best - wavelength_nm)


def mica_assignment_for_candidate(source_wavelengths: list[int]) -> tuple[list[int], list[int]]:
    assigned_bands: list[int] = []
    assignment_errors: list[int] = []

    for wavelength_nm in source_wavelengths:
        ranked_candidates = sorted(MICA_BANDS_NM, key=lambda target: (abs(target - wavelength_nm), target))
        chosen_band = ranked_candidates[0]
        if chosen_band in assigned_bands:
            for alternative in ranked_candidates[1:]:
                if alternative not in assigned_bands:
                    chosen_band = alternative
                    break
        assigned_bands.append(chosen_band)
        assignment_errors.append(abs(chosen_band - wavelength_nm))

    return assigned_bands, assignment_errors


def build_candidate_indices(stats_df: pd.DataFrame) -> pd.DataFrame:
    blue_1 = choose_best_band_in_window(stats_df, "NPV_Band_Score", 390, 430)
    blue_2 = choose_best_band_in_window(stats_df, "NPV_Band_Score", 431, 470)
    blue_3 = choose_best_band_in_window(stats_df, "NPV_Band_Score", 471, 520)
    swir_1 = choose_best_band_in_window(stats_df, "NPV_Band_Score", 1280, 1325)
    swir_2 = choose_best_band_in_window(stats_df, "NPV_Band_Score", 1380, 1415)

    red_1 = choose_best_band_in_window(stats_df, "PV_Proxy_Score", 630, 690)
    red_edge_1 = choose_best_band_in_window(stats_df, "PV_Proxy_Score", 700, 740)
    nir_1 = choose_best_band_in_window(stats_df, "PV_Proxy_Score", 820, 980)

    def score_of(wavelength_nm: int, column: str) -> float:
        row = stats_df.loc[stats_df["wavelength_nm"] == wavelength_nm, column]
        return float(row.iloc[0]) if not row.empty else 0.0

    candidates = []

    def add_candidate(name: str, family: str, formula: str, bands: list[int], note: str):
        npv_scores = [score_of(wl, "NPV_Band_Score") for wl in bands]
        pv_scores = [score_of(wl, "PV_Proxy_Score") for wl in bands]
        separation_bonus = 0.0
        if len(bands) >= 2:
            separation_bonus = min(abs(max(bands) - min(bands)) / 1000.0, 1.0)
        candidate_score = 0.50 * max(npv_scores) + 0.25 * max(pv_scores) + 0.25 * separation_bonus

        mica_bands = []
        mica_errors = []
        for wavelength_nm in bands:
            mica_band, error_nm = mica_nearest(wavelength_nm)
            mica_bands.append(mica_band)
            mica_errors.append(error_nm)

        mica_ok = all(wavelength_nm <= 900 for wavelength_nm in bands)
        candidates.append(
            {
                "candidate_name": name,
                "family": family,
                "formula": formula,
                "bands_nm": ", ".join(str(wl) for wl in bands),
                "candidate_score": candidate_score,
                "max_npv_band_score": max(npv_scores),
                "max_pv_proxy_score": max(pv_scores),
                "mean_mica_error_nm": sum(mica_errors) / len(mica_errors),
                "mica_compatible": mica_ok,
                "mica_bands_nm": ", ".join(str(wl) for wl in mica_bands),
                "notes": note,
            }
        )

    if blue_1 and blue_2 and red_edge_1:
        b1 = blue_1.wavelength_nm
        b2 = blue_2.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_ND_BLUE_RE_1",
            family="normalized_difference",
            formula=f"(R{b1} - R{re1}) / (R{b1} + R{re1})",
            bands=[b1, re1],
            note="Blue vs red-edge contrast for NPV/residue against greener vegetation.",
        )
        add_candidate(
            name="FX17_ND_BLUE_RE_2",
            family="normalized_difference",
            formula=f"(R{b2} - R{re1}) / (R{b2} + R{re1})",
            bands=[b2, re1],
            note="Alternate blue anchor with same vegetation red-edge reference.",
        )
        add_candidate(
            name="FX17_RATIO_BLUE_RE_1",
            family="ratio",
            formula=f"R{b1} / R{re1}",
            bands=[b1, re1],
            note="Simple residue-to-red-edge ratio for compact deployment tests.",
        )
        add_candidate(
            name="FX17_TRI_BLUE_BLUE_RE",
            family="three_band_normalized",
            formula=f"(((R{b1} + R{b2}) / 2) - R{re1}) / (((R{b1} + R{b2}) / 2) + R{re1})",
            bands=[b1, b2, re1],
            note="Average of two recurring blue peaks contrasted against a red-edge anchor.",
        )

    if blue_1 and nir_1:
        b1 = blue_1.wavelength_nm
        nir1 = nir_1.wavelength_nm
        add_candidate(
            name="FX17_ND_BLUE_NIR_1",
            family="normalized_difference",
            formula=f"(R{b1} - R{nir1}) / (R{b1} + R{nir1})",
            bands=[b1, nir1],
            note="Compact blue-vs-NIR separation for NPV versus photosynthetically active vegetation.",
        )
        add_candidate(
            name="FX17_RATIO_BLUE_NIR_1",
            family="ratio",
            formula=f"R{b1} / R{nir1}",
            bands=[b1, nir1],
            note="Blue-to-NIR ratio using the strongest recurring blue NPV band.",
        )

    if blue_1 and red_1 and red_edge_1:
        b1 = blue_1.wavelength_nm
        red1 = red_1.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_PSRI_STYLE_BLUE_RED_RE",
            family="three_band_ratio",
            formula=f"(R{red1} - R{b1}) / R{re1}",
            bands=[b1, red1, re1],
            note="PSRI-style proxy using discovered blue, red, and red-edge anchors.",
        )

    if blue_3 and red_edge_1:
        b3 = blue_3.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_ND_BLUEGREEN_RE_1",
            family="normalized_difference",
            formula=f"(R{b3} - R{re1}) / (R{b3} + R{re1})",
            bands=[b3, re1],
            note="Blue-green versus red-edge contrast for more stable visible-band deployment.",
        )

    if swir_1 and nir_1:
        sw1 = swir_1.wavelength_nm
        nir1 = nir_1.wavelength_nm
        add_candidate(
            name="FX17_ND_SWIR_NIR_1",
            family="normalized_difference",
            formula=f"(R{sw1} - R{nir1}) / (R{sw1} + R{nir1})",
            bands=[sw1, nir1],
            note="Dryness / residue contrast using recurring SWIR senescence signal against NIR vegetation response.",
        )
        add_candidate(
            name="FX17_RATIO_SWIR_NIR_1",
            family="ratio",
            formula=f"R{sw1} / R{nir1}",
            bands=[sw1, nir1],
            note="Moisture-sensitive SWIR-to-NIR ratio from discovered senescence bands.",
        )

    if swir_1 and red_edge_1:
        sw1 = swir_1.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_RATIO_SWIR_RE_1",
            family="ratio",
            formula=f"R{sw1} / R{re1}",
            bands=[sw1, re1],
            note="Cross-domain SWIR versus red-edge contrast for dry residue and senescence.",
        )

    if swir_1 and blue_1 and red_edge_1:
        sw1 = swir_1.wavelength_nm
        b1 = blue_1.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_TRI_BLUE_SWIR_RE",
            family="three_band_normalized",
            formula=f"(((R{b1} + R{sw1}) / 2) - R{re1}) / (((R{b1} + R{sw1}) / 2) + R{re1})",
            bands=[b1, sw1, re1],
            note="Hybrid visible-plus-SWIR senescence index for stronger NPV and drying response.",
        )

    if swir_2 and nir_1:
        sw2 = swir_2.wavelength_nm
        nir1 = nir_1.wavelength_nm
        add_candidate(
            name="FX17_ND_SWIR2_NIR_1",
            family="normalized_difference",
            formula=f"(R{sw2} - R{nir1}) / (R{sw2} + R{nir1})",
            bands=[sw2, nir1],
            note="Second SWIR absorption region against NIR for a drier-senescence variant.",
        )

    if swir_2 and red_edge_1:
        sw2 = swir_2.wavelength_nm
        re1 = red_edge_1.wavelength_nm
        add_candidate(
            name="FX17_RATIO_SWIR2_RE_1",
            family="ratio",
            formula=f"R{sw2} / R{re1}",
            bands=[sw2, re1],
            note="Second SWIR peak contrasted against red-edge for senescent residue emphasis.",
        )

    candidate_df = pd.DataFrame(candidates)
    candidate_df = candidate_df.drop_duplicates(subset=["formula"]).copy()
    candidate_df = candidate_df.sort_values(
        by=["candidate_score", "mica_compatible", "max_npv_band_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    candidate_df.insert(0, "rank", candidate_df.index + 1)
    return candidate_df.head(10)


def build_mica_approximations(candidate_df: pd.DataFrame) -> pd.DataFrame:
    if candidate_df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in candidate_df.iterrows():
        if not bool(row["mica_compatible"]):
            continue

        source_wavelengths = [int(item.strip()) for item in str(row["bands_nm"]).split(",")]
        mica_wavelengths, mica_errors = mica_assignment_for_candidate(source_wavelengths)

        mica_formula = str(row["formula"])
        for source_wavelength, mica_wavelength in zip(source_wavelengths, mica_wavelengths):
            mica_formula = mica_formula.replace(f"R{source_wavelength}", f"R{mica_wavelength}")

        rows.append(
            {
                "candidate_name": row["candidate_name"],
                "fx10_fx17_formula": row["formula"],
                "mica_formula": mica_formula,
                "fx10_fx17_bands_nm": row["bands_nm"],
                "mica_bands_nm": ", ".join(str(wl) for wl in mica_wavelengths),
                "mean_mica_error_nm": sum(mica_errors) / len(mica_errors),
                "candidate_score": row["candidate_score"],
                "approximation_note": "Visible/NIR-only reduction of the hyperspectral candidate using nearest MICA bands.",
            }
        )

    mica_df = pd.DataFrame(rows)
    if mica_df.empty:
        return mica_df

    mica_df = mica_df.sort_values(
        by=["candidate_score", "mean_mica_error_nm"],
        ascending=[False, True],
    ).reset_index(drop=True)
    mica_df.insert(0, "rank", mica_df.index + 1)
    return mica_df


def directory_to_scale_paths(directory: str) -> tuple[str, str, str]:
    if directory.endswith("_s224"):
        return "224px", FX10_FX17_S224_IMAGE_DIR, FX10_FX17_S224_MASK_DIR
    if directory.endswith("_s304"):
        return "304px", FX10_FX17_S304_IMAGE_DIR, FX10_FX17_S304_MASK_DIR
    return "native", FX10_FX17_NATIVE_IMAGE_DIR, FX10_FX17_NATIVE_MASK_DIR


def wavelength_axis_for_image(num_bands: int) -> np.ndarray:
    return np.linspace(FX10_FX17_RANGE_NM[0], FX10_FX17_RANGE_NM[1], num_bands, dtype=np.float32)


def _load_dataset_helpers():
    from dataset.calperum_dataset import _collect_image_mask_pairs  # type: ignore
    from dataset.image_preprocessing import load_raw_multispectral_image  # type: ignore
    from dataset.mask_preprocessing import prep_mask  # type: ignore

    return _collect_image_mask_pairs, load_raw_multispectral_image, prep_mask


def nearest_band_index(wavelengths_nm: np.ndarray, target_nm: int) -> int:
    return int(np.argmin(np.abs(wavelengths_nm - float(target_nm))))


def evaluate_candidate(image: np.ndarray, wavelengths_nm: np.ndarray, candidate_row: pd.Series) -> np.ndarray:
    bands = [int(item.strip()) for item in str(candidate_row["bands_nm"]).split(",")]
    idxs = [nearest_band_index(wavelengths_nm, wavelength_nm) for wavelength_nm in bands]
    selected = [image[idx].astype(np.float32, copy=False) for idx in idxs]
    family = str(candidate_row["family"])

    if family == "normalized_difference":
        numerator = selected[0] - selected[1]
        denominator = selected[0] + selected[1] + 1e-8
        return numerator / denominator

    if family == "ratio":
        return selected[0] / (selected[1] + 1e-8)

    if family == "three_band_normalized":
        avg_band = (selected[0] + selected[1]) / 2.0
        numerator = avg_band - selected[2]
        denominator = avg_band + selected[2] + 1e-8
        return numerator / denominator

    if family == "three_band_ratio":
        return (selected[1] - selected[0]) / (selected[2] + 1e-8)

    raise ValueError(f"Unsupported candidate family: {family}")


def direct_score_candidates(candidate_df: pd.DataFrame, selected_dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    collect_pairs, load_image, load_mask = _load_dataset_helpers()
    pair_cache: dict[str, list[tuple[str, str]]] = {}
    score_rows = []

    for directory in selected_dirs:
        scale_label, image_dir, mask_dir = directory_to_scale_paths(directory)
        cache_key = f"{image_dir}|{mask_dir}"
        if cache_key not in pair_cache:
            pair_cache[cache_key] = collect_pairs(image_dir, mask_dir)
        image_mask_pairs = pair_cache[cache_key]

        candidate_stats = {
            row["candidate_name"]: {0: RunningStats(), 1: RunningStats(), 2: RunningStats()}
            for _, row in candidate_df.iterrows()
        }

        for image_path, mask_path in image_mask_pairs:
            image, _ = load_image(image_path, patch_size_override=None)
            mask, _ = load_mask(mask_path, patch_size_override=None)
            if mask is None:
                continue
            if mask.ndim == 3:
                mask = mask[0]

            if mask.shape != image.shape[1:]:
                mask = cv2.resize(mask.astype(np.float32), (image.shape[2], image.shape[1]), interpolation=cv2.INTER_NEAREST)

            wavelengths_nm = wavelength_axis_for_image(image.shape[0])
            valid_mask = np.isin(mask, list(CLASS_NAMES.keys()))
            if not np.any(valid_mask):
                continue

            for _, candidate_row in candidate_df.iterrows():
                index_map = evaluate_candidate(image, wavelengths_nm, candidate_row)
                for class_id in CLASS_NAMES:
                    class_values = index_map[(mask == class_id) & valid_mask]
                    candidate_stats[candidate_row["candidate_name"]][class_id] = _update_running_stats(
                        candidate_stats[candidate_row["candidate_name"]][class_id],
                        class_values,
                    )

        for _, candidate_row in candidate_df.iterrows():
            candidate_name = candidate_row["candidate_name"]
            stats_by_class = candidate_stats[candidate_name]
            row = {
                "Directory": directory,
                "Scale": scale_label,
                "candidate_name": candidate_name,
                "formula": candidate_row["formula"],
                "family": candidate_row["family"],
            }

            for class_id, class_name in CLASS_NAMES.items():
                mean, std = _stats_mean_std(stats_by_class[class_id])
                row[f"{class_name}_count"] = stats_by_class[class_id].count
                row[f"{class_name}_mean"] = mean
                row[f"{class_name}_std"] = std

            row["NPV_minus_PV_mean"] = row["NPV_mean"] - row["PV_mean"]
            row["NPV_minus_BE_mean"] = row["NPV_mean"] - row["BE_mean"]
            row["Cohens_d_NPV_PV"] = _cohens_d(stats_by_class[1], stats_by_class[2])
            row["Cohens_d_NPV_BE"] = _cohens_d(stats_by_class[1], stats_by_class[0])
            row["Fisher_score"] = _fisher_score(stats_by_class)
            score_rows.append(row)

    direct_df = pd.DataFrame(score_rows)
    if direct_df.empty:
        return direct_df, pd.DataFrame()

    for column in ["Cohens_d_NPV_PV", "Cohens_d_NPV_BE", "Fisher_score"]:
        direct_df[f"Score_{column}"] = normalize_series(direct_df[column].abs())

    direct_df["Direct_Composite_Score"] = (
        0.45 * direct_df["Score_Cohens_d_NPV_PV"]
        + 0.35 * direct_df["Score_Cohens_d_NPV_BE"]
        + 0.20 * direct_df["Score_Fisher_score"]
    )

    summary_df = direct_df.groupby("candidate_name").agg(
        mean_direct_score=("Direct_Composite_Score", "mean"),
        mean_d_npv_pv=("Cohens_d_NPV_PV", "mean"),
        mean_d_npv_be=("Cohens_d_NPV_BE", "mean"),
        mean_fisher=("Fisher_score", "mean"),
        strongest_directory=("Directory", lambda values: values.iloc[0]),
        formula=("formula", "first"),
        family=("family", "first"),
    ).reset_index()
    summary_df = summary_df.sort_values(
        by=["mean_direct_score", "mean_d_npv_pv", "mean_d_npv_be"],
        ascending=False,
    ).reset_index(drop=True)
    summary_df.insert(0, "rank", summary_df.index + 1)

    return direct_df, summary_df


def build_candidate_heatmap(direct_df: pd.DataFrame) -> None:
    if direct_df.empty:
        return

    heatmap_df = direct_df.pivot_table(
        index="candidate_name",
        columns="Directory",
        values="Direct_Composite_Score",
        aggfunc="mean",
    )
    heatmap_df = heatmap_df.loc[heatmap_df.mean(axis=1).sort_values(ascending=False).index]

    plt.figure(figsize=(12, max(6, len(heatmap_df) * 0.55)))
    sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap="viridis", cbar_kws={"label": "Direct Composite Score"})
    plt.title("FX10_FX17 Candidate Index Separation Across Top Models")
    plt.xlabel("Model Directory")
    plt.ylabel("Candidate Index")
    plt.tight_layout()
    plt.savefig(DIRECT_SCORING_HEATMAP_OUT, dpi=250, bbox_inches="tight")
    plt.close()


def main() -> None:
    os.makedirs(EXPORT_DIR, exist_ok=True)

    selected_dirs = load_top_fx10_fx17_directories()
    if not selected_dirs:
        raise SystemExit("No FX10_FX17 directories found for index discovery.")

    stats_df = aggregate_band_statistics(selected_dirs)
    if stats_df.empty:
        raise SystemExit("No senescence CSVs found for the selected FX10_FX17 directories.")

    stats_df.to_csv(RECURRENT_WAVELENGTHS_OUT, index=False)

    candidate_df = build_candidate_indices(stats_df)
    candidate_df.to_csv(CANDIDATE_INDICES_OUT, index=False)

    direct_df, direct_summary_df = direct_score_candidates(candidate_df, selected_dirs)
    if not direct_df.empty:
        direct_df.to_csv(DIRECT_SCORING_OUT, index=False)
        direct_summary_df.to_csv(DIRECT_SCORING_SUMMARY_OUT, index=False)
        build_candidate_heatmap(direct_df)

        direct_top_names = direct_summary_df["candidate_name"].head(3).tolist()
        candidate_df["is_top_direct_scoring"] = candidate_df["candidate_name"].isin(direct_top_names)
        candidate_df.to_csv(CANDIDATE_INDICES_OUT, index=False)

    mica_df = build_mica_approximations(candidate_df)
    mica_df.to_csv(MICA_APPROX_OUT, index=False)

    print("Selected FX10_FX17 directories:")
    for directory in selected_dirs:
        print(f"  - {directory}")

    print(f"\nRecurring wavelength summary saved to: {RECURRENT_WAVELENGTHS_OUT}")
    print(f"Candidate indices saved to: {CANDIDATE_INDICES_OUT}")
    print(f"MICA-compatible approximations saved to: {MICA_APPROX_OUT}")
    if not direct_df.empty:
        print(f"Direct candidate scoring saved to: {DIRECT_SCORING_OUT}")
        print(f"Direct candidate summary saved to: {DIRECT_SCORING_SUMMARY_OUT}")
        print(f"Direct candidate heatmap saved to: {DIRECT_SCORING_HEATMAP_OUT}")

    print("\nTop recurring NPV-favoring wavelengths:")
    print(
        stats_df[[
            "wavelength_nm",
            "record_count",
            "top_delta_count",
            "mean_npv_minus_pv",
            "mean_npv_sensitivity",
            "NPV_Band_Score",
        ]].sort_values(["NPV_Band_Score", "record_count"], ascending=False).head(12).to_string(index=False)
    )

    print("\nTop candidate indices:")
    print(candidate_df[["rank", "candidate_name", "formula", "candidate_score", "notes"]].to_string(index=False))

    if not direct_summary_df.empty:
        print("\nTop candidates by direct class separation:")
        print(
            direct_summary_df[[
                "rank",
                "candidate_name",
                "mean_direct_score",
                "mean_d_npv_pv",
                "mean_d_npv_be",
                "mean_fisher",
                "formula",
            ]].head(10).to_string(index=False)
        )

    if not mica_df.empty:
        print("\nTop MICA-compatible approximations:")
        print(mica_df[["rank", "candidate_name", "mica_formula", "mean_mica_error_nm"]].to_string(index=False))


if __name__ == "__main__":
    main()