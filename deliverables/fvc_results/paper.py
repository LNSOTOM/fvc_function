"""Read manuscript tables and check the provenance of the paper snapshot."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from io_compat import is_file, read_bytes


TABLES = {
    "ablation": ("tab:aggregate_variant_performance", [
        "Variant", "NPV F1 (change from M1)", "Mean F1", "mIoU (change from M1)",
    ]),
    "baselines": ("tab:external_model_comparison", [
        "Model", "BE F1", "NPV F1", "PV F1", "Mean F1",
        "BE IoU", "NPV IoU", "PV IoU", "mIoU",
    ]),
    "resolution": ("tab:matched_spatial_resolution", [
        "Input configuration", "Resolution", "BE F1", "NPV F1", "PV F1", "Mean F1",
        "BE IoU", "NPV IoU", "PV IoU", "mIoU",
    ]),
    "transfer": ("tab:cross_site_zero_shot", [
        "Model", "Configuration", "BE F1", "NPV F1", "PV F1", "Macro F1", "mIoU",
    ]),
    "deployment": ("tab:trt_deployment_performance", [
        "Sensor", "Engine", "Size (MiB)", "Latency (ms)", "Throughput (tiles/s)",
        "Speed-up", "Agreement (%)", "mIoU",
    ]),
    "weights_validation": ("tab:npv_weight_sensitivity_validation", [
        "BE/NPV/PV weights", "NPV precision", "NPV recall", "NPV F1", "Macro F1", "mIoU",
    ]),
    "weights_test": ("tab:npv_weight_sensitivity_test", [
        "BE/NPV/PV weights", "NPV precision", "NPV recall", "NPV F1", "Macro F1", "mIoU",
    ]),
}

FIGURES = {
    "study_area": ("docs/study_area_paper3.png", "fig:1ocationStudy"),
    "study_sites": ("docs/studySites_paper3.png", "fig:studyArea_sites"),
    "classes": ("docs/spectrum_FVCclasses.png", "fig:spectral_structure_fvcClasses"),
    "ablation_npv": ("docs/npv_f1_model_variant_heatmap.png", "fig:within_site_npv_f1_miou_heatmaps"),
    "ablation_miou": ("docs/miou_model_variant_heatmap.png", "fig:within_site_npv_f1_miou_heatmaps"),
    "patches": ("docs/tile65_fx10_fx17_patch_scale_m1_m3_m5_mc_uncertainty.png", "fig:within_site_patchscale_variant_mc"),
    "within_site": ("docs/inference_sensors.png", "fig:within_site_mica_vs_fx10fx17"),
    "uncertainty": ("docs/inference_sensors_monteCarlo.png", "fig:within_site_mica_vs_fx10fx17_uncertainty"),
    "transfer": ("docs/inference_newSite_sensors.png", "fig:cross_site_patchscale_m5"),
    "spectra": ("docs/spectral_cnn.png", "fig:spectral_response"),
    "indices": ("docs/tiles_hyperspectral_65_spectral_indices_normalised.png", "fig:spectral_index_maps"),
    "importance": ("docs/mica_hyspec_overall_top_class_relevance_bands_bar.png", "fig:class_wise_spectral_importance"),
    "deployment": ("docs/speed_vs_parity_tradeoff.png", "fig:tensorRT_speed_parity"),
}


async def image_or_note(mo, root: Path, path: Path, alt: str, width: str | None = None):
    """PNGs are not version-controlled; show a regeneration hint when absent."""
    if await is_file(root, path):
        return mo.image(src=await read_bytes(root, path), alt=alt, width=width)
    return mo.callout(mo.md(
        f"Image not available locally: `{path.name}`. PNG files are not committed; "
        "run `refresh_paper.py`, `build_bundle.py` or `refresh_reuse.py` to regenerate them."
    ), kind="neutral")


def digest(path: Path) -> str:
    """Local-only hash helper used by the refresh_*.py maintenance scripts."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_text(tex: str, label: str) -> str:
    marker = rf"\label{{{label}}}"
    if tex.count(marker) != 1:
        raise ValueError(f"Expected exactly one manuscript table label {label}.")
    index = tex.index(marker)
    start = tex.rfind(r"\begin{table}", 0, index)
    end = tex.find(r"\end{table}", index)
    if start == -1 or end == -1:
        raise ValueError(f"Could not locate table boundaries for {label}.")
    return tex[start:end]


def clean_cell(cell: str) -> str:
    cell = cell.strip()
    cell = re.sub(r"\\(?:mathbf|textbf|mathrm|boldsymbol)\{([^{}]*)\}", r"\1", cell)
    cell = cell.replace(r"\(", "").replace(r"\)", "").replace("$", "")
    cell = cell.replace(r"\pm", "±").replace(r"\%", "%").replace(r"\_", "_")
    cell = cell.replace(r"\times", "×").replace("~", " ").replace("--", "–")
    cell = re.sub(r"\\cite[tp]?\{[^{}]*\}", "", cell)
    return " ".join(cell.split())


def paper_table(tex: str, key: str) -> list[dict[str, str]]:
    label, headers = TABLES[key]
    source = table_text(tex, label)
    start = source.find(r"\midrule")
    end = source.rfind(r"\bottomrule")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Missing data-row boundaries in {label}.")
    source = source[start + len(r"\midrule"):end]
    rows = []
    for line in source.split(r"\\"):
        line = line.strip()
        if not line:
            continue
        values = [clean_cell(value) for value in line.split("&")]
        if len(values) != len(headers):
            raise ValueError(f"{label}: expected {len(headers)} columns, got {len(values)}.")
        rows.append(dict(zip(headers, values)))
    if not rows:
        raise ValueError(f"No data rows in {label}.")
    return rows


async def load_paper(root: Path) -> dict:
    from paper_sections import REVIEWED_TEX_SHA256

    paper = root / "paper"
    manifest = json.loads((await read_bytes(root, paper / "manifest.json")).decode("utf-8"))
    tex_path = paper / "elsarticle-template-harv.tex"
    tex_bytes = await read_bytes(root, tex_path)
    if hashlib.sha256(tex_bytes).hexdigest() != manifest["tex_sha256"]:
        raise ValueError("Manuscript snapshot hash does not match the manifest.")
    if manifest["tex_sha256"] != REVIEWED_TEX_SHA256:
        raise ValueError("Manuscript has changed; review paper_sections.py before updating its reviewed hash.")
    tex = tex_bytes.decode("utf-8")
    tables = {key: paper_table(tex, key) for key in TABLES}
    for key, (source, label) in FIGURES.items():
        figure = manifest["figures"][key]
        if figure["source"] != source or figure["label"] != label:
            raise ValueError(f"Mismatched manuscript figure: {key}.")
    return {"manifest": manifest, "tables": tables}
