#!/usr/bin/env python3
"""Plot FVC metric heatmaps across sensors, patch scales, and model variants."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

try:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
except ModuleNotFoundError as exc:
    env_python = Path(os.environ.get("ENV_PYTHON", "/home/laura/.local/share/mamba/envs/fvc_function/bin/python"))
    if env_python.exists() and Path(sys.executable).resolve() != env_python.resolve():
        os.execv(str(env_python), [str(env_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(
        "matplotlib, pandas, and seaborn are required. Run with the project environment, for example: "
        f"{env_python} {Path(__file__).resolve()}"
    ) from exc


VARIANT_LABELS = {
    "M1": "Baseline U-Net",
    "M2": "Spectral adapter",
    "M3": "Spectral adapter + NPV-weighted loss",
    "M4": "Spectral adapter + transformer",
    "M5": "Spectral adapter + transformer + NPV-weighted loss",
}

MODEL_ORDER = ["M1", "M2", "M3", "M4", "M5"]
SENSOR_ORDER = ["MICA", "FX10", "FX17", "FX10_FX17"]
SCALE_ORDER = ["152px", "224px", "304px"]
ROBUST_LOG_PATTERN = "mica_robust_variants_s304_crop608_*/MICA_*_robust.log"


def sensor_group(row_label: str) -> str:
    if row_label.startswith("FX10-FX17"):
        return "FX10-FX17"
    if row_label.startswith("FX10"):
        return "FX10"
    if row_label.startswith("FX17"):
        return "FX17"
    if row_label.startswith("MICA"):
        return "MICA"
    return row_label.split(" | ", maxsplit=1)[0]


def bold_sensor_group_max_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Return annotations with the best cell per sensor family rendered in bold."""
    labels = df.copy().astype(str)
    group_maxima: dict[str, float] = {}
    for row_label, row in df.iterrows():
        group = sensor_group(str(row_label))
        row_max = row.max()
        if group not in group_maxima or row_max > group_maxima[group]:
            group_maxima[group] = row_max

    for row_label, row in df.iterrows():
        group = sensor_group(str(row_label))
        for column_label, value in row.items():
            label = f"{value:.3f}"
            if value == group_maxima[group]:
                label = rf"$\bf{{{label}}}$"
            labels.loc[row_label, column_label] = label
    return labels


def model_variant(variant: str) -> str | None:
    if "_aug_spec_transformer_weights" in variant:
        return "M5"
    if "_aug_spectral_weights" in variant:
        return "M3"
    if "_aug_spec_transformer" in variant:
        return "M4"
    if "_aug_spectral" in variant:
        return "M2"
    if variant.endswith("_aug") or variant == "_aug":
        return "M1"
    return None


def row_label(sensor: str, scale: str, checkpoint_dir: str) -> str:
    sensor_label = sensor.replace("_", "-")
    return f"{sensor_label} | {scale}"


def parse_average_best_test_metrics(log_path: Path) -> dict[str, object] | None:
    text = log_path.read_text(errors="ignore")
    pattern = re.compile(
        r"Average Metrics Across All Best Models \(Test Set\):\s*\n"
        r"Accuracy:\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*\n"
        r"Precision:\s*.+?\n"
        r"Recall:\s*.+?\n"
        r"F1 Score:\s*(?P<f1>.+?)\n"
        r"IoU:\s*(?P<iou>.+?)\n"
        r"MIoU:\s*(?P<miou>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*\n"
        r"Average metrics across all blocks saved to\s*(?P<checkpoint>.+)",
        flags=re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return None

    match = matches[-1]
    iou_values = [float(value) for value in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", match.group("iou"))]
    f1_values = [float(value) for value in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", match.group("f1"))]
    if len(iou_values) < 3 or len(f1_values) < 3:
        return None
    checkpoint_dir = match.group("checkpoint").strip()
    return {
        "Sensor": "MICA",
        "Variant": "_" + Path(checkpoint_dir).name.removeprefix("MICA_").removesuffix("_s304_crop608_robust"),
        "Scale": "304px",
        "IoU_BE": iou_values[0],
        "IoU_NPV": iou_values[1],
        "IoU_PV": iou_values[2],
        "F1_BE": f1_values[0],
        "F1_NPV": f1_values[1],
        "F1_PV": f1_values[2],
        "MF1": sum(f1_values) / len(f1_values),
        "MIoU": float(match.group("miou")),
        "CheckpointDir": checkpoint_dir,
    }


def load_mica_robust_metrics(log_root: Path) -> pd.DataFrame:
    if not log_root.exists():
        return pd.DataFrame()

    latest_by_model: dict[str, tuple[float, dict[str, object]]] = {}
    for log_path in log_root.glob(ROBUST_LOG_PATTERN):
        if log_path.name.endswith(".fault.log"):
            continue
        row = parse_average_best_test_metrics(log_path)
        if row is None:
            continue
        row["ModelVariant"] = model_variant(str(row["Variant"]))
        if row["ModelVariant"] not in MODEL_ORDER:
            continue
        modified_time = log_path.stat().st_mtime
        previous = latest_by_model.get(str(row["ModelVariant"]))
        if previous is None or modified_time >= previous[0]:
            latest_by_model[str(row["ModelVariant"])] = (modified_time, row)

    if not latest_by_model:
        return pd.DataFrame()
    return pd.DataFrame([latest_by_model[variant][1] for variant in MODEL_ORDER if variant in latest_by_model])


def load_metrics(metrics_csv: Path, robust_log_root: Path, mica_source: str) -> pd.DataFrame:
    required_columns = {
        "Sensor",
        "Variant",
        "Scale",
        "IoU_BE",
        "IoU_NPV",
        "IoU_PV",
        "F1_BE",
        "F1_NPV",
        "F1_PV",
        "MF1",
        "MIoU",
        "CheckpointDir",
    }
    metrics = pd.read_csv(metrics_csv)
    missing = sorted(required_columns.difference(metrics.columns))
    if missing:
        raise ValueError(f"Missing required columns in {metrics_csv}: {', '.join(missing)}")

    if mica_source == "robust":
        robust_metrics = load_mica_robust_metrics(robust_log_root)
        if not robust_metrics.empty:
            metrics = pd.concat([metrics[metrics["Sensor"] != "MICA"], robust_metrics], ignore_index=True)
        else:
            print(
                f"Warning: no MICA robust logs found under {robust_log_root}; using MICA rows from {metrics_csv}.",
                file=sys.stderr,
            )

    metrics["ModelVariant"] = metrics["Variant"].map(model_variant)
    metrics = metrics[metrics["ModelVariant"].isin(MODEL_ORDER)].copy()
    metrics["RowLabel"] = metrics.apply(
        lambda row: row_label(row["Sensor"], row["Scale"], row["CheckpointDir"]),
        axis=1,
    )
    metrics["SensorOrder"] = metrics["Sensor"].map({sensor: index for index, sensor in enumerate(SENSOR_ORDER)})
    metrics["ScaleOrder"] = metrics["Scale"].map({scale: index for index, scale in enumerate(SCALE_ORDER)})
    metrics = metrics.sort_values(["SensorOrder", "ScaleOrder", "ModelVariant"])
    return metrics


def build_heatmap(metrics: pd.DataFrame, value_column: str) -> pd.DataFrame:
    heatmap = metrics.pivot_table(
        index="RowLabel",
        columns="ModelVariant",
        values=value_column,
        aggfunc="mean",
    )
    row_order = metrics.drop_duplicates("RowLabel").sort_values(["SensorOrder", "ScaleOrder"])["RowLabel"].tolist()
    return heatmap.reindex(index=row_order, columns=MODEL_ORDER)


def display_mica_sensor_label(heatmap: pd.DataFrame) -> pd.DataFrame:
    return heatmap.rename(index=lambda label: str(label).replace("MICA robust", "MICA"))


def write_summary(metrics: pd.DataFrame, output_dir: Path, output_stem: str) -> None:
    summary = metrics.groupby("ModelVariant", sort=False).agg(
        **{
            "Variant": ("ModelVariant", "first"),
            "Mean NPV IoU": ("IoU_NPV", "mean"),
            "NPV F1": ("F1_NPV", "mean"),
            "Mean F1": ("MF1", "mean"),
            "mIoU": ("MIoU", "mean"),
        }
    )
    summary = summary.reindex(MODEL_ORDER)
    summary["Main change"] = [VARIANT_LABELS[variant] for variant in summary.index]
    summary["Delta NPV IoU"] = summary["Mean NPV IoU"] - summary.loc["M1", "Mean NPV IoU"]
    summary["Delta mIoU"] = summary["mIoU"] - summary.loc["M1", "mIoU"]
    summary = summary[
        ["Variant", "Main change", "Mean NPV IoU", "Delta NPV IoU", "NPV F1", "Mean F1", "mIoU", "Delta mIoU"]
    ]
    summary.to_csv(output_dir / f"{output_stem}.csv", index=False)


def build_best_variant_table(metrics: pd.DataFrame) -> pd.DataFrame:
    best_indices = metrics.groupby("RowLabel", sort=False)["F1_NPV"].idxmax()
    best = metrics.loc[best_indices].sort_values(["SensorOrder", "ScaleOrder"]).copy()
    selected_row_labels = set(best[best["ModelVariant"] == "M5"]["RowLabel"])
    fx10_fx17_m5 = metrics[
        metrics["RowLabel"].str.startswith("FX10-FX17")
        & (metrics["ModelVariant"] == "M5")
        & ~metrics["RowLabel"].isin(selected_row_labels)
    ].copy()
    best["Selection"] = "Best NPV F1"
    fx10_fx17_m5["Selection"] = "FX10-FX17 M5"
    selected = pd.concat([best, fx10_fx17_m5], ignore_index=True).sort_values(
        ["SensorOrder", "ScaleOrder", "Selection"]
    )
    selected["Variant"] = selected["ModelVariant"]
    selected["Model description"] = selected["ModelVariant"].map(VARIANT_LABELS)
    table = selected[
        ["RowLabel", "Selection", "Variant", "Model description", "F1_NPV", "IoU_NPV", "MIoU", "MF1", "IoU_BE", "IoU_PV"]
    ].rename(
        columns={
            "RowLabel": "Sensor/profile | patch scale",
            "MF1": "Mean F1",
            "F1_NPV": "NPV F1-score",
            "IoU_NPV": "NPV IoU",
            "MIoU": "mIoU",
            "IoU_BE": "BE IoU",
            "IoU_PV": "PV IoU",
        }
    )
    return table


def write_best_variant_table(table: pd.DataFrame, output_dir: Path, output_stem: str) -> None:
    table.to_csv(output_dir / f"{output_stem}.csv", index=False)


def save_best_variant_table(table: pd.DataFrame, output_dir: Path, output_stem: str) -> None:
    display_table = table.copy()
    metric_columns = ["NPV F1-score", "NPV IoU", "mIoU", "Mean F1", "BE IoU", "PV IoU"]
    for column in metric_columns:
        display_table[column] = display_table[column].map(lambda value: f"{value:.3f}")

    fig_height = max(2.6, 0.48 * len(display_table) + 1.0)
    fig, ax = plt.subplots(figsize=(13.5, fig_height))
    ax.axis("off")
    table_artist = ax.table(
        cellText=display_table.values,
        colLabels=display_table.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(10)
    table_artist.scale(1, 1.45)

    for (row, column), cell in table_artist.get_celld().items():
        cell.set_edgecolor("#ffffff")
        if row == 0:
            cell.set_facecolor("#2f2f3a")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f2f2f6")
        else:
            cell.set_facecolor("#ffffff")
        if column in (0, 2):
            cell.get_text().set_ha("left")

    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def pareto_frontier(points: pd.DataFrame) -> pd.DataFrame:
    frontier_rows = []
    best_f1 = float("-inf")
    for _, row in points.sort_values(["MIoU", "F1_NPV"], ascending=[False, False]).iterrows():
        if row["F1_NPV"] > best_f1:
            frontier_rows.append(row)
            best_f1 = row["F1_NPV"]
    return pd.DataFrame(frontier_rows).sort_values("MIoU")


def save_pareto_plot(metrics: pd.DataFrame, output_dir: Path, output_stem: str) -> None:
    plot_data = metrics.copy()
    plot_data["SensorGroup"] = plot_data["RowLabel"].map(sensor_group)
    sensor_order = ["MICA", "FX10", "FX17", "FX10-FX17"]
    sensor_palette = dict(zip(sensor_order, sns.color_palette("magma", n_colors=len(sensor_order))))
    model_markers = {"M1": "s", "M2": "X", "M3": "o", "M4": "P", "M5": "D"}

    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    sns.scatterplot(
        data=plot_data,
        x="MIoU",
        y="F1_NPV",
        hue="SensorGroup",
        hue_order=sensor_order,
        style="ModelVariant",
        style_order=MODEL_ORDER,
        markers=model_markers,
        s=115,
        edgecolor="white",
        linewidth=0.7,
        palette=sensor_palette,
        legend=False,
        ax=ax,
    )

    for group, group_data in plot_data.groupby("SensorGroup", sort=False):
        frontier = pareto_frontier(group_data)
        if frontier.empty:
            continue
        color = sensor_palette.get(group, "#333333")
        ax.plot(frontier["MIoU"], frontier["F1_NPV"], color=color, linewidth=1.3, alpha=0.75)

    ax.set_xlabel("mIoU", fontsize=14)
    ax.set_ylabel("NPV F1-score", fontsize=14)
    ax.tick_params(axis="both", labelsize=14)
    sensor_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label=sensor,
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=10,
        )
        for sensor, color in sensor_palette.items()
    ]
    model_handles = [
        Line2D([0], [0], marker=marker, color="#333333", linestyle="None", label=model, markersize=11)
        for model, marker in model_markers.items()
    ]
    sensor_legend = ax.legend(
        handles=sensor_handles,
        title="Sensor",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=14,
        title_fontsize=14,
    )
    ax.add_artist(sensor_legend)
    ax.legend(
        handles=model_handles,
        title="Model variant",
        bbox_to_anchor=(1.02, 0.62),
        loc="upper left",
        fontsize=14,
        title_fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_within_scale_pareto_plot(metrics: pd.DataFrame, output_dir: Path, output_stem: str) -> None:
    plot_data = metrics.copy()
    plot_data["SensorGroup"] = plot_data["RowLabel"].map(sensor_group)
    sensor_order = ["MICA", "FX10", "FX17", "FX10-FX17"]
    sensor_palette = dict(zip(sensor_order, sns.color_palette("magma", n_colors=len(sensor_order))))
    model_markers = {"M1": "s", "M2": "X", "M3": "o", "M4": "P", "M5": "D"}
    scales = [scale for scale in SCALE_ORDER if scale in set(plot_data["Scale"])]

    fig, axes = plt.subplots(1, len(scales), figsize=(4.3 * len(scales), 5.8), sharex=True, sharey=True)
    if len(scales) == 1:
        axes = [axes]

    for ax, scale in zip(axes, scales):
        scale_data = plot_data[plot_data["Scale"] == scale]
        sns.scatterplot(
            data=scale_data,
            x="MIoU",
            y="F1_NPV",
            hue="SensorGroup",
            hue_order=sensor_order,
            style="ModelVariant",
            style_order=MODEL_ORDER,
            markers=model_markers,
            s=105,
            edgecolor="white",
            linewidth=0.7,
            palette=sensor_palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(scale, fontsize=14)
        ax.set_xlabel("mIoU", fontsize=14)
        ax.set_ylabel("NPV F1-score" if ax is axes[0] else "", fontsize=14)
        ax.tick_params(axis="both", labelsize=14)

    sensor_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label=sensor,
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=10,
        )
        for sensor, color in sensor_palette.items()
    ]
    model_handles = [
        Line2D([0], [0], marker=marker, color="#333333", linestyle="None", label=model, markersize=11)
        for model, marker in model_markers.items()
    ]
    sensor_legend = axes[-1].legend(
        handles=sensor_handles,
        title="Sensor",
        bbox_to_anchor=(1.04, 1),
        loc="upper left",
        fontsize=14,
        title_fontsize=14,
    )
    axes[-1].add_artist(sensor_legend)
    axes[-1].legend(
        handles=model_handles,
        title="Model variant",
        bbox_to_anchor=(1.04, 0.58),
        loc="upper left",
        fontsize=14,
        title_fontsize=14,
    )

    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_metric_heatmap(
    heatmap: pd.DataFrame,
    output_dir: Path,
    output_stem: str,
    colorbar_label: str,
    palette: str = "mako",
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    sns.heatmap(
        heatmap,
        annot=bold_sensor_group_max_labels(heatmap),
        fmt="",
        cmap=palette,
        linewidths=0.6,
        linecolor="white",
        vmin=float(heatmap.min().min()),
        vmax=float(heatmap.max().max()),
        cbar_kws={"label": colorbar_label, "shrink": 0.82, "pad": 0.02},
        annot_kws={"fontsize": 14},
        ax=ax,
    )

    # ax.set_title("NPV IoU by sensor/profile, patch scale, and model variant", pad=14)
    ax.set_xlabel("Model variant")
    ax.set_ylabel("Sensor | patch scale")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.ax.yaxis.label.set_size(14)

    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_outputs(metrics: pd.DataFrame, npv_iou: pd.DataFrame, output_dir: Path, output_suffix: str) -> None:
    write_summary(metrics, output_dir, f"npv_iou_model_variant_summary{output_suffix}")
    best_variant_table = build_best_variant_table(metrics)
    write_best_variant_table(best_variant_table, output_dir, f"best_variant_by_npv_f1{output_suffix}")
    save_best_variant_table(best_variant_table, output_dir, f"best_variant_by_npv_f1{output_suffix}")
    save_pareto_plot(metrics, output_dir, f"npv_f1_miou_pareto_plot{output_suffix}")
    save_within_scale_pareto_plot(metrics, output_dir, f"npv_f1_miou_pareto_by_scale{output_suffix}")


def plot_heatmap(metrics_csv: Path, output_dir: Path, robust_log_root: Path, mica_source: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        context="paper",
        style="white",
        rc={
            "font.size": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        },
    )
    metrics = load_metrics(metrics_csv, robust_log_root, mica_source)
    npv_iou = build_heatmap(metrics, "IoU_NPV")
    be_f1 = build_heatmap(metrics, "F1_BE")
    npv_f1 = build_heatmap(metrics, "F1_NPV")
    pv_f1 = build_heatmap(metrics, "F1_PV")
    mean_f1 = build_heatmap(metrics, "MF1")
    miou = build_heatmap(metrics, "MIoU")
    output_suffix = "" if mica_source == "robust" else "_csv_mica"

    save_metric_heatmap(npv_iou, output_dir, f"npv_iou_model_variant_heatmap{output_suffix}", "NPV IoU", palette="BuPu_r")
    save_metric_heatmap(be_f1, output_dir, f"be_f1_model_variant_heatmap{output_suffix}", "BE F1-score")
    save_metric_heatmap(display_mica_sensor_label(npv_f1), output_dir, f"npv_f1_model_variant_heatmap{output_suffix}", "NPV F1-score")
    save_metric_heatmap(pv_f1, output_dir, f"pv_f1_model_variant_heatmap{output_suffix}", "PV F1-score")
    save_metric_heatmap(mean_f1, output_dir, f"mean_f1_model_variant_heatmap{output_suffix}", "Mean F1-score")
    save_metric_heatmap(miou, output_dir, f"miou_model_variant_heatmap{output_suffix}", "MIoU", palette="BuPu_r")
    write_outputs(metrics, npv_iou, output_dir, output_suffix)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=repo_root / "phase_3_models/performance_metrics/sensor_metrics.csv",
        help="CSV produced by scripts/collect_sensor_metrics.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "figures",
        help="Directory for heatmap and summary outputs.",
    )
    parser.add_argument(
        "--robust-log-root",
        type=Path,
        default=repo_root / "logs/sensor_profile_runs",
        help="Root containing MICA robust run logs used when --mica-source=robust.",
    )
    parser.add_argument(
        "--mica-source",
        choices=("robust", "csv"),
        default="robust",
        help="Use MICA robust best-test logs for the MICA row, or write separate *_csv_mica outputs from the metrics CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_heatmap(args.metrics_csv, args.output_dir, args.robust_log_root, args.mica_source)


if __name__ == "__main__":
    main()