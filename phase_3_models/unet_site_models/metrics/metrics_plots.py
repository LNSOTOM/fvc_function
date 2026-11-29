import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _as_1d_float_array(x) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    if isinstance(x, (list, tuple)):
        return np.array(list(x), dtype=float)
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x.astype(float).reshape(-1)
    return np.array([float(x)], dtype=float)


def metrics_to_long_df(
    metrics_by_block: Sequence[Dict],
    metric_key: str,
    class_index_to_name: Dict[int, str],
    evaluation_set: str,
) -> pd.DataFrame:
    rows = []
    class_indices = sorted(class_index_to_name.keys())

    for block_idx, metrics in enumerate(metrics_by_block, start=1):
        values = _as_1d_float_array(metrics.get(metric_key))
        for class_idx in class_indices:
            if class_idx >= len(values):
                continue
            value = float(values[class_idx])
            if np.isnan(value):
                continue
            rows.append(
                {
                    "Block": block_idx,
                    "Class": class_index_to_name[class_idx],
                    "Value": value,
                    "Evaluation set": evaluation_set,
                }
            )

    return pd.DataFrame(rows)


def counts_to_df(
    metrics_by_block: Sequence[Dict],
    class_index_to_name: Dict[int, str],
    evaluation_set: str,
) -> pd.DataFrame:
    class_indices = sorted(class_index_to_name.keys())

    per_block = []
    for metrics in metrics_by_block:
        counts = _as_1d_float_array(metrics.get("counts_per_class_percentage"))
        if len(counts) == 0:
            continue
        row = {"Evaluation set": evaluation_set}
        for class_idx in class_indices:
            if class_idx < len(counts) and not np.isnan(counts[class_idx]):
                row[class_index_to_name[class_idx]] = float(counts[class_idx])
        per_block.append(row)

    if not per_block:
        return pd.DataFrame(columns=["Class", "Counts", "Evaluation set"])

    df = pd.DataFrame(per_block)
    mean_counts = df.drop(columns=["Evaluation set"]).mean(axis=0, numeric_only=True)

    rows = []
    for class_name, pct in mean_counts.items():
        rows.append(
            {
                "Class": class_name,
                "Counts": f"{evaluation_set[0]}= {pct:.2f}%",
                "Evaluation set": evaluation_set,
            }
        )
    return pd.DataFrame(rows)


def _default_class_palettes() -> Tuple[Dict[str, str], Dict[str, str]]:
    class_palette = {
        "BE": "#dae22f",
        "NPV": "#6332ea",
        "PV": "#e346ee",
        "SI": "#6da4d4",
        "WI": "#68e8d3",
    }
    eval_palette = {
        "VALIDATION": "#55d400",
        "TEST": "#5f00ff",
    }
    return class_palette, eval_palette


def save_f1_violin_boxplot(
    val_metrics_by_block: Sequence[Dict],
    test_metrics_by_block: Sequence[Dict],
    class_index_to_name: Dict[int, str],
    output_dir: str,
    filename: str = "violin_boxplot_f1score_across_blocks.png",
    title: str = "F1-Score Across Blocks",
) -> str:
    import matplotlib.pyplot as plt
    import seaborn as sns

    class_palette, eval_palette = _default_class_palettes()

    val_df = metrics_to_long_df(val_metrics_by_block, "f1", class_index_to_name, "VALIDATION")
    test_df = metrics_to_long_df(test_metrics_by_block, "f1", class_index_to_name, "TEST")
    df = pd.concat([val_df, test_df], ignore_index=True)

    if df.empty:
        raise ValueError("No F1 metrics found to plot")

    # Counts annotations (mean across blocks)
    counts_val = counts_to_df(val_metrics_by_block, class_index_to_name, "VALIDATION")
    counts_test = counts_to_df(test_metrics_by_block, class_index_to_name, "TEST")
    counts_df = pd.concat([counts_val, counts_test], ignore_index=True)

    # Ensure consistent class ordering
    class_order = [class_index_to_name[i] for i in sorted(class_index_to_name.keys())]

    fig, ax = plt.subplots(figsize=(18, 10))

    # Violin (distribution) + boxplot (summary) overlay.
    # Keep it simple and robust (few blocks => few points).
    sns.violinplot(
        data=df,
        x="Class",
        y="Value",
        hue="Evaluation set",
        order=class_order,
        palette=eval_palette,
        split=True,
        inner=None,
        cut=0,
        linewidth=0,
        ax=ax,
    )

    # Make violins semi-transparent (seaborn doesn't expose alpha directly).
    violin_collections = list(ax.collections)
    for coll in violin_collections:
        try:
            coll.set_alpha(0.35)
        except Exception:
            pass

    sns.boxplot(
        data=df,
        x="Class",
        y="Value",
        hue="Evaluation set",
        order=class_order,
        palette=eval_palette,
        dodge=True,
        width=0.35,
        showcaps=True,
        boxprops={"facecolor": "white", "zorder": 3},
        medianprops={"color": "black"},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
        ax=ax,
        zorder=3,
    )

    # Mean points
    class_to_x = {cls: i for i, cls in enumerate(class_order)}
    hue_order = ["VALIDATION", "TEST"]
    hue_offset = {"VALIDATION": -0.18, "TEST": 0.18}
    means = df.groupby(["Class", "Evaluation set"], as_index=False)["Value"].mean()
    for _, row in means.iterrows():
        cls = row["Class"]
        ev = row["Evaluation set"]
        if cls not in class_to_x:
            continue
        ax.scatter(
            class_to_x[cls] + hue_offset.get(ev, 0.0),
            row["Value"],
            color="black",
            s=60,
            zorder=5,
        )

    # Remove duplicated legend entries (violin + boxplot)
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    unique_handles = []
    unique_labels = []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen[l] = True
        unique_handles.append(h)
        unique_labels.append(l)
    ax.legend(unique_handles, unique_labels, title="Evaluation set", loc="upper right")

    ax.set_xlabel("Class")
    ax.set_ylabel("F1-Score")
    ax.set_title(title)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, color="gray", linestyle="--", linewidth=0.5, alpha=0.3)

    # Counts annotation: place two rows at top
    if not counts_df.empty:
        y_positions = {"VALIDATION": 1.03, "TEST": 1.00}
        for _, row in counts_df.iterrows():
            cls = row["Class"]
            if cls not in class_to_x:
                continue
            ax.text(
                x=class_to_x[cls],
                y=y_positions.get(row["Evaluation set"], 1.03),
                s=row["Counts"],
                ha="center",
                va="center",
                fontsize=12,
                color="black",
            )

    # Ensure x ticks are aligned to numeric positions we used above.
    ax.set_xticks(range(len(class_order)))
    ax.set_xticklabels(class_order)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_iou_boxplot(
    val_metrics_by_block: Sequence[Dict],
    test_metrics_by_block: Sequence[Dict],
    class_index_to_name: Dict[int, str],
    output_dir: str,
    filename: str = "boxplot_iou_across_blocks.png",
    title: str = "IoU Across Blocks",
) -> str:
    import matplotlib.pyplot as plt
    import seaborn as sns

    _, eval_palette = _default_class_palettes()

    val_df = metrics_to_long_df(val_metrics_by_block, "iou", class_index_to_name, "VALIDATION")
    test_df = metrics_to_long_df(test_metrics_by_block, "iou", class_index_to_name, "TEST")
    df = pd.concat([val_df, test_df], ignore_index=True)

    if df.empty:
        raise ValueError("No IoU metrics found to plot")

    class_order = [class_index_to_name[i] for i in sorted(class_index_to_name.keys())]

    fig, ax = plt.subplots(figsize=(18, 8))

    sns.boxplot(
        data=df,
        x="Class",
        y="Value",
        hue="Evaluation set",
        order=class_order,
        palette=eval_palette,
        width=0.55,
        dodge=True,
        showfliers=True,
        boxprops={"facecolor": "white"},
        medianprops={"color": "black"},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
        ax=ax,
    )

    # Mean points
    class_to_x = {cls: i for i, cls in enumerate(class_order)}
    hue_offset = {"VALIDATION": -0.18, "TEST": 0.18}
    means = df.groupby(["Class", "Evaluation set"], as_index=False)["Value"].mean()
    for _, row in means.iterrows():
        cls = row["Class"]
        ev = row["Evaluation set"]
        if cls not in class_to_x:
            continue
        ax.scatter(
            class_to_x[cls] + hue_offset.get(ev, 0.0),
            row["Value"],
            color="black",
            s=60,
            zorder=5,
        )

    ax.set_xlabel("Class")
    ax.set_ylabel("IoU")
    ax.set_title(title)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, color="gray", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.legend(title="Evaluation set", loc="upper right")

    ax.set_xticks(range(len(class_order)))
    ax.set_xticklabels(class_order)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
