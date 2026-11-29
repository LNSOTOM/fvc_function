"""Portable readers for archived, provenance-labelled FVC results."""

from __future__ import annotations

import csv
import io
import json
import re
import statistics
from html.parser import HTMLParser
from pathlib import Path


class TableParser(HTMLParser):
    """Keep table text and headers, never active notebook HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.row: list[str] = []
        self.parts: list[str] = []
        self.in_cell = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"}:
            self.in_cell = True
            self.parts = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.in_cell:
            self.row.append("".join(self.parts).strip())
            self.in_cell = False
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def table_rows(html: str) -> list[dict[str, str]]:
    parser = TableParser()
    parser.feed(html)
    if not parser.rows:
        raise ValueError("Saved HTML output contains no table rows.")
    width = max(map(len, parser.rows))
    headers = parser.rows[0]
    names = [
        f"{headers[i] or 'index'} [{i + 1}]" if i < len(headers) else f"column {i + 1}"
        for i in range(width)
    ]
    return [
        dict(zip(names, row + [""] * (width - len(row))))
        for row in parser.rows[1:]
    ]


def load_bundle(root: Path) -> dict:
    path = root / "data/bundle.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run build_bundle.py first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise ValueError("Unsupported results-bundle schema.")
    return data


def csv_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def experiment_rows(bundle: dict) -> list[dict]:
    rows = []
    for metric in bundle["dataset"]["metrics"]:
        values = metric["values"]
        row = {
            "Run": metric["run"],
            "Archive": metric["archive"],
            "File": metric["source"],
            "Split": "best validation (per fold)",
            "OA": values["accuracy"],
            "mIoU": values["miou"],
            "Patch (px, from name)": (
                int(match.group(1))
                if (match := re.search(r"(?:^|_)s(\d+)(?:_|$)", metric["run"]))
                else None
            ),
        }
        for i, label in enumerate(("BE", "NPV", "PV")):
            row[f"F1_{label}"] = values["f1"][i]
            row[f"IoU_{label}"] = values["iou"][i]
        rows.append(row)
    return rows


def fold_summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["Run"], row["Archive"]), []).append(row)
    summary = []
    for (run, archive), folds in groups.items():
        result = {"Run": run, "Archive": archive, "Folds": len(folds),
                  "Split": "best validation (unweighted fold mean)"}
        for key in ("OA", "mIoU", "F1_NPV", "IoU_NPV"):
            values = [fold[key] for fold in folds]
            result[key] = statistics.mean(values)
            result[f"{key} SD"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(result)
    return summary


def table_topics(source: str) -> set[str]:
    name = source.lower()
    topics = {"Model comparisons"}
    if any(word in name for word in ("site13", "site2", "external", "zero_shot", "few_shot")):
        topics.add("External validation")
    if any(word in name for word in ("resolution", "scale", "patch", "mica_10cm", "mica_05cm")):
        topics.add("Spatial scale & patches")
    if any(word in name for word in ("aug", "robust", "shadow")):
        topics.add("Augmentation")
    if any(word in name for word in ("spectral", "separability", "band_", "pca", "index", "water")):
        topics.add("Spectral analysis")
    return topics
