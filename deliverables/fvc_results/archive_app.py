import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="FVC | Results and reproducibility")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    from paper import image_or_note
    from results import csv_rows, experiment_rows, fold_summary, load_bundle, table_topics

    root = Path(__file__).resolve().parent
    bundle = load_bundle(root)
    return (
        bundle,
        csv_rows,
        experiment_rows,
        fold_summary,
        image_or_note,
        mo,
        root,
        table_topics,
    )


@app.cell
def _(bundle, mo):
    mo.md(
        f"""
        # FVC: results and reproducibility
        **BE / NPV / PV** | model versions, transfer, spatial support and spectral evidence

        Snapshot: **{bundle['generated_at'][:10]}**.
        Start with the outputs; use **Reproduce** for the three-phase workflow.
        No training or inference runs when this app opens.
        """
    )
    section = mo.ui.tabs({
        name: mo.md(description)
        for name, description in {
            "Overview": "Evidence inventory and limitations.",
            "Model comparisons": "Internal ablations and alternative models; retain split and fold context.",
            "External validation": "External-site tables and maps; distinguish zero-shot and adaptation.",
            "Spatial scale & patches": "Resolution controls, patch support and mosaicking.",
            "Augmentation": "Image/mask transformations and shadow-robustness inspection.",
            "Spectral analysis": "Observed spectra, indices, band relevance, PCA and proxy caveats.",
            "Reproduce": "Preprocessing, reference data, training, inference and analysis source.",
        }.items()
    })
    section
    return (section,)


@app.cell
def _(bundle, mo, section, table_topics):
    topic = {
        "Model comparisons": "Models",
        "External validation": "External validation",
        "Spatial scale & patches": "Spatial scale & patches",
        "Augmentation": "Augmentation",
        "Spectral analysis": "Spectral analysis",
    }.get(section.value)
    options = {
        notebook["name"]: notebook["name"]
        for notebook in bundle["notebooks"]
        if topic is None or topic in notebook["topics"]
        or any(topic in cell["topics"] for cell in notebook["cells"])
    }
    notebook_picker = mo.ui.dropdown(options, value=next(iter(options), None), label="Notebook evidence")
    table_options = {
        table["source"]: index for index, table in enumerate(bundle["dataset"]["tables"])
        if section.value in {"Overview", "Reproduce"} or section.value in table_topics(table["source"])
    }
    table_picker = mo.ui.dropdown(
        table_options, value=next(iter(table_options), None), label="Original dataset CSV"
    )
    archive_picker = mo.ui.dropdown(
        ["current", "historical (before)"], value="current", label="Experiment archive"
    )
    mo.hstack([notebook_picker, table_picker, archive_picker], wrap=True)
    return archive_picker, notebook_picker, table_picker, topic


@app.cell
def _(
    archive_picker,
    bundle,
    csv_rows,
    experiment_rows,
    fold_summary,
    image_or_note,
    mo,
    notebook_picker,
    root,
    section,
    table_picker,
    topic,
):
    _blocks = []
    if section.value == "Overview":
        _figures = sum(
            artifact["kind"] == "image"
            for notebook in bundle["notebooks"]
            for cell in notebook["cells"] for artifact in cell["artifacts"]
        )
        _blocks = [
            mo.md(f"## Evidence available\n"
                  f"**{len(bundle['notebooks'])} notebooks** | **{_figures} figures** | "
                  f"**{len(bundle['dataset']['metrics'])} fold metrics** | "
                  f"**{len(bundle['dataset']['tables'])} CSV tables**"),
            mo.callout(mo.md("\n".join(f"- {item}" for item in bundle["limits"])), kind="warn"),
            mo.ui.table([
                {"Notebook": n["name"], "Topics": ", ".join(n["topics"]),
                 "Saved output cells": len(n["cells"])}
                for n in bundle["notebooks"]
            ], selection=None),
            mo.md(f"Dataset checked: `{bundle['dataset']['root']}`. "
                  f"{len(bundle['dataset']['skipped'])} CSVs excluded by size/name policy; "
                  "see the bundle manifest for the explicit list."),
        ]
    elif section.value == "Reproduce":
        _blocks = [
            mo.md("""
            ## Workflow, in execution order
            1. **Configure**: `workflow/configs/paths.yaml`, `workflow/utils/fvc_paths.py`.
            2. **Preprocess imagery**: `workflow/phase_1_image_processing/`.
            3. **Prepare aligned labels**: `workflow/phase_2_reference_data/`.
            4. **Train / ablate / infer**: `workflow/phase_3_models/unet_site_models/`
               and `workflow/scripts/`.
            5. **Evaluate / interpret**: metrics modules and output-free source notebooks.

            Read `README.md` in this package for environment setup and data mapping.
            The consolidated source retains its original relative layout and overrides.
            It is **not** a claim that external data paths or all training runs have been
            reproduced. Imagery, reference masks and weights are not bundled.
            """),
            mo.md(f"Source commit: `{bundle['source_commit']}`; "
                  f"tracked source dirty at build: **{bundle['source_dirty']}**."),
            mo.md("### Checked dataset directories\n"
                  "Names are recorded verbatim; site1 is named `site1_SADMDD0001` "
                  "in this store (do not silently substitute SASMDD0001)."),
            mo.ui.table([{"Directory": p} for p in bundle["dataset"]["layout"]], selection=None),
            mo.ui.table(bundle["workflow_files"], selection=None, page_size=15),
        ]
    else:
        if section.value == "Model comparisons":
            _rows = [r for r in experiment_rows(bundle) if r["Archive"] == archive_picker.value]
            _blocks.extend([
                mo.callout(mo.md(
                    "**Per-fold best-validation values, not a pooled leaderboard.** "
                    "Filter Run/File before comparing. Patch dimensions in names are pixels, "
                    "not ground resolution. M1-M5 labels are not inferred from directory names."
                ), kind="warn"),
                mo.md("### Within-run fold summaries\nSample SD; no cross-run pooling. "
                      "Missing SD means only one fold was available."),
                mo.ui.table(fold_summary(_rows), selection=None, page_size=12),
                mo.md("### Original fold-level metrics"),
                mo.ui.table(_rows, selection=None, page_size=12),
            ])
        if section.value == "Spectral analysis":
            _blocks.append(mo.callout(mo.md(
                "Keep reflectance QA, class-conditioned spectra, learned attention, permutation "
                "importance and simulated proxies distinct. Check actual wavelengths, FWHM, "
                "excluded bands and continuum shoulders before interpreting absorption features. "
                "[Tetracorder reading reference]"
                "(https://friederikekoerting.info/spectral-toolkit/tetracorder/index.html): "
                "FIT/depth are not probabilities or calibrated concentrations; this app does "
                "not execute Tetracorder."
            ), kind="info"))
        if table_picker.value is not None:
            _table = bundle["dataset"]["tables"][table_picker.value]
            _blocks.extend([
                mo.md(f"### Dataset table\n`{_table['source']}`\n\n"
                      "Original columns and rows; use the filename/split context, "
                      "not the current tab, to interpret this table."),
                mo.ui.table(csv_rows(_table["csv"]), selection=None, page_size=12),
            ])
        if notebook_picker.value is not None:
            _notebook = next(n for n in bundle["notebooks"] if n["name"] == notebook_picker.value)
            _blocks.append(mo.md(f"## {_notebook['title']}\n"
                                 f"Source: `{_notebook['source']}`\n\n"
                                 "**Saved notebook evidence; not rerun.**"))
            for _cell in _notebook["cells"]:
                if topic not in _notebook["topics"] and topic not in _cell["topics"]:
                    continue
                _blocks.append(mo.md(
                    f"### {_cell['heading']}\n"
                    f"Cell **{_cell['cell']}**, execution count `{_cell['execution_count']}`."
                ))
                for _artifact in _cell["artifacts"]:
                    if _artifact["kind"] == "image":
                        _blocks.append(image_or_note(
                            mo, root / _artifact["path"],
                            f"{_notebook['name']}, cell {_cell['cell']}",
                        ))
                    elif _artifact["kind"] == "table":
                        _blocks.append(mo.ui.table(_artifact["rows"], selection=None, page_size=10))
                    elif _artifact["kind"] == "error":
                        _blocks.append(mo.callout(
                            mo.plain_text(_artifact["text"]), kind="danger"
                        ))
                    else:
                        _blocks.append(mo.plain_text(_artifact["text"]))
            if not _notebook["cells"]:
                _blocks.append(mo.md("No saved outputs; see the source-only workflow notebook."))
    mo.vstack(_blocks)
    return


if __name__ == "__main__":
    app.run()
