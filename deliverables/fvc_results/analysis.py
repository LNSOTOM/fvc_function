import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="full",
    app_title="hyperFVC | Live analysis",
    css_file="viewer.css",
)


@app.cell
async def _():
    from pathlib import Path
    import base64
    import math
    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    import analysis_core as core
    import mosaic_analysis as mosaic
    from paper import TABLES, load_paper

    root = Path(__file__).resolve().parent
    paper = await load_paper(root)
    sample_header = (
        root.parents[1] / "phase_3_models/random_forest_baseline/Data/imagery_sites"
        / "site01_trained/inputs_predictors-masks/tiles_hyperspectral_113.hdr"
    )
    return Path, TABLES, alt, base64, core, math, mo, mosaic, np, paper, pd, sample_header


@app.cell
def _(mo):
    refresh_presets = mo.ui.run_button(label="Refresh available presets")
    return (refresh_presets,)


@app.cell
def _(Path, refresh_presets):
    _ = refresh_presets.value
    preset_dir = Path.home() / ".local/share/hyperfvc/paper-tile65"
    paper_header = preset_dir / "tiles_hyperspectral_65.hdr"
    paper_model = (
        preset_dir
        / "block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx"
    )
    _files = (
        paper_header, paper_header.with_suffix(".dat"), paper_model, Path(f"{paper_model}.data"),
    )
    preset_missing = tuple(path.name for path in _files if not path.is_file())
    preset_available = not preset_missing
    preset_incomplete = preset_dir.exists() and not preset_available
    _mosaic_dir = Path.home() / ".local/share/hyperfvc/orthomosaics"
    scene_headers = {
        "site1": _mosaic_dir / "site1/SASMDD0001_FX10_FX17_215_trim_ortho_refl.hdr",
        "site2": (_mosaic_dir / "site2"
                  / "SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm_scanline_repaired.hdr"),
    }
    scene_missing = {
        key: tuple(path.name for path in (
            header, header.with_suffix(".dat"), paper_model, Path(f"{paper_model}.data"),
        ) if not path.is_file())
        for key, header in scene_headers.items()
    }
    scene_available = {key: not missing for key, missing in scene_missing.items()}
    scene_incomplete = {
        key: missing for key, missing in scene_missing.items()
        if missing and scene_headers[key].parent.exists()
    }
    return (
        paper_header, paper_model, preset_available, preset_dir, preset_incomplete,
        preset_missing, scene_available, scene_headers, scene_incomplete,
    )


@app.cell
def _(mo, preset_available, scene_available):
    _presets = {}
    if preset_available:
        _presets["Paper tile 65 + M5 (152 → 304 px)"] = "paper"
    if scene_available["site1"]:
        _presets["Site 1 whole orthomosaic + M5"] = "site1"
    if scene_available["site2"]:
        _presets["Site 2 repaired whole orthomosaic + M5"] = "site2"
    _presets["Custom (path or upload)"] = "custom"
    analysis_preset = mo.ui.dropdown(_presets, value=next(iter(_presets)), label="Tile and model")
    return (analysis_preset,)


@app.cell
def _(analysis_preset, mo, paper_header, paper_model, sample_header, scene_headers):
    source = mo.ui.radio(["Path", "Upload"], value="Path", inline=True)
    analysis_scope = mo.ui.radio(
        ["Tile", "Whole orthomosaic"],
        value="Whole orthomosaic" if analysis_preset.value in scene_headers else "Tile",
        inline=True,
    )
    _header = (scene_headers[analysis_preset.value] if analysis_preset.value in scene_headers
               else paper_header if analysis_preset.value == "paper"
               else sample_header if sample_header.is_file() else None)
    hdr_path = mo.ui.text(
        value=str(_header) if _header else "",
        placeholder="/path/to/scene.hdr", full_width=True,
    )
    hdr_upload = mo.ui.file(filetypes=[".hdr", ".txt"], label="ENVI header")
    dat_upload = mo.ui.file(
        filetypes=[".dat", ".bin", ".img", ".raw"], label="ENVI data", max_size=2_000_000_000,
    )
    onnx_path = mo.ui.text(
        value=str(paper_model) if analysis_preset.value != "custom" else "",
        placeholder="/path/to/model.onnx (optional)", full_width=True,
    )
    onnx_upload = mo.ui.file(filetypes=[".onnx"], label="ONNX model", max_size=2_000_000_000)
    run_model = mo.ui.run_button(label="▶ Run ONNX inference")
    opacity = mo.ui.slider(0, 100, value=60, label="Prediction opacity (%)")
    pv_min = mo.ui.slider(-0.2, 0.9, step=0.01, value=0.3, label="PV: NDVI ≥")
    npv_min = mo.ui.slider(-0.5, 0.5, step=0.01, value=-0.05, label="NPV vs BE: NDII ≥")
    return (analysis_scope, dat_upload, hdr_path, hdr_upload, npv_min, onnx_path, onnx_upload,
            opacity, pv_min, run_model, source)


@app.cell
def _(analysis_preset, mo):
    inference_patch_size = mo.ui.number(
        start=0, stop=4096, step=1, value=152 if analysis_preset.value != "custom" else 0,
        label="Patch size (px; 0 = automatic)",
    )
    inference_overlap = mo.ui.number(
        start=0, stop=4095, step=1, value=76 if analysis_preset.value != "custom" else 0,
        label="Patch overlap (px)",
    )
    return inference_overlap, inference_patch_size


@app.cell
def _(mo, mosaic):
    mosaic_job = mosaic.MosaicJob()
    mosaic_get_state, mosaic_set_state = mo.state(mosaic_job.snapshot())
    mosaic_refresh = mo.ui.refresh(options=[2, 5, 10], default_interval=5, label="Progress refresh")
    mosaic_context = mo.ui.number(start=1, stop=8192, step=1, value=304, label="Context size (px)")
    return mosaic_context, mosaic_get_state, mosaic_job, mosaic_refresh, mosaic_set_state


@app.cell
def _(Path, hdr_path, mo):
    _name = Path(hdr_path.value.strip()).stem if hdr_path.value.strip() else "orthomosaic"
    mosaic_output = mo.ui.text(
        value=str(Path.home() / ".local/share/hyperfvc/results" / f"{_name}_onnx_fvc.tif"),
        label="Output GeoTIFF", full_width=True,
    )
    return (mosaic_output,)


@app.cell
def _(
    Path, hdr_path, inference_overlap, inference_patch_size, mo, mosaic_context, mosaic_job,
    mosaic_output, onnx_path, source,
):
    def _start_mosaic(_):
        try:
            if source.value != "Path":
                raise ValueError("Whole orthomosaics require Path mode, not uploads.")
            if not all(text.value.strip() for text in (hdr_path, onnx_path, mosaic_output)):
                raise ValueError("Provide the ENVI header, ONNX model, and output paths.")
            _numbers = (inference_patch_size.value, inference_overlap.value, mosaic_context.value)
            if any(value is None or not float(value).is_integer() for value in _numbers):
                raise ValueError("Patch size, overlap, and context size must be whole numbers.")
            _patch, _overlap, _context = (int(value) for value in _numbers)
            mosaic_job.start(
                Path(hdr_path.value.strip()), Path(onnx_path.value.strip()),
                Path(mosaic_output.value.strip()), _patch, _overlap, _context,
            )
            return "Started whole-orthomosaic ONNX inference."
        except (OSError, ValueError, RuntimeError) as _error:
            return f"Cannot start inference: {_error}"

    def _cancel_mosaic(_):
        return "Cancellation requested." if mosaic_job.cancel() else "No inference job is running."

    mosaic_run = mo.ui.button(on_click=_start_mosaic, label="▶ Run whole orthomosaic")
    mosaic_cancel = mo.ui.button(on_click=_cancel_mosaic, label="Cancel inference", kind="warn")
    return mosaic_cancel, mosaic_run


@app.cell
def _(mosaic_cancel, mosaic_get_state, mosaic_job, mosaic_refresh, mosaic_run, mosaic_set_state):
    _ = mosaic_refresh.value, mosaic_run.value, mosaic_cancel.value
    _current, _previous = mosaic_job.snapshot(), mosaic_get_state()
    _keys = ("state", "key", "completed", "total", "error")
    if any(_current[key] != _previous[key] for key in _keys):
        mosaic_set_state(_current)
    return


@app.cell
def _(mo, mosaic_cancel, mosaic_get_state, mosaic_run):
    mosaic_snapshot = mosaic_get_state()
    _state = mosaic_snapshot["state"]
    _status = {
        "idle": "Ready to run the selected whole orthomosaic.",
        "running": "Running",
        "cancelling": "Cancelling",
        "completed": "Completed",
        "cancelled": "Cancelled; no partial GeoTIFF was published.",
        "failed": f"Failed: {mosaic_snapshot['error']}",
    }[_state]
    if _state in {"running", "cancelling", "completed"}:
        _status += f": {mosaic_snapshot['completed']}/{mosaic_snapshot['total'] or '?'} context windows."
    _messages = [str(value) for value in (mosaic_run.value, mosaic_cancel.value) if value]
    mosaic_status = mo.callout(
        mo.md("**Whole-scene ONNX:** " + _status + ("  \n" + "  \n".join(_messages) if _messages else "")),
        kind="danger" if _state == "failed" or any(message.startswith("Cannot") for message in _messages)
        else "success" if _state == "completed" else "info",
    )
    return mosaic_snapshot, mosaic_status


@app.cell
def _(
    analysis_preset, analysis_scope, dat_upload, hdr_path, hdr_upload, inference_overlap,
    inference_patch_size, mo, mosaic_cancel, mosaic_context, mosaic_output, mosaic_refresh,
    mosaic_run, mosaic_status, npv_min, onnx_path, onnx_upload, opacity, preset_dir,
    preset_incomplete, preset_missing, pv_min, refresh_presets, run_model, scene_incomplete, source,
):
    _inputs = (
        [mo.md("ENVI header path (data file found alongside)"), hdr_path]
        if source.value == "Path" else [hdr_upload, dat_upload]
    )
    _model = (
        [onnx_path] if source.value == "Path" else [onnx_upload]
    )
    _preset_warning = (
        [mo.callout(mo.md(
            f"Paper preset is incomplete in `{preset_dir}`. Missing: {', '.join(preset_missing)}"
        ), kind="warn")] if preset_incomplete else []
    )
    _preset_warning += [
        mo.callout(mo.md(f"{key} orthomosaic preset is incomplete. Missing: {', '.join(missing)}"),
                   kind="warn")
        for key, missing in scene_incomplete.items()
    ]
    _inference = (
        [mosaic_context, mosaic_output, mosaic_run, mosaic_cancel, mosaic_refresh, mosaic_status]
        if analysis_scope.value == "Whole orthomosaic" else [run_model, pv_min, npv_min]
    )
    mo.sidebar([
        mo.Html('<div class="fvc-brand">🛰️ hyperFVC live</div>'),
        mo.Html('<p class="fvc-side-title">Preset</p>'), analysis_preset, refresh_presets, *_preset_warning,
        mo.Html('<p class="fvc-note">Site presets are local copies from I:, not live-synchronised.</p>'),
        mo.Html('<p class="fvc-side-title">Analysis extent</p>'), analysis_scope,
        mo.Html('<p class="fvc-side-title">ENVI source</p>'), source, *_inputs,
        mo.Html('<p class="fvc-side-title">Inference</p>'), *_model,
        inference_patch_size, inference_overlap, *_inference,
        mo.Html('<p class="fvc-note">For ONNX external weights, use Path and keep '
                'the <code>.onnx.data</code> file next to the model.</p>'),
        mo.Html('<p class="fvc-note">For tiles without a model, an index-threshold '
                'heuristic is shown. It is <b>not</b> the paper CNN.</p>'),
        opacity,
        mo.Html("""
        <p class="fvc-side-title">Classes</p>
        <div class="fvc-legend">
          <div><i style="background:#e346ee"></i><span><b>PV</b></span></div>
          <div><i style="background:#6332ea"></i><span><b>NPV</b></span></div>
          <div><i style="background:#dae22f"></i><span><b>BE</b></span></div>
        </div>"""),
    ])
    return


@app.cell
def _(Path, analysis_scope, core, dat_upload, hdr_path, hdr_upload, math, mo, mosaic, source):
    cube = header = None
    source_shape = None
    tile_name = "No tile loaded"
    _load_error = None

    def _check_tile_size(_text):
        _header = core.parse_envi_header(_text)
        _values = math.prod(int(_header[key]) for key in ("bands", "lines", "samples"))
        if _values * 4 > 1024**3:
            raise ValueError("This input is too large for tile mode. Select Whole orthomosaic.")

    try:
        if analysis_scope.value == "Whole orthomosaic" and source.value != "Path":
            raise ValueError("Whole orthomosaics require Path mode; uploads are for smaller tiles.")
        if source.value == "Path" and hdr_path.value.strip():
            _hdr = Path(hdr_path.value.strip()).expanduser()
            if analysis_scope.value == "Whole orthomosaic":
                cube, header, source_shape = mosaic.read_mosaic_preview(_hdr)
            else:
                _text = _hdr.read_text(errors="replace")
                _check_tile_size(_text)
                cube, header = core.read_envi(_text, core.find_data_path(_hdr))
                source_shape = cube.shape
            tile_name = _hdr.name
        elif source.value == "Upload" and hdr_upload.value and dat_upload.value:
            _text = hdr_upload.contents().decode("utf-8", "replace")
            _check_tile_size(_text)
            cube, header = core.read_envi(_text, dat_upload.contents())
            source_shape = cube.shape
            tile_name = hdr_upload.name()
    except (OSError, ValueError) as _error:
        _load_error = str(_error)
    mo.stop(cube is None, mo.callout(mo.md(
        f"**Could not load ENVI input:** {_load_error}" if _load_error else
        "**Load ENVI data** from the sidebar (header path, or upload `.hdr` + `.dat`)."
    ), kind="danger" if _load_error else "info"))
    wl = core.wavelengths(header)
    valid = core.valid_mask(cube, header)
    return cube, header, source_shape, tile_name, valid, wl


@app.cell
def _(core, header, mo, wl):
    # ENVI "default bands" are 1-based.
    _defaults = [int(b) - 1 for b in header.get("default bands", [])][:3]
    _defaults = _defaults if len(_defaults) == 3 else [
        core.nearest_band(wl, t) for t in (650, 550, 470)
    ]
    _lo, _hi = float(wl.min()), float(wl.max())
    rgb_r = mo.ui.slider(_lo, _hi, value=float(wl[_defaults[0]]), step=1, label="R (nm)")
    rgb_g = mo.ui.slider(_lo, _hi, value=float(wl[_defaults[1]]), step=1, label="G (nm)")
    rgb_b = mo.ui.slider(_lo, _hi, value=float(wl[_defaults[2]]), step=1, label="B (nm)")
    index_pick = mo.ui.dropdown(list(core.PAPER_INDICES), value="kNDVI", label="Results index")
    return index_pick, rgb_b, rgb_g, rgb_r


@app.cell
def _(core, cube, index_pick, rgb_b, rgb_g, rgb_r, valid, wl):
    rgb_bands = tuple(core.nearest_band(wl, s.value) for s in (rgb_r, rgb_g, rgb_b))
    rgb = core.rgb_composite(cube, rgb_bands)
    index_bands, index_formula, index_note = core.PAPER_INDICES[index_pick.value]
    index_map = core.paper_spectral_index(cube, wl, index_pick.value)
    index_map[~valid] = float("nan")
    ndvi = core.normalized_difference(cube, wl, 800, 670)
    ndii = core.normalized_difference(cube, wl, 860, 1600)
    return index_bands, index_formula, index_map, index_note, ndii, ndvi, rgb, rgb_bands


@app.cell
def _(Path, analysis_preset, analysis_scope, onnx_path, onnx_upload, run_model, source):
    session = None
    model_status = "Index heuristic (no model)"
    _has_model = bool(onnx_path.value.strip()) if source.value == "Path" else bool(onnx_upload.value)
    _run_requested = run_model.value or analysis_preset.value != "custom"
    if analysis_scope.value == "Whole orthomosaic":
        model_status = "Whole-scene ONNX runs from the sidebar"
    elif _run_requested and _has_model:
        try:
            import onnxruntime as _ort

            _src = (str(Path(onnx_path.value.strip()).expanduser())
                    if source.value == "Path" else onnx_upload.contents())
            session = _ort.InferenceSession(_src, providers=["CPUExecutionProvider"])
            model_status = "ONNX: " + (Path(onnx_path.value).name if source.value == "Path"
                                       else onnx_upload.name())
        except ImportError:
            model_status = "onnxruntime not installed (see requirements-analysis.txt)"
        except Exception as _error:  # onnxruntime raises its own exception types
            model_status = f"ONNX load failed: {_error}"
    elif _run_requested:
        model_status = "Provide an .onnx model first"
    return model_status, session


@app.cell
def _(
    analysis_scope, core, cube, inference_overlap, inference_patch_size, model_status, ndii,
    ndvi, npv_min, pv_min, session, valid,
):
    tile_classes = None
    tile_classes_source = model_status
    tile_fractions = None
    if analysis_scope.value == "Tile" and session is not None:
        try:
            _patch = inference_patch_size.value
            _overlap = inference_overlap.value
            if _patch is None or _overlap is None:
                raise ValueError("Enter both patch size and overlap.")
            if not float(_patch).is_integer() or not float(_overlap).is_integer():
                raise ValueError("Patch size and overlap must be whole numbers.")
            _patch, _overlap = int(_patch), int(_overlap)
            tile_classes = core.onnx_predict(session, cube, patch_size=_patch or None, overlap=_overlap)
            tile_classes[~valid] = -1
            if _patch:
                tile_classes_source += f" · {_patch}px patches"
            if _overlap:
                tile_classes_source += f" · {_overlap}px overlap"
        except Exception as _error:
            tile_classes_source = f"ONNX inference failed ({_error}); showing heuristic"
            tile_classes = core.rule_classes(ndvi, ndii, pv_min.value, npv_min.value, valid)
    elif analysis_scope.value == "Tile":
        tile_classes = core.rule_classes(ndvi, ndii, pv_min.value, npv_min.value, valid)
    if tile_classes is not None:
        tile_fractions = core.class_fractions(tile_classes)
    return tile_classes, tile_classes_source, tile_fractions


@app.cell
def _(
    Path, analysis_scope, cube, hdr_path, inference_overlap, inference_patch_size, mosaic,
    mosaic_context, mosaic_output, mosaic_snapshot, onnx_path, source_shape,
):
    mosaic_classes = mosaic_counts = None
    mosaic_classes_source = "No full-scene ONNX prediction yet"
    if analysis_scope.value == "Whole orthomosaic":
        try:
            _values = (inference_patch_size.value, inference_overlap.value, mosaic_context.value)
            if any(value is None or not float(value).is_integer() for value in _values):
                raise ValueError("Patch size, overlap, and context size must be whole numbers.")
            if not all(text.value.strip() for text in (hdr_path, onnx_path, mosaic_output)):
                raise ValueError("Provide the ENVI header, ONNX model, and output paths.")
            _patch, _overlap, _context = (int(value) for value in _values)
            _key = mosaic.request_key(
                hdr_path.value.strip(), onnx_path.value.strip(), mosaic_output.value.strip(),
                _patch, _overlap, _context,
            )
            if mosaic_snapshot["key"] == _key and mosaic_snapshot["state"] != "idle":
                mosaic_classes = mosaic_snapshot["preview"]
                mosaic_counts = mosaic_snapshot["counts"]
                _state = mosaic_snapshot["state"]
                if _state in {"running", "cancelling", "completed"}:
                    mosaic_classes_source = (
                        f"ONNX: whole orthomosaic · {_state} "
                        f"({mosaic_snapshot['completed']}/{mosaic_snapshot['total'] or '?'} contexts)"
                    )
                else:
                    mosaic_classes_source = f"Whole-scene ONNX {_state}: {mosaic_snapshot['error']} (partial preview only)"
            elif Path(mosaic_output.value.strip()).expanduser().is_file():
                mosaic_classes, mosaic_counts = mosaic.read_mosaic_result(
                    Path(mosaic_output.value.strip()).expanduser(), _key, source_shape, cube.shape[1:],
                )
                mosaic_classes_source = "ONNX: whole orthomosaic · saved result"
        except (OSError, TypeError, ValueError) as _error:
            mosaic_classes_source = f"Whole-scene result unavailable: {_error}"
    return mosaic_classes, mosaic_classes_source, mosaic_counts


@app.cell
def _(
    analysis_scope, core, cube, mosaic_classes, mosaic_classes_source, mosaic_counts, np,
    tile_classes, tile_classes_source, tile_fractions,
):
    if analysis_scope.value == "Tile":
        classes, classes_source, fractions = tile_classes, tile_classes_source, tile_fractions
    else:
        classes = mosaic_classes if mosaic_classes is not None else np.full(cube.shape[1:], -1, dtype=np.int8)
        classes_source = mosaic_classes_source
        _total = sum(mosaic_counts.values()) if mosaic_counts else 0
        fractions = ({name: mosaic_counts[name] / _total for name in core.CLASS_NAMES} if _total else None)
    return classes, classes_source, fractions


@app.cell
def _(mo):
    # Persistent tab bar: content is rendered below so its selection survives reruns.
    view_tabs = mo.ui.tabs({
        "🗺️ Viewer": "", "🌈 Wavelengths & indices": "", "📈 Spectra": "", "📊 Paper tables": "",
    })
    return (view_tabs,)


@app.cell
def _(alt, analysis_scope, math, mo, np, pd, rgb, valid):
    _h, _w = valid.shape
    _step = max(1, math.ceil(math.sqrt(_h * _w / 4500)))
    _ys, _xs = [a.ravel() for a in np.mgrid[0:_h:_step, 0:_w:_step]]
    _keep = valid[_ys, _xs]
    _pix = rgb[_ys[_keep], _xs[_keep]]
    _frame = pd.DataFrame({
        "x": _xs[_keep], "y": _ys[_keep],
        "colour": ["#%02x%02x%02x" % tuple(p) for p in _pix],
    })
    _brush = alt.selection_interval(encodings=["x", "y"])
    pixel_map = mo.ui.altair_chart(
        alt.Chart(_frame).mark_square(size=(380 * _step / _w) ** 2).encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[0, _w]),
                    title="preview column" if analysis_scope.value == "Whole orthomosaic" else "column (px)"),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[_h, 0]),
                    title="preview row" if analysis_scope.value == "Whole orthomosaic" else "row (px)"),
            color=alt.Color("colour:N", scale=None),
            tooltip=["x", "y"],
        ).add_params(_brush).properties(width=380, height=380 * _h / _w,
                                        title="Drag to select pixels"),
    )
    return (pixel_map,)


@app.cell
def _(TABLES, mo):
    table_pick = mo.ui.dropdown(
        {f"{key} ({TABLES[key][0]})": key for key in TABLES},
        value=f"ablation ({TABLES['ablation'][0]})", label="Paper table",
    )
    return (table_pick,)


@app.cell
def _(core, mo, paper, table_pick):
    _rows = paper["tables"][table_pick.value]
    _numeric = {c for r in _rows for c, v in r.items() if core.parse_metric(v)[0] is not None}
    table_labels = [c for c in _rows[0] if c not in _numeric]
    _metrics = [c for c in _rows[0] if c in _numeric]
    metric_pick = mo.ui.multiselect(_metrics, value=_metrics[: min(4, len(_metrics))],
                                    label="Metrics")
    return metric_pick, table_labels


@app.cell
def _(
    alt, analysis_preset, analysis_scope, base64, classes, classes_source, core, cube, fractions,
    index_bands, index_formula, index_map, index_note, index_pick, metric_pick, mo, mosaic_counts,
    np, opacity, paper, pd, pixel_map, rgb, rgb_bands, source_shape, table_labels, table_pick,
    tile_name, view_tabs, wl, rgb_r, rgb_g, rgb_b,
):
    _tab = view_tabs.value
    _overlay = core.blend(rgb, core.class_rgb(classes), opacity.value / 100)
    _overlay[classes < 0] = rgb[classes < 0]
    _fraction_text = (
        f"{fractions['PV']:.2%} / {fractions['NPV']:.2%} / {fractions['BE']:.2%}"
        if fractions is not None else "Not yet predicted"
    )
    if fractions is None:
        _fraction_note = "No classified pixels yet"
    else:
        _count = (
            sum(mosaic_counts.values()) if analysis_scope.value == "Whole orthomosaic"
            and mosaic_counts is not None else int((classes >= 0).sum())
        )
        _fraction_note = f"{_count:,} classified pixels"
        if analysis_scope.value == "Whole orthomosaic" and (
            "· running (" in classes_source or "· cancelling (" in classes_source
        ):
            _fraction_note += " · processed so far"
        elif "partial preview only" in classes_source:
            _fraction_note += " · incomplete"
    _cards = mo.Html(f"""
    <div class="fvc-metrics">
      <div><span>ENVI input</span><strong style="font-size:1rem">{tile_name}</strong></div>
      <div><span>Shape (bands × rows × cols)</span><strong>{' × '.join(map(str, source_shape))}</strong></div>
      <div><span>Wavelengths</span><strong>{wl.min():.0f}–{wl.max():.0f} nm</strong></div>
      <div><span>Classified pixel share · PV / NPV / BE</span>
      <strong>{_fraction_text}</strong><span>{_fraction_note}</span></div>
    </div>""")

    def _img(array, title):
        _png = core.png_bytes(array)
        _image = (
            mo.Html(f'<img src="data:image/png;base64,{base64.b64encode(_png).decode("ascii")}" '
                    'width="380" alt="Analysis preview">')
            if analysis_scope.value == "Whole orthomosaic" else mo.image(_png, width=380)
        )
        return mo.vstack([mo.md(f"**{title}**"), _image])

    if _tab.endswith("Viewer"):
        _interpretation = (
            "**Whole orthomosaic:** the map is a downsampled overview; class fractions cover "
            "processed valid pixels. The GeoTIFF is full resolution. Pixels with a missing band "
            "are nodata. Overlapping patches vote within each context window; adjacent contexts "
            "do not overlap. Class shares are not accuracy, F1 or ground truth."
            if analysis_scope.value == "Whole orthomosaic" else
            (
                "**Interpretation:** class shares describe predicted pixels, not accuracy, F1 "
                "or ground truth. This map shows ONNX model predictions. "
                "The heuristic thresholds do not affect this map. "
                if classes_source.startswith("ONNX:")
                else "**Interpretation:** the fallback heuristic labels PV by NDVI and "
                     "splits NPV/BE by NDII; tune the sidebar thresholds to adjust it. "
            )
            + "For ONNX predictions, configure patch size and overlap to match the model; "
              "overlapping predictions use a majority vote. Inputs use the int16 scaling "
              "in `inference_FVCmapping.py`."
        )
        _mask_warning = (
            [mo.callout(mo.md(
                "**Different NoData handling:** Whole-orthomosaic mode excludes and zeroes "
                "pixels with a missing band. The paper tile mode includes pixels with only "
                "some missing bands. Select **Tile** under Analysis extent to reproduce the "
                "paper tile counts."
            ), kind="warn")]
            if analysis_preset.value == "paper" and analysis_scope.value == "Whole orthomosaic"
            else []
        )
        _body = mo.vstack([
            _cards, *_mask_warning,
            mo.hstack([
                _img(rgb, f"Spectral preview — bands {', '.join(f'{wl[b]:.0f}' for b in rgb_bands)} nm"),
                _img(_overlay, f"FVC prediction — {classes_source}"),
            ], justify="start", wrap=True),
            mo.callout(mo.md(_interpretation), kind="info"),
        ])
    elif _tab.startswith("🌈"):
        _bands = pd.DataFrame({"wavelength (nm)": wl,
                               "median": np.nanmedian(cube.reshape(cube.shape[0], -1), axis=1)})
        _rules = pd.DataFrame({
            "wavelength (nm)": list(index_bands),
            "band": [f"R{band}" for band in index_bands],
        })
        _chart = (alt.Chart(_bands).mark_line().encode(x="wavelength (nm):Q", y="median:Q")
                  + alt.Chart(_rules).mark_rule(color="red", strokeDash=[4, 3]).encode(
                      x="wavelength (nm):Q", tooltip=["band", "wavelength (nm)"])
                  ).properties(width=520, height=260, title="Tile median spectrum and index bands")
        _finite = index_map[np.isfinite(index_map)]
        _lo, _hi = (np.percentile(_finite, [2, 98]) if _finite.size else (-1, 1))
        _body = mo.vstack([
            mo.hstack([rgb_r, rgb_g, rgb_b], justify="start", wrap=True),
            index_pick,
            mo.md(f"**{index_pick.value}** = {index_formula} — {index_note} "
                  f"Colour range {_lo:.2f} to {_hi:.2f} (2–98th percentile)."),
            mo.hstack([_img(rgb, "RGB"), _img(core.colorize(index_map, _lo, _hi), index_pick.value)],
                      justify="start", wrap=True),
            mo.ui.altair_chart(_chart),
        ])
    elif _tab.startswith("📈"):
        _sel = pixel_map.value
        _records = []
        if _sel is not None and len(_sel):
            _spec = cube[:, _sel["y"].to_numpy(), _sel["x"].to_numpy()]
            _records.append(pd.DataFrame({"wavelength": wl, "reflectance": _spec.mean(1),
                                          "sd": _spec.std(1), "group": f"Selection (n={len(_sel)})"}))
        for _i, _name in enumerate(core.CLASS_NAMES):
            _m = classes == _i
            if _m.any():
                _records.append(pd.DataFrame({"wavelength": wl, "reflectance": cube[:, _m].mean(1),
                                              "sd": cube[:, _m].std(1), "group": f"{_name} (predicted)"}))
        _df = pd.concat(_records) if _records else pd.DataFrame(
            columns=["wavelength", "reflectance", "sd", "group"])
        _domain = [g for g in _df["group"].unique()]
        _palette = [core.CLASS_COLORS.get(g.split(" ")[0], "#111111") for g in _domain]
        _base = alt.Chart(_df).encode(
            x=alt.X("wavelength:Q", title="wavelength (nm)"),
            color=alt.Color("group:N", scale=alt.Scale(domain=_domain, range=_palette)),
        )
        _spectra = (_base.mark_area(opacity=0.15).encode(y="lo:Q", y2="hi:Q").transform_calculate(
            lo="datum.reflectance - datum.sd", hi="datum.reflectance + datum.sd")
            + _base.mark_line().encode(y=alt.Y("reflectance:Q", title="mean value (± SD)"),
                                       tooltip=["group", "wavelength", "reflectance"])
        ).properties(width=560, height=380, title="Mean spectra")
        _body = mo.vstack([
            mo.md("Drag a box on the map to compare a pixel selection with the mean spectrum "
                  "of each predicted class. Whole-orthomosaic spectra use the downsampled preview. "
                  "Values are in the input's stored units."),
            mo.hstack([pixel_map, mo.ui.altair_chart(_spectra)], justify="start", wrap=True),
        ])
    else:
        _long = pd.DataFrame(core.table_long(paper["tables"][table_pick.value], table_labels))
        _long = _long[_long["metric"].isin(metric_pick.value)]
        if _long.empty:
            _chart_view = mo.md("_Select at least one numeric metric._")
        else:
            _long["lo"] = _long["value"] - _long["sd"].fillna(0)
            _long["hi"] = _long["value"] + _long["sd"].fillna(0)
            _enc = dict(x=alt.X("metric:N", title=None), xOffset="label:N")
            _chart_view = mo.ui.altair_chart(
                (alt.Chart(_long).mark_bar().encode(
                    **_enc, y=alt.Y("value:Q"), color=alt.Color("label:N", title=" | ".join(table_labels)),
                    tooltip=["label", "metric", "value", "sd"])
                 + alt.Chart(_long).mark_errorbar().encode(**_enc, y="lo:Q", y2="hi:Q")
                ).properties(width=max(420, 110 * len(metric_pick.value)), height=340)
            )
        _body = mo.vstack([
            mo.hstack([table_pick, metric_pick], justify="start", wrap=True),
            _chart_view,
            mo.md("Values are parsed from the captured TeX tables; ± bars appear where the paper "
                  "reports a standard deviation. Change-from-M1 annotations are dropped."),
            mo.ui.table(paper["tables"][table_pick.value], selection=None),
        ])
    mo.vstack([
        mo.Html(f"""
        <header class="fvc-topbar">
          <div><p class="fvc-eyebrow">Live analysis · runs on your machine</p>
          <h1>hyperFVC</h1><p>Load an ENVI tile, explore wavelengths, spectra and FVC predictions.</p></div>
          <div class="fvc-chips"><span class="fvc-chip">{tile_name}</span>
          <span class="fvc-chip">{classes_source}</span>
          <span class="fvc-chip">Paper viewer: <code>marimo run app.py</code></span></div>
        </header>"""),
        view_tabs, _body,
    ])
    return


if __name__ == "__main__":
    app.run()
