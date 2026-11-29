import hashlib
import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from results import csv_rows, experiment_rows, fold_summary, load_bundle, table_rows, table_topics
from paper import FIGURES, TABLES, digest, load_paper, paper_table
from paper_sections import METHODS, RESULTS, REVIEWED_TEX_SHA256
from reuse import MODULES, TOPIC_MODULES, checkpoint_families, load_reuse, module_ids, source_bytes
from reuse_guides import example_code, visual_example
from io_compat import snapshot_bytes, source_root


class ResultTests(unittest.TestCase):
    def test_html_is_text_only_and_keeps_index(self):
        rows = table_rows(
            "<table><tr><th></th><th>F1</th></tr>"
            "<tr><th>NPV</th><td><b>0.71</b></td></tr></table>"
        )
        self.assertEqual(rows, [{"index [1]": "NPV", "F1 [2]": "0.71"}])

    def test_missing_table_is_explicit(self):
        with self.assertRaises(ValueError):
            table_rows("<div>not a table</div>")

    def test_csv_quotes(self):
        self.assertEqual(csv_rows('run,value\n"a,b",0.7\n'), [{"run": "a,b", "value": "0.7"}])

    def test_missing_bundle_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_bundle(Path(directory))

    def test_fold_summary_separates_protocols(self):
        rows = [
            {"Run": "MICA_s152", "Archive": archive, "OA": value,
             "mIoU": value, "F1_NPV": value, "IoU_NPV": value}
            for archive, value in [("current", 0.6), ("current", 0.8), ("before", 0.1)]
        ]
        summary = fold_summary(rows)
        self.assertAlmostEqual(summary[0]["F1_NPV"], 0.7)
        self.assertEqual(summary[0]["Folds"], 2)
        self.assertIsNone(summary[1]["F1_NPV SD"])

    def test_external_table_discovery(self):
        self.assertIn("External validation", table_topics("rf/zero_shot_site13/summary.csv"))

    def test_real_bundle_and_assets(self):
        root = Path(__file__).resolve().parent
        bundle = load_bundle(root)
        self.assertEqual(len(bundle["notebooks"]), 15)
        self.assertTrue(experiment_rows(bundle))
        for notebook in bundle["notebooks"]:
            self.assertTrue((source_root(root) / notebook["source"]).is_file())
            for cell in notebook["cells"]:
                self.assertGreater(cell["cell"], 0)
                for artifact in cell["artifacts"]:
                    if artifact["kind"] == "image" and (root / artifact["path"]).is_file():
                        image = (root / artifact["path"]).read_bytes()
                        self.assertEqual(hashlib.sha256(image).hexdigest(), artifact["sha256"])
        sources = source_root(root)
        for record in bundle["workflow_files"]:
            path = sources / record["path"]
            # A workflow/ copy holds snapshot bytes; the repository holds the originals.
            data = path.read_bytes() if (root / "workflow").is_dir() else snapshot_bytes(path.read_bytes(), Path(record["path"]))
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["snapshot_sha256"])

    @unittest.skipUnless(importlib.util.find_spec("marimo"), "viewer environment required")
    def test_archived_marimo_sections_execute(self):
        from archive_app import app

        for section in (
            "Overview", "Model comparisons", "External validation",
            "Spatial scale & patches", "Augmentation", "Spectral analysis", "Reproduce",
        ):
            with self.subTest(section=section):
                outputs, definitions = app.run(defs={"section": SimpleNamespace(value=section)})
                self.assertTrue(outputs)
                self.assertEqual(definitions["section"].value, section)

    def test_paper_tables_and_figures(self):
        root = Path(__file__).resolve().parent
        paper = load_paper(root)
        manifest = paper["manifest"]
        self.assertEqual(manifest["tex_sha256"], REVIEWED_TEX_SHA256)
        pdf = root / "paper/elsarticle-template-harv.pdf"   # not in the public repository
        if pdf.is_file():
            self.assertEqual(digest(pdf), manifest["pdf_sha256"])
        self.assertEqual(set(manifest["figures"]), set(FIGURES))
        for figure in manifest["figures"].values():
            if (root / "paper" / figure["path"]).is_file():
                self.assertEqual(digest(root / "paper" / figure["path"]), figure["sha256"])
        self.assertEqual(set(paper["tables"]), set(TABLES))
        self.assertEqual([len(paper["tables"][key]) for key in TABLES], [5, 6, 3, 7, 4, 3, 3])
        self.assertEqual(paper["tables"]["ablation"][4]["NPV F1 (change from M1)"], "0.496 (+0.148)")
        self.assertEqual(paper["tables"]["baselines"][-1]["NPV F1"], "0.461")
        self.assertEqual(paper["tables"]["resolution"][0]["NPV F1"], "0.725")
        self.assertEqual(paper["tables"]["transfer"][1]["NPV F1"], "0.118")
        self.assertEqual(paper["tables"]["deployment"][1]["Agreement (%)"], "99.96")
        self.assertEqual(paper["tables"]["weights_validation"][1]["NPV F1"], "0.466 ± 0.055")
        self.assertEqual(paper["tables"]["weights_test"][1]["NPV F1"], "0.442 ± 0.104")
        for sections in (METHODS, RESULTS):
            for content in sections.values():
                for key, _ in content.get("tables", []):
                    self.assertIn(key, TABLES)
                for key, _ in content["figures"]:
                    self.assertIn(key, FIGURES)

    def test_missing_png_shows_regeneration_note(self):
        import marimo as mo
        from paper import image_or_note

        note = image_or_note(mo, Path("/nonexistent/figure.png"), "missing")
        self.assertIn("not committed", note.text)

    def test_missing_paper_table_is_explicit(self):
        with self.assertRaises(ValueError):
            paper_table("not a paper", "ablation")

    def test_notebook_style_guides_and_saved_visuals(self):
        root = Path(__file__).resolve().parent
        manifest = load_reuse(root)
        paper = load_paper(root)
        for key in MODULES:
            language, code, note = example_code(root, key)
            self.assertTrue(code)
            self.assertTrue(note)
            if language == "python":
                ast.parse(code)
            visual = visual_example(manifest, paper, key)
            if visual:
                self.assertTrue("not" in visual["caption"].lower())
        for visual in manifest["examples"].values():
            if (root / visual["path"]).is_file():
                self.assertEqual(digest(root / visual["path"]), visual["sha256"])
        self.assertIn("--model-dir", example_code(root, "rf_zero")[1])
        self.assertIn("--split-root", example_code(root, "rf_train")[1])
        self.assertEqual(manifest["examples"]["rf"]["cell"], 12)

    def test_reuse_covers_every_topic_and_source(self):
        root = Path(__file__).resolve().parent
        manifest = load_reuse(root)
        used = set()
        for section, topics in (("Methods", METHODS), ("Results", RESULTS)):
            self.assertEqual(set(TOPIC_MODULES[section]), set(topics))
            for topic in topics:
                ids = module_ids(section, topic)
                self.assertTrue(ids)
                used.update(ids)
                for key in ids:
                    self.assertIn(key, MODULES)
                    self.assertTrue(source_bytes(root, manifest, key))
        self.assertEqual(used, set(MODULES))
        self.assertEqual(set(module_ids("Overview", None)), set(MODULES))
        self.assertEqual(set(module_ids("Reproduce", None)), set(MODULES))
        self.assertEqual(checkpoint_families(("rf_train",)), {"Random Forest"})
        self.assertEqual(checkpoint_families(("labels",)), set())
        local = [c for c in manifest["checkpoints"] if c["origin"].startswith("Original repository")]
        self.assertEqual(len(local), 1)
        self.assertEqual(
            {f["name"] for f in local[0]["files"]},
            {f"random_forest_fold_{fold}.joblib" for fold in range(3)},
        )
        self.assertTrue(all(f["bytes"] > 100 * 2**20 for f in local[0]["files"]))
        self.assertFalse(any((root / "workflow").rglob("*.joblib")))

    @unittest.skipUnless(importlib.util.find_spec("marimo"), "viewer environment required")
    def test_every_reusable_module_executes_without_importing_model_code(self):
        from app import app

        for key in MODULES:
            with self.subTest(module=key):
                outputs, _ = app.run(defs={
                    "section": SimpleNamespace(value="Overview"),
                    "topic_picker": SimpleNamespace(value=None),
                    "reuse_ids": tuple(MODULES),
                    "module_picker": SimpleNamespace(value=key),
                })
                self.assertTrue(outputs)

    @unittest.skipUnless(importlib.util.find_spec("marimo"), "viewer environment required")
    def test_every_checkpoint_inventory_renders(self):
        from app import app

        root = Path(__file__).resolve().parent
        for index in range(len(load_reuse(root)["checkpoints"])):
            with self.subTest(checkpoint=index):
                outputs, _ = app.run(defs={
                    "section": SimpleNamespace(value="Overview"),
                    "topic_picker": SimpleNamespace(value=None),
                    "checkpoint_picker": SimpleNamespace(value=index),
                })
                self.assertTrue(outputs)

    @unittest.skipUnless(importlib.util.find_spec("marimo"), "viewer environment required")
    def test_all_paper_topics_execute(self):
        from app import app

        for section, topics in (("Overview", [None]), ("Methods", METHODS),
                                ("Results", RESULTS), ("Reproduce", [None])):
            for topic in topics:
                with self.subTest(section=section, topic=topic):
                    outputs, _ = app.run(defs={
                        "section": SimpleNamespace(value=section),
                        "topic_picker": SimpleNamespace(value=topic),
                    })
                    self.assertTrue(outputs)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "analysis environment required")
class AnalysisTests(unittest.TestCase):
    HEADER = ("ENVI\nsamples = 3\nlines = 2\nbands = 2\ndata type = 2\n"
              "interleave = {}\nbyte order = 0\nband names = {{\n"
              ' "B1 (670.0 nanometres)",\n "B2 (800.0 nanometres)"}}\n')

    def test_envi_interleaves_and_wavelengths(self):
        import numpy as np
        from analysis_core import read_envi, wavelengths

        cube = np.arange(12, dtype="<i2").reshape(2, 2, 3)
        layouts = {"bsq": cube, "bil": cube.transpose(1, 0, 2), "bip": cube.transpose(1, 2, 0)}
        for interleave, stored in layouts.items():
            with self.subTest(interleave=interleave):
                out, header = read_envi(self.HEADER.format(interleave), stored.tobytes())
                np.testing.assert_array_equal(out, cube)
        self.assertEqual(list(wavelengths(header)), [670.0, 800.0])
        with self.assertRaises(ValueError):
            read_envi(self.HEADER.format("bsq"), b"\x00\x00")

    def test_metric_parsing(self):
        from analysis_core import parse_metric, table_long

        self.assertEqual(parse_metric("0.466 ± 0.055"), (0.466, 0.055))
        self.assertEqual(parse_metric("0.348 (– )"), (0.348, None))
        self.assertEqual(parse_metric("[1,1,1]"), (None, None))
        self.assertEqual(table_long([{"M": "M1", "F1": "0.5", "Note": "x"}], ["M"]),
                         [{"label": "M1", "metric": "F1", "value": 0.5, "sd": None}])

    def test_paper_spectral_indices_match_results_formulas(self):
        import numpy as np
        from analysis_core import PAPER_INDICES, paper_spectral_index

        self.assertEqual(set(PAPER_INDICES), {"kNDVI", "NDRE", "PSRI", "MSI", "BSI"})
        wl = np.array([480, 560, 668, 717, 842, 861, 1597], dtype=float)
        cube = np.array([2, 3, 5, 7, 11, 13, 17], dtype=np.float32)[:, None, None]
        ndvi = (11 - 5) / (11 + 5)
        expected = {
            "kNDVI": np.tanh(ndvi**2),
            "NDRE": (11 - 7) / (11 + 7),
            "PSRI": (5 - 3) / 11,
            "MSI": 17 / 13,
            "BSI": ((17 + 5) - (13 + 2)) / ((17 + 5) + (13 + 2)),
        }
        for name, value in expected.items():
            with self.subTest(index=name):
                result = paper_spectral_index(cube, wl, name)
                self.assertAlmostEqual(float(result[0, 0]), value, places=6)

    def test_onnx_tiles_are_padded_and_cropped(self):
        import numpy as np
        from analysis_core import onnx_predict

        class Session:  # stands in for onnxruntime.InferenceSession
            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 2, 4, 4])]

            def run(self, _, feeds):
                tile = feeds["x"][0]
                return [np.stack([np.zeros_like(tile[0]), tile[0], tile[1]])[None]]

        cube = np.zeros((2, 5, 6), np.float32)
        cube[1, :, 3:] = 1.0  # 0..1 floats are scaled ×10000 like the training pipeline
        classes = onnx_predict(Session(), cube)
        self.assertEqual(classes.shape, (5, 6))
        self.assertTrue((classes[:, 3:] == 2).all() and (classes[:, :3] == 0).all())

    def test_dynamic_onnx_patches_use_overlap_majority_vote(self):
        import numpy as np
        from analysis_core import onnx_predict

        class Session:
            def __init__(self):
                self.shapes = []

            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 1, "height", "width"])]

            def run(self, _, feeds):
                tile = feeds["x"]
                self.shapes.append(tile.shape)
                label = {10: 0, 12: 1, 22: 1, 24: 2}[int(tile[0, 0, 0, 0])]
                logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
                logits[0, label] = 1
                return [logits]

        cube = np.arange(10, 46, dtype=np.float32).reshape(1, 6, 6)
        session = Session()
        classes = onnx_predict(session, cube, patch_size=4, overlap=2)
        self.assertEqual(session.shapes, [(1, 1, 4, 4)] * 4)
        self.assertEqual((classes[0, 0], classes[0, -1], classes[-1, -1]), (0, 1, 2))
        self.assertEqual(classes[2, 2], 1)

    def test_onnx_overlap_covers_edges_and_rejects_invalid_settings(self):
        import numpy as np
        from analysis_core import onnx_predict

        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 1, "height", "width"])]

            def run(self, _, feeds):
                height, width = feeds["x"].shape[2:]
                logits = np.zeros((1, 3, height, width), dtype=np.float32)
                logits[:, 2] = 1
                return [logits]

        cube = np.ones((1, 5, 7), dtype=np.float32)
        classes = onnx_predict(Session(), cube, patch_size=4, overlap=2)
        self.assertTrue((classes == 2).all())
        with self.assertRaisesRegex(ValueError, "overlap"):
            onnx_predict(Session(), cube, patch_size=4, overlap=4)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio required")
    def test_streaming_mosaic_covers_edges_and_preserves_georeferencing(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from mosaic_analysis import predict_mosaic, read_mosaic_preview, read_mosaic_result, request_key

        class Session:
            def __init__(self):
                self.shapes = []

            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 2, "height", "width"])]

            def run(self, _, feeds):
                tile = feeds["x"]
                self.shapes.append(tile.shape)
                logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
                logits[:, 2] = tile[:, 0] == 1
                return [logits]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.ones((2, 7, 9), dtype=np.int16)
            data[:, 0, 0] = -1
            data[0, 2, 2] = -1
            transform = from_origin(461000, 6237000, 0.1, 0.1)
            with rasterio.open(
                root / "input.dat", "w", driver="ENVI", width=9, height=7, count=2,
                dtype="int16", nodata=-1, crs="EPSG:32754", transform=transform,
            ) as source:
                source.write(data)
            header = root / "input.hdr"
            preview, _, shape = read_mosaic_preview(header, max_side=5)
            self.assertEqual(shape, (2, 7, 9))
            np.testing.assert_array_equal(preview, data[:, [0, 1, 3, 5]][:, :, [0, 1, 3, 5, 7]])

            output = root / "prediction.tif"
            session = Session()
            progress = []
            counts = predict_mosaic(
                session, header, output, patch_size=4, overlap=2, context_size=8,
                model_path=root / "model.onnx",
                on_window=lambda window, classes, done, total, totals: progress.append((done, total)),
            )
            self.assertEqual(counts, {"BE": 0, "NPV": 0, "PV": 61})
            self.assertEqual(progress, [(1, 2), (2, 2)])
            self.assertEqual(session.shapes, [(1, 2, 4, 4)] * 12)
            with rasterio.open(output) as result:
                predicted = result.read(1)
                self.assertEqual((result.width, result.height), (9, 7))
                self.assertEqual(result.transform, transform)
                self.assertEqual(result.crs.to_epsg(), 32754)
                self.assertEqual(result.nodata, 255)
                self.assertEqual(result.tags()["PATCH_SIZE"], "4")
            self.assertEqual(predicted[0, 0], 255)
            self.assertEqual(predicted[2, 2], 255)
            self.assertEqual(int((predicted == 2).sum()), 61)
            key = request_key(header, root / "model.onnx", output, 4, 2, 8)
            saved_preview, saved_counts = read_mosaic_result(output, key, shape, (4, 5))
            np.testing.assert_array_equal(saved_preview, np.where(
                predicted[[0, 1, 3, 5]][:, [0, 1, 3, 5, 7]] == 255, -1, 2
            ))
            self.assertEqual(saved_counts, counts)
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_mosaic_result(output, request_key(header, root / "model.onnx", output, 4, 1, 8), shape, (4, 5))

            existing = output.read_bytes()
            with self.assertRaises(FileExistsError):
                predict_mosaic(session, header, output, patch_size=4, overlap=2, context_size=8)
            self.assertEqual(output.read_bytes(), existing)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio required")
    def test_cancelled_mosaic_does_not_publish_a_partial_result(self):
        import threading
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from mosaic_analysis import predict_mosaic

        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 1, "height", "width"])]

            def run(self, _, feeds):
                return [np.zeros((1, 3, 4, 4), dtype=np.float32)]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with rasterio.open(
                root / "input.dat", "w", driver="ENVI", width=9, height=7, count=1,
                dtype="int16", transform=from_origin(1, 2, 1, 1),
            ) as source:
                source.write(np.ones((1, 7, 9), dtype=np.int16))
            cancelled = threading.Event()
            output = root / "prediction.tif"
            with self.assertRaises(InterruptedError):
                predict_mosaic(
                    Session(), root / "input.hdr", output, patch_size=4, overlap=2, context_size=8,
                    cancel=cancelled,
                    on_window=lambda *args: cancelled.set(),
                )
            self.assertFalse(output.exists())

    @unittest.skipUnless(
        importlib.util.find_spec("rasterio") and importlib.util.find_spec("onnxruntime"),
        "analysis environment required",
    )
    def test_mosaic_job_publishes_aligned_preview_and_saved_result(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from mosaic_analysis import MosaicJob, read_mosaic_result

        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 1, "height", "width"])]

            def run(self, _, feeds):
                tile = feeds["x"]
                logits = np.zeros((1, 3, 4, 4), dtype=np.float32)
                logits[:, 1] = tile[:, 0] == 1
                logits[:, 2] = tile[:, 0] == 2
                return [logits]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.broadcast_to(1 + np.arange(400, dtype=np.int16) % 2, (1, 3, 400)).copy()
            with rasterio.open(
                root / "input.dat", "w", driver="ENVI", width=400, height=3, count=1,
                dtype="int16", transform=from_origin(1, 2, 1, 1),
            ) as source:
                source.write(data)
            model, output = root / "model.onnx", root / "output.tif"
            model.touch()
            job = MosaicJob()
            with patch("onnxruntime.InferenceSession", return_value=Session()):
                job.start(root / "input.hdr", model, output, 4, 2, 8)
                job._thread.join(timeout=10)
            snapshot = job.snapshot()
            self.assertEqual(snapshot["state"], "completed", snapshot["error"])
            preview, counts = read_mosaic_result(output, snapshot["key"], data.shape, (3, 384))
            np.testing.assert_array_equal(snapshot["preview"], preview)
            self.assertEqual(snapshot["counts"], counts)
            self.assertEqual(sum(counts.values()), 1200)

    @unittest.skipUnless(
        importlib.util.find_spec("altair") and importlib.util.find_spec("rasterio")
        and importlib.util.find_spec("onnxruntime"),
        "analysis environment required",
    )
    def test_site_presets_select_whole_orthomosaics_without_running_on_open(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from analysis import app

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            paper_dir = home / ".local/share/hyperfvc/paper-tile65"
            paper_dir.mkdir(parents=True)
            model = paper_dir / "block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx"
            model.touch()
            Path(f"{model}.data").touch()
            scene_root = home / ".local/share/hyperfvc/orthomosaics"
            headers = (
                scene_root / "site1/SASMDD0001_FX10_FX17_215_trim_ortho_refl.hdr",
                scene_root / "site2/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm_scanline_repaired.hdr",
            )
            for header in headers:
                header.parent.mkdir(parents=True)
                with rasterio.open(
                    header.with_suffix(".dat"), "w", driver="ENVI", width=12, height=10,
                    count=40, dtype="int16", transform=from_origin(1, 2, 1, 1),
                ) as source:
                    source.write(np.ones((40, 10, 12), dtype=np.int16))
            from mosaic_analysis import request_key
            output = home / ".local/share/hyperfvc/results" / f"{headers[0].stem}_onnx_fvc.tif"
            snapshot = {
                "state": "running", "key": request_key(headers[0], model, output, 152, 76, 304),
                "error": "", "completed": 1, "total": 2,
                "counts": {"BE": 4, "NPV": 3, "PV": 5},
                "preview": np.ones((10, 12), dtype=np.int8),
            }
            with patch.object(Path, "home", return_value=home), patch(
                "onnxruntime.InferenceSession"
            ) as factory:
                _, first = app.run(defs={"view_tabs": SimpleNamespace(value="🗺️ Viewer")})
                _, second = app.run(defs={
                    "view_tabs": SimpleNamespace(value="🗺️ Viewer"),
                    "analysis_preset": SimpleNamespace(value="site2"),
                })
                partial_outputs, _ = app.run(defs={
                    "view_tabs": SimpleNamespace(value="🗺️ Viewer"),
                    "mosaic_snapshot": snapshot, "mosaic_status": "running",
                })

        self.assertEqual(first["analysis_preset"].value, "site1")
        self.assertEqual(first["analysis_scope"].value, "Whole orthomosaic")
        self.assertEqual(first["hdr_path"].value, str(headers[0]))
        self.assertEqual(second["hdr_path"].value, str(headers[1]))
        self.assertEqual(second["source_shape"], (40, 10, 12))
        self.assertEqual(first["inference_patch_size"].value, 152)
        self.assertEqual(first["inference_overlap"].value, 76)
        self.assertEqual(first["mosaic_context"].value, 304)
        self.assertIsNone(first["fractions"])
        self.assertTrue((first["classes"] == -1).all())
        factory.assert_not_called()
        self.assertIn("41.67% / 25.00% / 33.33%", partial_outputs[-1].text)
        self.assertIn("12 classified pixels", partial_outputs[-1].text)
        self.assertIn("processed so far", partial_outputs[-1].text)

    @unittest.skipUnless(
        importlib.util.find_spec("altair") and importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("rasterio"),
        "analysis environment required",
    )
    def test_paper_preset_loads_tile_and_model_with_paper_patch_settings(self):
        import numpy as np
        from analysis import app

        class Session:
            def __init__(self):
                self.shapes = []

            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[1, 40, "height", "width"])]

            def run(self, _, feeds):
                self.shapes.append(feeds["x"].shape)
                logits = np.zeros((1, 3, 152, 152), dtype=np.float32)
                logits[:, 2] = 1
                return [logits]

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            preset_dir = home / ".local/share/hyperfvc/paper-tile65"
            preset_dir.mkdir(parents=True)
            hdr = preset_dir / "tiles_hyperspectral_65.hdr"
            hdr.write_text(
                "ENVI\nsamples = 6\nlines = 6\nbands = 40\n"
                "data type = 4\ninterleave = bsq\nwavelength = {"
                + ", ".join(str(w) for w in np.linspace(420, 1600, 40)) + "}\n"
            )
            (preset_dir / "tiles_hyperspectral_65.dat").write_bytes(
                np.ones((40, 6, 6), dtype="<f4").tobytes()
            )
            model = preset_dir / "block_1_epoch_67_fx10_fx17_215_trim_aug_spec_transformer_weights_s152_tile152.onnx"
            model.touch()
            Path(f"{model}.data").touch()
            scene_root = home / ".local/share/hyperfvc/orthomosaics"
            for name in (
                "site1/SASMDD0001_FX10_FX17_215_trim_ortho_refl.hdr",
                "site2/SASMDD0013_Calperum_FX10_FX17_215_trim_flight5_mosaic_CC_Registered_refl_int16_10cm_scanline_repaired.hdr",
            ):
                header = scene_root / name
                header.parent.mkdir(parents=True)
                header.touch()
                header.with_suffix(".dat").touch()
            session = Session()
            with patch.object(Path, "home", return_value=home), patch(
                "onnxruntime.InferenceSession", return_value=session
            ) as factory:
                outputs, definitions = app.run(defs={"view_tabs": SimpleNamespace(value="🗺️ Viewer")})
                tile = {name: definitions[name] for name in (
                    "cube", "header", "source_shape", "tile_name", "valid", "wl",
                )}
                _, custom = app.run(defs={
                    **tile, "view_tabs": SimpleNamespace(value="🗺️ Viewer"),
                    "analysis_preset": SimpleNamespace(value="custom"),
                })

        self.assertEqual(definitions["analysis_preset"].value, "paper")
        self.assertEqual(definitions["hdr_path"].value, str(hdr))
        self.assertEqual(definitions["inference_patch_size"].value, 152)
        self.assertEqual(definitions["inference_overlap"].value, 76)
        factory.assert_called_once_with(str(model), providers=["CPUExecutionProvider"])
        self.assertEqual(session.shapes, [(1, 40, 152, 152)])
        self.assertTrue((definitions["classes"] == 2).all())
        self.assertIn("Classified pixel share", outputs[-1].text)
        self.assertIn("100.00% / 0.00% / 0.00%", outputs[-1].text)
        self.assertIn("36 classified pixels", outputs[-1].text)
        self.assertEqual(custom["onnx_path"].value, "")
        self.assertEqual(custom["inference_patch_size"].value, 0)
        self.assertEqual(custom["inference_overlap"].value, 0)
        self.assertIsNone(custom["session"])

    @unittest.skipUnless(
        importlib.util.find_spec("altair") and importlib.util.find_spec("rasterio"),
        "analysis environment required",
    )
    def test_without_paper_assets_custom_input_remains_the_default(self):
        import numpy as np
        from analysis import app

        cube = np.ones((40, 6, 6), dtype=np.float32)
        tile = {"cube": cube, "header": {"bands": "40"}, "tile_name": "synthetic",
                "source_shape": cube.shape, "valid": np.ones((6, 6), bool),
                "wl": np.linspace(420, 1600, 40)}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            Path, "home", return_value=Path(directory)
        ):
            _, definitions = app.run(defs={**tile, "view_tabs": SimpleNamespace(value="🗺️ Viewer")})
        self.assertEqual(definitions["analysis_preset"].value, "custom")
        self.assertEqual(definitions["onnx_path"].value, "")
        self.assertEqual(definitions["inference_patch_size"].value, 0)
        self.assertEqual(definitions["inference_overlap"].value, 0)
        self.assertIsNone(definitions["session"])

    @unittest.skipUnless(
        importlib.util.find_spec("altair") and importlib.util.find_spec("rasterio"),
        "analysis environment required",
    )
    def test_incomplete_paper_preset_reports_missing_assets(self):
        import marimo as mo
        import numpy as np
        from analysis import app

        cube = np.ones((40, 6, 6), dtype=np.float32)
        tile = {"cube": cube, "header": {"bands": "40"}, "tile_name": "synthetic",
                "source_shape": cube.shape, "valid": np.ones((6, 6), bool),
                "wl": np.linspace(420, 1600, 40)}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            preset_dir = home / ".local/share/hyperfvc/paper-tile65"
            preset_dir.mkdir(parents=True)
            (preset_dir / "tiles_hyperspectral_65.hdr").touch()
            with patch.object(Path, "home", return_value=home), patch(
                "marimo.callout", wraps=mo.callout
            ) as callout:
                _, definitions = app.run(defs={**tile, "view_tabs": SimpleNamespace(value="🗺️ Viewer")})

        self.assertEqual(definitions["analysis_preset"].value, "custom")
        warnings = [call.args[0].text for call in callout.call_args_list if call.kwargs.get("kind") == "warn"]
        self.assertEqual(len(warnings), 1)
        self.assertIn("Paper preset is incomplete", warnings[0])
        self.assertIn("tiles_hyperspectral_65.dat", warnings[0])
        self.assertIn(".onnx.data", warnings[0])

    @unittest.skipUnless(
        importlib.util.find_spec("altair") and importlib.util.find_spec("rasterio"),
        "analysis environment required",
    )
    def test_analysis_tabs_execute_without_a_tile(self):
        import numpy as np
        from analysis import app

        cube = np.random.default_rng(0).uniform(0.05, 0.5, (40, 12, 10)).astype(np.float32)
        tile = {"cube": cube, "header": {"bands": "40"}, "tile_name": "synthetic",
                "source_shape": cube.shape, "valid": np.ones((12, 10), bool),
                "wl": np.linspace(420, 1600, 40)}
        for tab in ("🗺️ Viewer", "🌈 Wavelengths & indices", "📈 Spectra", "📊 Paper tables"):
            with self.subTest(tab=tab):
                outputs, _ = app.run(defs={
                    **tile, "view_tabs": SimpleNamespace(value=tab),
                    "analysis_preset": SimpleNamespace(value="custom"),
                })
                self.assertTrue(outputs)


if __name__ == "__main__":
    unittest.main()
