import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin


MODULE_PATH = Path(__file__).resolve().parents[1] / "metrics/evaluate_external_validation.py"
SPEC = importlib.util.spec_from_file_location("external_validation", MODULE_PATH)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class ExternalValidationTests(unittest.TestCase):
    def write_raster(self, path, data, transform=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path, "w", driver="GTiff", width=2, height=2, count=1,
            dtype="int16", crs="EPSG:7854",
            transform=transform or from_origin(100, 200, 0.1, 0.1), nodata=-1,
        ) as dataset:
            dataset.write(np.array(data, dtype=np.int16), 1)

    def test_nested_labels_ignore_pixels_and_report_exact_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/tile_2/multispectral_2_draft_labels.tif",
                              [[0, 1], [2, -1]])
            self.write_raster(root / "pred/tiles_multispectral_2_prediction.tif",
                              [[0, 2], [2, 1]])
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2",
                            OUTPUT_CSV=str(root / "metrics.csv")):
                self.assertEqual(evaluation.main(), 0)
            results = json.loads((root / "metrics.json").read_text())
            self.assertEqual(results["pooled"]["valid_px"], 3)
            np.testing.assert_allclose(results["pooled"]["iou"], [1, 0, 0.5])
            np.testing.assert_allclose(results["pooled"]["f1"], [1, 0, 2 / 3])
            self.assertAlmostEqual(results["pooled"]["miou"], 0.5)
            self.assertEqual(len(results["tiles"]), 1)

    def test_misaligned_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/multispectral_2_draft_labels.tif", [[0, 1], [2, -1]])
            self.write_raster(root / "pred/tiles_multispectral_2_prediction.tif",
                              [[0, 1], [2, 1]], from_origin(101, 200, 0.1, 0.1))
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2"):
                with self.assertRaisesRegex(ValueError, "grid transform mismatch"):
                    evaluation.main()

    def test_invalid_predictions_on_labelled_pixels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/multispectral_2_draft_labels.tif", [[0, 1], [2, -1]])
            self.write_raster(root / "pred/tiles_multispectral_2_prediction.tif",
                              [[-1, 1], [2, 0]])
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2"):
                with self.assertRaisesRegex(ValueError, "invalid predictions"):
                    evaluation.main()

    def test_incomplete_and_duplicate_predictions_are_rejected(self):
        for case in ("missing", "duplicate", "empty"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ref = [[-1, -1], [-1, -1]] if case == "empty" else [[0, 1], [2, -1]]
                self.write_raster(root / "masks/reference_2.tif", ref)
                self.write_raster(root / "pred/prediction_2.tif", [[0, 1], [2, 1]])
                if case == "missing":
                    self.write_raster(root / "masks/reference_4.tif", [[0, 1], [2, -1]])
                if case == "duplicate":
                    self.write_raster(root / "pred/prediction_2_cog.tif", [[0, 1], [2, 1]])
                expected = {"missing": "Missing predictions", "duplicate": "Multiple predictions",
                            "empty": "no valid reference pixels"}[case]
                with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                                MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2"):
                    with self.assertRaisesRegex(ValueError, expected):
                        evaluation.main()

    def test_unnamed_reference_requires_explicit_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/composite_draft_labels.tif", [[0, 1], [2, -1]])
            self.write_raster(root / "pred/prediction_2.tif", [[0, 1], [2, 1]])
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2",
                            MASK_TILE_MAP="{}"):
                with self.assertRaisesRegex(ValueError, "No tile ID"):
                    evaluation.main()
                with patch.dict(os.environ, MASK_TILE_MAP='{"composite_draft_labels.tif":"2"}'):
                    self.assertEqual(evaluation.main(), 0)

    def test_flat_mask_glob_excludes_other_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/reference_2.tif", [[0, 1], [2, -1]])
            self.write_raster(root / "masks/downsample/reference_2.tif", [[0, 0], [0, -1]])
            self.write_raster(root / "pred/prediction_2.tif", [[0, 1], [2, 1]])
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2",
                            MASK_TILE_MAP="{}", MASK_GLOB="*.tif"):
                self.assertEqual(evaluation.main(), 0)
                with patch.dict(os.environ, MASK_GLOB="**/*.tif"):
                    with self.assertRaisesRegex(ValueError, "Multiple reference masks"):
                        evaluation.main()

    def test_predictor_nodata_exclusion_is_verified_and_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_raster(root / "masks/reference_2.tif", [[0, 1], [2, -1]])
            self.write_raster(root / "pred/prediction_2.tif", [[-1, 1], [2, 1]])
            source = root / "source.tif"
            self.write_raster(source, [[-1, 100], [200, 300]])
            with rasterio.open(root / "pred/prediction_2.tif", "r+") as pred:
                pred.update_tags(source_raster=str(source), inference_input_bands="1")
            with patch.dict(os.environ, PRED_DIR=str(root / "pred"),
                            MASK_DIR=str(root / "masks"), CLASS_LABELS="BE:0,NPV:1,PV:2",
                            EXCLUDE_PREDICTOR_NODATA="1", OUTPUT_CSV=str(root / "metrics.csv")):
                self.assertEqual(evaluation.main(), 0)
                result = json.loads((root / "metrics.json").read_text())["pooled"]
                self.assertEqual(result["labelled_px"], 3)
                self.assertEqual(result["valid_px"], 2)
                self.assertEqual(result["excluded_predictor_nodata_support"], [1, 0, 0])
                self.assertAlmostEqual(result["coverage"], 2 / 3)
                self.write_raster(source, [[100, 100], [200, 300]])
                with self.assertRaisesRegex(ValueError, "valid predictor pixels"):
                    evaluation.main()
