import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts/run_npv_weight_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("npv_sweep", SCRIPT)
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)


class NpvWeightSensitivityTests(unittest.TestCase):
    def write_metrics(self, path):
        path.write_text(
            "Accuracy: 0.9\nPrecision: 0.8, 0.4, 0.9\nRecall: 0.9, 0.6, 0.8\n"
            "F1 Score: 0.85, 0.48, 0.85\nIoU: 0.74, 0.32, 0.74\n"
        )

    def test_metrics_use_npv_index_and_class_macro_mean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.txt"
            self.write_metrics(path)
            result = sweep.read_metrics(path)
            self.assertEqual(result["npv_precision"], 0.4)
            self.assertEqual(result["npv_recall"], 0.6)
            self.assertEqual(result["npv_f1"], 0.48)
            self.assertEqual(result["npv_iou"], 0.32)
            self.assertAlmostEqual(result["macro_f1"], (0.85 + 0.48 + 0.85) / 3)
            self.assertAlmostEqual(result["miou"], 0.6)
            path.write_text("Precision: nan, 0.4, 0.9\n")
            with self.assertRaisesRegex(ValueError, "Invalid three-class"):
                sweep.read_metrics(path)

    def test_summary_refuses_partial_runs_then_aggregates_complete_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"weights": ["1.5"], "folds": [0, 1]}
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                sweep.summarize(root, manifest)
            for fold in manifest["folds"]:
                folder = root / f"npv_1p5/fold_{fold}"
                folder.mkdir(parents=True)
                (folder / "completed.json").write_text("{}")
                self.write_metrics(folder / "best_model_metrics_block_1.txt")
                (folder / "block_1_best_val_metrics.json").write_text(json.dumps({
                    "precision": [0.8, 0.3, 0.9], "recall": [0.9, 0.5, 0.8],
                    "f1": [0.85, 0.38, 0.85], "iou": [0.74, 0.22, 0.74],
                }))
            sweep.summarize(root, manifest)
            sweep.summarize(root, manifest, validation=True)
            import csv
            with (root / "weight_summary.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["folds"], "2")
            self.assertEqual(float(row["npv_f1_mean"]), 0.48)
            self.assertEqual(float(row["npv_f1_sd"]), 0.0)
            with (root / "validation_weight_summary.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row["npv_f1_mean"]), 0.38)
