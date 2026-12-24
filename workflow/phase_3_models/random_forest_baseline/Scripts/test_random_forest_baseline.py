import argparse
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


SCRIPT_PATH = Path(__file__).resolve().with_name("run_random_forest_baseline.py")
SPEC = importlib.util.spec_from_file_location("run_random_forest_baseline", SCRIPT_PATH)
rf_baseline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(rf_baseline)


class RandomForestBaselineTests(unittest.TestCase):
    def write_pair(self, image_dir, mask_dir, tile_id, labels):
        image_name = f"tiles_hyperspectral_{tile_id}.tif"
        mask_name = f"mask_tiles_hyperspectral_{tile_id}.tif"
        labels = np.asarray(labels, dtype=np.int16)
        image = np.stack(
            [
                labels * 100 + 10,
                labels * 200 + 20,
                labels * 300 + 30,
            ]
        ).astype(np.float32)
        profile = {
            "driver": "GTiff",
            "width": labels.shape[1],
            "height": labels.shape[0],
            "transform": from_origin(0, labels.shape[0], 1, 1),
            "crs": "EPSG:7854",
        }
        with rasterio.open(
            image_dir / image_name,
            "w",
            count=image.shape[0],
            dtype="float32",
            nodata=-9999,
            **profile,
        ) as destination:
            destination.write(image)
        with rasterio.open(
            mask_dir / mask_name,
            "w",
            count=1,
            dtype="int16",
            nodata=-1,
            **profile,
        ) as destination:
            destination.write(labels, 1)
        return image_name, mask_name

    def write_split(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["tile_id", "dataset_index", "region", "image_file", "mask_file"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_three_fold_run_writes_metrics_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "images"
            mask_dir = root / "masks"
            image_dir.mkdir()
            mask_dir.mkdir()
            labels = [[0, 0, 1], [1, 2, 2], [0, 1, 2]]
            pairs = [
                self.write_pair(image_dir, mask_dir, tile_id, labels)
                for tile_id in range(9)
            ]
            split_root = root / "splits"
            for fold in range(3):
                fold_rows = {}
                for split_index, split in enumerate(("train", "val", "test")):
                    image_name, mask_name = pairs[fold * 3 + split_index]
                    fold_rows[split] = [
                        {
                            "tile_id": str(fold * 3 + split_index),
                            "dataset_index": str(split_index),
                            "region": "medium",
                            "image_file": image_name,
                            "mask_file": mask_name,
                        }
                    ]
                    self.write_split(
                        split_root
                        / f"fold_{fold}"
                        / "split_tile_lists"
                        / f"block_0_{split}_tiles.txt",
                        fold_rows[split],
                    )

            output_dir = root / "output"
            args = argparse.Namespace(
                image_dir=image_dir,
                mask_dir=mask_dir,
                split_root=split_root,
                output_dir=output_dir,
                folds=[0, 1, 2],
                trees=5,
                max_features="sqrt",
                min_samples_leaf=1,
                max_samples_per_class=10,
                prediction_batch_size=4,
                seed=42,
                class_weight="none",
                jobs=1,
                skip_model_save=True,
            )
            rf_baseline.run(args)

            self.assertTrue((output_dir / "per_fold_metrics.csv").is_file())
            self.assertTrue((output_dir / "test_summary.csv").is_file())
            self.assertTrue((output_dir / "experiment.json").is_file())
            with (output_dir / "test_summary.csv").open(encoding="utf-8") as handle:
                summary = {row["metric"]: row for row in csv.DictReader(handle)}
            self.assertAlmostEqual(float(summary["miou"]["mean"]), 1.0)
            self.assertAlmostEqual(float(summary["npv_f1"]["mean"]), 1.0)

    def test_rejects_overlapping_split_tiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "images"
            mask_dir = root / "masks"
            image_dir.mkdir()
            mask_dir.mkdir()
            image_name, mask_name = self.write_pair(
                image_dir, mask_dir, 1, [[0, 1], [2, 0]]
            )
            row = {
                "tile_id": "1",
                "dataset_index": "0",
                "region": "medium",
                "image_file": image_name,
                "mask_file": mask_name,
            }
            split_root = root / "splits"
            for split in ("train", "val", "test"):
                self.write_split(
                    split_root
                    / "fold_0"
                    / "split_tile_lists"
                    / f"block_0_{split}_tiles.txt",
                    [row],
                )
            args = argparse.Namespace(
                image_dir=image_dir,
                mask_dir=mask_dir,
                split_root=split_root,
                output_dir=root / "output",
                folds=[0],
                trees=2,
                max_features="sqrt",
                min_samples_leaf=1,
                max_samples_per_class=10,
                prediction_batch_size=4,
                seed=42,
                class_weight="none",
                jobs=1,
                skip_model_save=True,
            )
            with self.assertRaisesRegex(ValueError, "overlapping"):
                rf_baseline.run(args)


if __name__ == "__main__":
    unittest.main()
