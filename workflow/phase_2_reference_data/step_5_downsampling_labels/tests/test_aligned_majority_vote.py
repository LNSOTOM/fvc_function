import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from affine import Affine


class AlignedMajorityVoteTests(unittest.TestCase):
    def test_exact_blocks_with_legacy_and_msavi_names(self):
        script = Path(__file__).resolve().parents[1] / "downsampling_labels_majvote.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, references, outputs = (root / name for name in ("in", "ref", "out"))
            inputs.mkdir()
            references.mkdir()
            transform = Affine(
                0.0500000000000383, 0, 475575,
                0, -0.0500000000006127, 6231658.9,
            )
            data = np.random.default_rng(42).integers(-1, 3, size=(608, 608), dtype=np.int8)
            data[:2, :2] = -1
            data[:2, 2:4] = [[2, 1], [1, 2]]
            data[:2, 4:6] = [[-1, -1], [-1, 0]]
            profile = dict(
                driver="GTiff", count=1, dtype="int8", nodata=-1,
                crs="EPSG:7854", width=608, height=608, transform=transform,
            )
            for tile, filename in (
                (1, "mask_tiles_multispectral_1.tif"),
                (2, "SASMDD0013_20240310_mica05_tiles2_fvc_msavi.tif"),
            ):
                with rasterio.open(inputs / filename, "w", **profile) as dst:
                    dst.write(data, 1)
                ref_profile = dict(
                    profile, width=304, height=304, transform=transform * Affine.scale(2)
                )
                with rasterio.open(
                    references / f"tiles_multispectral_{tile}.tif", "w", **ref_profile
                ) as dst:
                    dst.write(np.zeros((304, 304), dtype=np.int8), 1)
            env = dict(
                os.environ, INPUT_DIR=str(inputs), OUTPUT_DIR=str(outputs),
                REFERENCE_DIR=str(references), TARGET_RESOLUTION="0.1",
                CRS="EPSG:7854", RESAMPLING_METHOD="mode",
                OUTPUT_PREFIX="mask_tiles_multispectral", REQUIRE_REFERENCE="1",
                RUN_CHAINED_COMPARISON="0", RUN_POST_CHECK="0", VALIDATE_GRID="1",
            )
            result = subprocess.run(
                [sys.executable, str(script)], env=env, text=True,
                capture_output=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                result.stdout.count("Exact aligned integer-block majority vote"), 2,
                result.stdout + result.stderr,
            )
            blocks = data.reshape(304, 2, 304, 2).transpose(0, 2, 1, 3).reshape(304, 304, 4)
            expected = np.full((304, 304), -1, dtype=np.int8)
            best = np.zeros((304, 304), dtype=np.int8)
            for position in range(4):
                value = blocks[:, :, position]
                count = (blocks[:, :, :position + 1] == value[:, :, None]).sum(axis=2)
                replace = (value != -1) & (count > best)
                expected[replace] = value[replace]
                best[replace] = count[replace]
            for tile in (1, 2):
                with rasterio.open(outputs / f"mask_tiles_multispectral_{tile}.tif") as dst:
                    np.testing.assert_array_equal(dst.read(1), expected)
                    self.assertEqual(dst.dtypes, ("int8",))
                    self.assertEqual(dst.nodata, -1)
                    self.assertEqual(dst.transform, transform * Affine.scale(2))
                    self.assertEqual(dst.crs, rasterio.crs.CRS.from_epsg(7854))


if __name__ == "__main__":
    unittest.main()
