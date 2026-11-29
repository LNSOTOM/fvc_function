import os
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dataset"))
import export_nonoverlap_pairs as exporter  # noqa: E402


class OverlapExportNodataTest(unittest.TestCase):
    def test_overlap_crops_preserve_source_nodata(self):
        with tempfile.TemporaryDirectory() as tmp:
            transform = from_origin(100.0, 200.0, 0.1, 0.1)
            image = np.arange(2 * 8 * 8, dtype=np.int16).reshape(2, 8, 8)
            image[0, 1, 5] = -1
            mask = np.arange(64, dtype=np.int8).reshape(8, 8) % 3
            mask[6, 2] = -1
            image_path = os.path.join(tmp, "tiles_hyperspectral_7.tif")
            mask_path = os.path.join(tmp, "mask_tiles_hyperspectral_7.tif")
            common = dict(driver="GTiff", width=8, height=8, crs="EPSG:7854", transform=transform, nodata=-1)
            with rasterio.open(image_path, "w", count=2, dtype="int16", **common) as dst:
                dst.write(image)
            with rasterio.open(mask_path, "w", count=1, dtype="int8", **common) as dst:
                dst.write(mask, 1)

            out = os.path.join(tmp, "out")
            written = exporter.export_nonoverlap_pair_grid(
                image_path, mask_path, out, out, size=4, overlap=2, fail_on_padding=True
            )
            self.assertEqual(len(written), 9)
            for _tile, row, col, row_off, col_off, img_out, msk_out, _ in written:
                with rasterio.open(img_out) as img, rasterio.open(msk_out) as msk:
                    np.testing.assert_array_equal(img.read(), image[:, row_off:row_off + 4, col_off:col_off + 4])
                    np.testing.assert_array_equal(msk.read(1), mask[row_off:row_off + 4, col_off:col_off + 4])
                    self.assertEqual(img.transform, msk.transform)


if __name__ == "__main__":
    unittest.main()
