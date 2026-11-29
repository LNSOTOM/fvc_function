import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from phase_2_reference_data.step_2_fvc_classes_combined.rasterize_fvc_labels import (
    batch_jobs,
    convert_labels,
    msavi_bare_earth,
)


class RasterizeFvcLabelsTests(unittest.TestCase):
    def test_msavi_matches_supplied_threshold(self):
        nir = np.array([[1, 4, 8, 16]], dtype=np.float32)
        red = np.array([[1, 1, 1, 1]], dtype=np.float32)
        valid = np.array([[True, True, True, False]])
        be, actual_valid, threshold = msavi_bare_earth(nir, red, valid)
        self.assertAlmostEqual(threshold, 0.60)
        np.testing.assert_array_equal(be, [[True, False, False, False]])
        np.testing.assert_array_equal(actual_valid, valid)

    def test_no_valid_index_raises(self):
        with self.assertRaisesRegex(ValueError, "No valid pixels"):
            msavi_bare_earth(
                np.ones((2, 2)), np.ones((2, 2)), np.zeros((2, 2), dtype=bool)
            )

    def test_offset_lowers_threshold_and_validates(self):
        nir = np.array([[1, 4, 8, 16]], dtype=np.float32)
        red = np.ones_like(nir)
        valid = np.array([[True, True, True, False]])
        be, _, threshold = msavi_bare_earth(nir, red, valid, offset=0.05)
        self.assertEqual(threshold, 0.55)
        np.testing.assert_array_equal(be, [[True, False, False, False]])
        ones = np.ones((1, 2), dtype=np.float32)
        _, _, base = msavi_bare_earth(ones, ones, np.ones((1, 2), dtype=bool))
        be, _, lowered = msavi_bare_earth(ones, ones, np.ones((1, 2), dtype=bool), offset=0.05)
        self.assertEqual((base, lowered), (0.0, -0.05))
        self.assertFalse(be.any())
        for offset in (np.nan, np.inf, -0.01):
            with self.subTest(offset=offset), self.assertRaisesRegex(
                ValueError, "finite and nonnegative"
            ):
                msavi_bare_earth(nir, red, valid, offset=offset)

    def test_batch_pairs_tile_numbers_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a_tiles2.gpkg", "a_tiles15.gpkg", "ref_2.tif", "ref_15.tif", "ref_1.tif"):
                (root / name).touch()
            jobs = batch_jobs(root, root, root / "out", "ref_{tile}.tif")
            self.assertEqual(
                [(v.name, r.name, o.name) for v, r, o in jobs],
                [
                    ("a_tiles15.gpkg", "ref_15.tif", "a_tiles15_fvc_msavi.tif"),
                    ("a_tiles2.gpkg", "ref_2.tif", "a_tiles2_fvc_msavi.tif"),
                ],
            )
            (root / "a_tiles9.gpkg").touch()
            with self.assertRaisesRegex(FileNotFoundError, "a_tiles9.gpkg"):
                batch_jobs(root, root, root, "ref_{tile}.tif")

    def test_priority_grid_nodata_and_vector_formats(self):
        for extension, driver in (("gpkg", "GPKG"), ("shp", "ESRI Shapefile")):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                reference = root / "reference.tif"
                transform = from_origin(0, 4, 1, 1)
                nir = np.ones((4, 4), dtype=np.float32)
                red = np.ones((4, 4), dtype=np.float32)
                nir[0, 3] = 10
                nir[3, 3] = red[3, 3] = -9999
                with rasterio.open(
                    reference, "w", driver="GTiff", height=4, width=4, count=2,
                    dtype="float32", crs="EPSG:7854", transform=transform,
                    nodata=-9999,
                ) as dst:
                    dst.write(nir, 1)
                    dst.write(red, 2)
                # NPV appears first, and explicit BE last: neither controls priority.
                labels = gpd.GeoDataFrame(
                    {"class": [" NPV ", "PV", "be"]},
                    geometry=[box(1, 1, 3, 3), box(0, 0, 3, 4), box(0, 0, 4, 4)],
                    crs="EPSG:7854",
                )
                vector = root / f"labels.{extension}"
                labels.to_crs("EPSG:4326").to_file(vector, driver=driver)
                output = root / "mask.tif"
                convert_labels(vector, reference, output, nir_band=1, red_band=2)
                expected = np.array(
                    [[2, 2, 2, 0], [2, 1, 1, 0], [2, 1, 1, 0], [2, 2, 2, -1]],
                    dtype=np.int8,
                )
                with rasterio.open(output) as src:
                    np.testing.assert_array_equal(src.read(1), expected)
                    self.assertEqual(src.dtypes, ("int8",))
                    self.assertEqual(src.transform, transform)
                    self.assertEqual(src.crs, rasterio.crs.CRS.from_epsg(7854))
                    self.assertEqual(src.nodata, -1)
                    self.assertEqual(src.count, 1)
                with self.assertRaises(FileExistsError):
                    convert_labels(vector, reference, output, nir_band=1, red_band=2)
                convert_labels(
                    vector, reference, output, nir_band=1, red_band=2, overwrite=True
                )
                labels = labels.iloc[:2]
                vector2 = root / f"vegetation.{extension}"
                labels.to_file(vector2, driver=driver)
                output2 = root / "vegetation.tif"
                convert_labels(vector2, reference, output2, nir_band=1, red_band=2)
                with rasterio.open(output2) as src:
                    self.assertEqual(src.read(1)[0, 3], -1)
                    self.assertEqual(src.read(1)[1, 3], 0)
                    baseline = src.read(1)
                strict_output = root / "strict.tif"
                convert_labels(
                    vector2, reference, strict_output, nir_band=1, red_band=2,
                    be_offset=0.05,
                )
                with rasterio.open(strict_output) as src:
                    strict = src.read(1)
                    changed = strict != baseline
                    self.assertTrue(changed.any())
                    self.assertTrue(np.all(baseline[changed] == 0))
                    self.assertTrue(np.all(strict[changed] == -1))
                    self.assertEqual(src.dtypes, ("int8",))
                    self.assertEqual(src.tags()["be_offset"], "0.05")
                    self.assertEqual(src.read(1)[3, 3], -1)
                labels["class"] = ["unknown", None]
                invalid = root / f"invalid.{extension}"
                labels.to_file(invalid, driver=driver)
                with self.assertRaisesRegex(ValueError, "Unsupported or missing"):
                    convert_labels(
                        invalid, reference, root / "invalid.tif", nir_band=1, red_band=2
                    )
                self.assertFalse((root / "invalid.tif").exists())


if __name__ == "__main__":
    unittest.main()
