## PHASE 1_Image Processing
# STEP 4
# Step 4_1: Compute global statistics from multispectral orthomosaic imagery
import json
import os
import time
from pathlib import Path

import numpy as np
from osgeo import gdal


# Default image path (can be overridden with IMAGE_PATH env var)
DEFAULT_IMAGE_PATH = (
    "/media/laura/8402326D023263F8/calperumResearch/SASMDD0001/20220519/"
    "micasense_dual/level_1/20220519_SASMDD0001_dual_ortho_05.tif"
)

# Default output filename (can be overridden with OUTPUT_JSON env var)
DEFAULT_OUTPUT_JSON = "site1_DD0001_statistics_multispectral_5cm.json"


def configure_gdal_runtime() -> None:
    """Set explicit GDAL behavior and best-effort PROJ path resolution."""
    gdal.UseExceptions()

    # Avoid CRS registry mismatch warnings for plain stats runs.
    gdal.SetConfigOption("GTIFF_SRS_SOURCE", os.getenv("GTIFF_SRS_SOURCE", "GEOKEYS"))

    # Best effort: point PROJ at the active env share/proj if present.
    env_prefix = Path(os.getenv("CONDA_PREFIX", "")).expanduser()
    if env_prefix:
        proj_dir = env_prefix / "share" / "proj"
        if proj_dir.exists():
            os.environ.setdefault("PROJ_LIB", str(proj_dir))
            os.environ.setdefault("PROJ_DATA", str(proj_dir))


def compute_global_statistics(image_path: str) -> list[dict]:
    ds = gdal.Open(image_path, gdal.GA_ReadOnly)
    if ds is None:
        raise FileNotFoundError(f"Failed to open raster file: {image_path}")

    stats = []
    print(f"Number of bands in the image: {ds.RasterCount}")

    for band_num in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(band_num)
        band_stats = band.ComputeStatistics(False)
        band_dict = {
            "mean": float(band_stats[2]),
            "std": float(band_stats[3]),
            "min": float(band_stats[0]),
            "max": float(band_stats[1]),
        }
        stats.append(band_dict)
        print(
            f"Band {band_num} Statistics: "
            f"Mean={band_dict['mean']:.2f}, StdDev={band_dict['std']:.2f}, "
            f"Min={band_dict['min']:.2f}, Max={band_dict['max']:.2f}"
        )

    ds = None
    return stats


def main() -> None:
    configure_gdal_runtime()

    image_path = os.getenv("IMAGE_PATH", DEFAULT_IMAGE_PATH)
    output_json = os.getenv("OUTPUT_JSON", DEFAULT_OUTPUT_JSON)

    start_time = time.time()
    band_stats = compute_global_statistics(image_path)

    overall_statistics = {
        "overall_mean": float(np.mean([stat["mean"] for stat in band_stats])),
        "overall_std": float(np.mean([stat["std"] for stat in band_stats])),
        "overall_min": float(min(stat["min"] for stat in band_stats)),
        "overall_max": float(max(stat["max"] for stat in band_stats)),
    }

    print(
        f"Overall Statistics: Mean={overall_statistics['overall_mean']:.2f}, "
        f"Std={overall_statistics['overall_std']:.2f}, "
        f"Min={overall_statistics['overall_min']:.2f}, "
        f"Max={overall_statistics['overall_max']:.2f}"
    )

    output_data = {
        "image_path": image_path,
        "band_statistics": band_stats,
        "overall_statistics": overall_statistics,
    }

    with open(output_json, "w", encoding="utf-8") as outfile:
        json.dump(output_data, outfile, indent=4)

    print(f"Statistics saved to {output_json}")

    elapsed_time = time.time() - start_time
    print(f"Execution Time: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    main()
    
#site1 - supersite [MEDIUM]
# Band 1 Statistics: Mean=0.06, StdDev=0.02, Min=0.00, Max=0.37
# Band 2 Statistics: Mean=0.07, StdDev=0.03, Min=0.00, Max=0.30
# Band 3 Statistics: Mean=0.09, StdDev=0.04, Min=0.00, Max=0.36
# Band 4 Statistics: Mean=0.11, StdDev=0.05, Min=0.00, Max=0.39
# Band 5 Statistics: Mean=0.18, StdDev=0.10, Min=0.00, Max=0.60
# Band 6 Statistics: Mean=0.18, StdDev=0.10, Min=0.00, Max=0.61
# Band 7 Statistics: Mean=0.21, StdDev=0.10, Min=0.00, Max=0.68
# Band 8 Statistics: Mean=0.22, StdDev=0.10, Min=0.00, Max=0.68
# Band 9 Statistics: Mean=0.24, StdDev=0.10, Min=0.00, Max=0.69
# Band 10 Statistics: Mean=0.27, StdDev=0.10, Min=0.01, Max=0.77
# Overall Statistics: Mean=0.16, Std=0.08, Min=0.00, Max=0.77
# Statistics saved to raster_statistics.json
# Execution Time: 3157.33 seconds

#site2 - similar to supersite [MEDIUM] - 5cm
# Number of bands in the image: 10
# Band 1 Statistics: Mean=0.06, StdDev=0.02, Min=0.00, Max=0.37
# Band 2 Statistics: Mean=0.07, StdDev=0.03, Min=0.00, Max=0.30
# Band 3 Statistics: Mean=0.09, StdDev=0.04, Min=0.00, Max=0.36
# Band 4 Statistics: Mean=0.11, StdDev=0.05, Min=0.00, Max=0.39
# Band 5 Statistics: Mean=0.18, StdDev=0.10, Min=0.00, Max=0.60
# Band 6 Statistics: Mean=0.18, StdDev=0.10, Min=0.00, Max=0.61
# Band 7 Statistics: Mean=0.21, StdDev=0.11, Min=0.00, Max=0.68
# Band 8 Statistics: Mean=0.22, StdDev=0.10, Min=0.00, Max=0.68
# Band 9 Statistics: Mean=0.24, StdDev=0.10, Min=0.00, Max=0.69
# Band 10 Statistics: Mean=0.27, StdDev=0.10, Min=0.01, Max=0.77
# Overall Statistics: Mean=0.16, Std=0.08, Min=0.00, Max=0.77
# Statistics saved to site1_DD0001_statistics_multispectral_5cm.json
# Execution Time: 10.79 seconds

#site3 - with water  [DENSE]
# Band 1 Statistics: Mean=127.54, StdDev=64.31, Min=0.00, Max=255.00
# Band 2 Statistics: Mean=119.60, StdDev=64.94, Min=0.00, Max=255.00
# Band 3 Statistics: Mean=101.39, StdDev=68.05, Min=0.00, Max=255.00
# Overall Statistics: Mean=116.18, Std=65.77, Min=0.00, Max=255.00
# Statistics saved to raster_statistics.json
# Execution Time: 13.16 seconds