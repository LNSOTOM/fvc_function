#%%
import os
import rasterio
import numpy as np

input_path = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral/tiles_multispectral_65.tif"

output_path = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16/tiles_multispec_int16_65.dat"

scale_factor = 10000
nodata_out = -1  # match hyperspectral

# Check input
print("Exists:", os.path.exists(input_path))

with rasterio.open(input_path) as src:
    data = src.read()  # (bands, rows, cols)

    nodata_in = src.nodata

    # Mask invalid
    invalid = np.isnan(data)
    if nodata_in is not None:
        invalid |= (data == nodata_in)

    # Scale
    scaled = np.where(
        invalid,
        nodata_out,
        np.clip(np.round(data * scale_factor), -32768, 32767)
    ).astype(np.int16)

    profile = src.profile.copy()
    profile.update(
        driver="ENVI",        # 🔥 IMPORTANT
        dtype="int16",
        nodata=nodata_out,
        interleave="band"     # or "pixel" if you want BIP like hyperspectral
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(scaled)

print(f"Saved: {output_path}")



#%%
import os
import glob
import rasterio
import numpy as np

input_dir = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral/"
output_dir = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16/"

os.makedirs(output_dir, exist_ok=True)

scale_factor = 10000
nodata_out = -1

# Get all tif files
tif_files = sorted(glob.glob(os.path.join(input_dir, "*.tif")))

print(f"Found {len(tif_files)} files")

for input_path in tif_files:
    try:
        filename = os.path.basename(input_path)
        name = os.path.splitext(filename)[0]

        output_path = os.path.join(output_dir, f"{name}.dat")

        print(f"Processing: {filename}")

        with rasterio.open(input_path) as src:
            data = src.read()

            nodata_in = src.nodata

            # Mask invalid
            invalid = np.isnan(data)
            if nodata_in is not None:
                invalid |= (data == nodata_in)

            # Scale
            scaled = np.where(
                invalid,
                nodata_out,
                np.clip(np.round(data * scale_factor), -32768, 32767)
            ).astype(np.int16)

            profile = src.profile.copy()
            profile.update(
                driver="ENVI",
                dtype="int16",
                nodata=nodata_out,
                interleave="pixel"   # 🔥 matches hyperspectral (BIP)
            )

            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(scaled)
                dst.update_tags(ns="ENVI", reflectance_scale_factor=10000.0)

        print(f"Saved: {output_path}")

    except Exception as e:
        print(f"❌ Failed: {filename} -> {e}")

print("Done all files!")


#%%
import rasterio


path = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16/tiles_multispectral_109.dat"

with rasterio.open(path) as src:
    data = src.read()

print("dtype:", data.dtype)
print("min/max:", data.min(), data.max())
print("shape:", data.shape)

# %%
import rasterio
import numpy as np

path = "/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16/tiles_multispectral_109.dat"


with rasterio.open(path) as src:
    data = src.read()

    print("---- BASIC INFO ----")
    print("Shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Nodata:", src.nodata)

    print("\n---- VALUE RANGE ----")
    print("Min:", data.min())
    print("Max:", data.max())

    print("\n---- PER-BAND STATS ----")
    for i in range(data.shape[0]):
        band = data[i]
        valid = band[band != -1]
        print(f"Band {i+1}: mean={valid.mean():.2f}, min={valid.min()}, max={valid.max()}")
# %%
