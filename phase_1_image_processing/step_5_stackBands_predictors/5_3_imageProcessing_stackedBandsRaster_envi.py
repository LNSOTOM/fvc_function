#%%
## PHASE 1_Image Processing
#STEP 5
# Step 5_2: Stack Bands (10b to 5b)
import os

import rasterio
from osgeo import gdal

## Multispectral imagery from MicaSense RedEdge-MX or Dual sensors 
# 'BAND NAMES', ['Blue-444', 'Blue', 'Green-531', 'Green', 'Red-650', 'Red', 'Red edge-705', 'Red edge', 'Red edge-740', 'NIR']
# 'WAVELENGTH', [444.0 , 475.0 , 531.0 , 560.0 , 650.0 , 668.0 , 705.0 , 717.0 , 740.0 , 842.0]
############### [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# ['Blue', 'Green', 'Red', 'Red edge', 'NIR']
# [475.0, 560.0, 668.0, 717.0, 842.0]

####### VERSION IMPROVED TO ONLY STORE 5B AND NOT ALL 10B


def _pick_first(tags: dict, keys: list[str]) -> str | None:
    for k in keys:
        for kk in (k, k.lower(), k.upper()):
            v = tags.get(kk)
            if v is None:
                continue
            s = str(v).strip()
            if s:
                return s
    return None


def _format_nm(value: str) -> str | None:
    try:
        nm = float(str(value).strip())
    except Exception:
        return None
    if nm <= 0:
        return None
    if abs(nm - round(nm)) < 1e-6:
        return str(int(round(nm)))
    return f"{nm:g}"


def _band_description_from_metadata(
    *, src: rasterio.io.DatasetReader, gdal_ds, band_index: int
) -> str | None:
    # 1) rasterio-provided per-band description (often comes from GDAL)
    try:
        descs = list(src.descriptions or [])
        d = descs[band_index - 1] if band_index - 1 < len(descs) else None
        if d and str(d).strip():
            return str(d).strip()
    except Exception:
        pass

    # 2) band tags
    try:
        tags = src.tags(band_index) or {}
        description = _pick_first(tags, ["description", "DESCRIPTION", "band_description", "long_name"])
        if description:
            return description

        name = _pick_first(tags, ["band_name", "BAND_NAME", "bandname", "BANDNAME", "name", "NAME"])
        wavelength = _pick_first(tags, ["wavelength", "WAVELENGTH", "center_wavelength", "CENTRAL_WAVELENGTH"])
        nm = _format_nm(wavelength) if wavelength else None
        if name and nm:
            return f"Band {band_index:02d}: {name} [{nm} nm]"
        if name:
            return f"Band {band_index:02d}: {name}"
        if nm:
            return f"Band {band_index:02d}: [{nm} nm]"
    except Exception:
        pass

    # 3) GDAL band description/metadata
    try:
        band = gdal_ds.GetRasterBand(band_index)
        if band is not None:
            d = band.GetDescription()
            if d and str(d).strip():
                return str(d).strip()

            md = band.GetMetadata() or {}
            description = _pick_first(md, ["description", "DESCRIPTION", "band_description", "long_name"])
            if description:
                return description
            name = _pick_first(md, ["band_name", "BAND_NAME", "bandname", "BANDNAME", "name", "NAME"])
            wavelength = _pick_first(md, ["wavelength", "WAVELENGTH", "center_wavelength", "CENTRAL_WAVELENGTH"])
            nm = _format_nm(wavelength) if wavelength else None
            if name and nm:
                return f"Band {band_index:02d}: {name} [{nm} nm]"
            if name:
                return f"Band {band_index:02d}: {name}"
            if nm:
                return f"Band {band_index:02d}: [{nm} nm]"
    except Exception:
        pass

    return None


def _band_descriptions_for_selection(
    *, src: rasterio.io.DatasetReader, gdal_ds, selected_bands: list[int]
) -> list[str]:
    out: list[str] = []
    for b in selected_bands:
        d = _band_description_from_metadata(src=src, gdal_ds=gdal_ds, band_index=b)
        out.append(d if d else f"Band {b:02d}")
    return out

#sample data
# input_folder = '/home/laura/Documents/uas_data/Calperum/sampleData/site3_DD0012/inputs/predictors/tiles_multispectral'
# output_folder_5b = '/home/laura/Documents/uas_data/Calperum/sampleData/site3_DD0012/inputs/predictors/predictors_multispectral_5b/'

# Input and output folders
# site1_1 - supersite [MEDIUM]
#RES_01
input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_01/raw/tiles_multispectral_int16'
output_folder_5b_tif = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_01/stacked/tiles_multispectral_int16'
output_folder_5b_envi = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_01/stacked/tiles_multispectral_int16_envi'

#RES_05
# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/raw/tiles_multispectral_int16'
# output_folder_5b_tif = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/stacked/tiles_multispectral_int16'
# output_folder_5b_envi = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/predictors/tiles_3072/multispec/res_05/stacked/tiles_multispectral_int16_envi'


def _write_stacked_output(output_path: str, profile: dict, data_5b: list, out_descriptions: list[str]) -> None:
    with rasterio.open(output_path, 'w', **profile) as dst:
        for idx, data in enumerate(data_5b, start=1):
            dst.write(data, idx)
        dst.descriptions = tuple(out_descriptions)


# Check for directory existence, if not, create
os.makedirs(output_folder_5b_tif, exist_ok=True)
os.makedirs(output_folder_5b_envi, exist_ok=True)

# Keep the standard 5-band subset: Blue, Green, Red, Red edge, NIR.
bands_to_save_5b = [2, 4, 6, 8, 10]

# List all files in the input folder
file_list = os.listdir(input_folder)

for input_filename in file_list:
    try:
        input_path = os.path.join(input_folder, input_filename)

        with rasterio.open(input_path) as src:
            # Error check if raster file is not in expected format
            if src.count < len(bands_to_save_5b) or src.count < 5:
                print(f"Skipping {input_filename}: It does not meet band selection criteria.")
                continue
            
            profile = src.profile.copy()
            data_5b = [src.read(b) for b in bands_to_save_5b]
            gdal_ds = gdal.Open(input_path)
            out_descriptions = _band_descriptions_for_selection(
                src=src, gdal_ds=gdal_ds, selected_bands=bands_to_save_5b
            )

        tif_profile = profile.copy()
        tif_profile.update(count=len(data_5b), driver='GTiff')
        output_path_5b_tif = os.path.join(output_folder_5b_tif, input_filename)
        _write_stacked_output(output_path_5b_tif, tif_profile, data_5b, out_descriptions)

        envi_profile = profile.copy()
        envi_profile.update(count=len(data_5b), driver='ENVI')
        envi_filename = os.path.splitext(input_filename)[0] + '.dat'
        output_path_5b_envi = os.path.join(output_folder_5b_envi, envi_filename)
        _write_stacked_output(output_path_5b_envi, envi_profile, data_5b, out_descriptions)

        print(f"Saved 5-band TIFF and ENVI outputs for {input_filename}")
                

    except Exception as e:
        print(f"Error occurred with {input_filename}: {e}")

print("Raster band reduction and saving are complete.")

# %%
