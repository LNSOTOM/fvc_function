

# %%
import os
import numpy as np
import rasterio


def _env_str(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_int(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return int(default)
    return int(value)


def _env_list(name, default_values):
    value = os.getenv(name)
    if value is None or not value.strip():
        return list(default_values)
    return [item.strip() for item in value.split(",") if item.strip()]


DROP_LABEL = _env_int("DROP_LABEL", 3)
KEEP_LABELS = (0, 1, 2)
NO_DATA_VALUE = _env_int("NO_DATA_VALUE", -1)
OUTPUT_DTYPE = np.int8
OUTPUT_RASTERIO_DTYPE = rasterio.int8
SITE_ROOT = _env_str("SITE_ROOT", '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072')
INPUT_ROOT = _env_str("INPUT_ROOT", os.path.join(SITE_ROOT, 'raw', 'fvc_class'))
INPUT_FOLDER = _env_str("INPUT_FOLDER", os.path.join(INPUT_ROOT, 'annotation_raster_1cm_clean'))
OUTPUT_FOLDER = _env_str("OUTPUT_FOLDER", os.path.join(SITE_ROOT, 'mask_fvc_noshadow', 'annotation_raster_1cm_clean'))
INPUT_FILENAME_PREFIX = _env_str("INPUT_FILENAME_PREFIX", '')


def output_filename(filename):
    old_prefix = 'mask_fvc_3072'
    new_prefix = 'mask_tiles_multispectral'

    if not filename.startswith(old_prefix):
        return filename

    suffix = filename[len(old_prefix):]
    if suffix.startswith(('.', '_')):
        suffix = suffix[1:]
    if suffix:
        return f'{new_prefix}_{suffix}'
    return f'{new_prefix}.tif'


def label_counts(data, labels):
    return {label: int((data == label).sum()) for label in labels}

# Define paths
# FX10
# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/raw/fvc_class/downsample_10cm_mode_fx10_clean'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx10_clean'

# FX17#
# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/raw/fvc_class/downsample_10cm_mode_fx17_clean'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx17_clean'

# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_10cm_mode_fx17_clean'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/downsample_10cm_mode_fx17_clean'



# fx10-FX17#
# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/raw/fvc_class/downsample_10cm_mode_fx10_fx17_clean'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_clean/downsample_10cm_mode_fx10_fx17_clean'



# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/raw/fvc_class/annotation_raster_1cm/inference_1cm'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm/annotation_raster_1cm_clean'



# input_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/fvc_class/annotation_raster/inference_1cm'
# output_folder = '/data/calperumResearch/site1_1_DD0001/imagery/inputs/masks/tiles_3072/mask_fvc_noshadow/inference_1cm'

# input_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/raw/fvc_class/manual_gt_infer/downsample_5cm_mode_multispec'
# output_folder = '/media/laura/8402326D023263F8/calperumResearch/site1_1_DD0001/inputs/masks/tiles_3072/mask_fvc_noshadow/manual_gt_infer/downsample_5cm_mode_multispec'

def mask_file(input_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with rasterio.open(input_path) as src:
        mask = src.read(1, masked=False)
        profile = src.profile.copy()
        source_nodata = src.nodata
        input_counts = label_counts(mask, KEEP_LABELS + (DROP_LABEL, source_nodata))

        mask_data = np.full(mask.shape, NO_DATA_VALUE, dtype=OUTPUT_DTYPE)
        for label in KEEP_LABELS:
            mask_data[mask == label] = label
        if source_nodata is not None:
            mask_data[mask == source_nodata] = NO_DATA_VALUE
        mask_data[mask == DROP_LABEL] = NO_DATA_VALUE

        profile.update(dtype=OUTPUT_RASTERIO_DTYPE, nodata=NO_DATA_VALUE)

        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(mask_data, 1)

    print(f"Input counts 0/1/2/3/source_nodata: {input_counts}")
    print(f"Output counts nodata/0/1/2/3: {label_counts(mask_data, (NO_DATA_VALUE,) + KEEP_LABELS + (DROP_LABEL,))}")
    print(f"Masked class {DROP_LABEL} as int8 nodata ({NO_DATA_VALUE}) in: {output_path}")


def mask_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for filename in sorted(os.listdir(input_folder)):
        if not filename.endswith('.tif'):
            continue
        if INPUT_FILENAME_PREFIX and not filename.startswith(INPUT_FILENAME_PREFIX):
            continue

        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, output_filename(filename))

        mask_file(input_path, output_path)


if not os.path.isdir(INPUT_FOLDER):
    raise FileNotFoundError(f"Input folder not found: {INPUT_FOLDER}")

print("\nProcessing mask folder")
print(f"Input folder: {INPUT_FOLDER}")
print(f"Output folder: {OUTPUT_FOLDER}")
print(f"Input filename prefix: {INPUT_FILENAME_PREFIX}")
mask_folder(INPUT_FOLDER, OUTPUT_FOLDER)


# %%
