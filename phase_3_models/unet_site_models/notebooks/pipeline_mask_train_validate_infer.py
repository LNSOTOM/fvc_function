#!/usr/bin/env python
# coding: utf-8

# # UNet Pipeline: Mask Preprocessing → Training → Validation → Inference
# 
# Covers all four stages in one notebook. Select your **run mode** in Section 1 and execute cells top to bottom.
# 
# | Mode | Heads active | Env flags |
# |------|-------------|----------|
# | `semantic` | FVC only | _(none)_ |
# | `structure` | FVC + structure type | `USE_STRUCTURE_HEAD=1` |
# | `instance` | FVC + center + offset | `USE_INSTANCE_HEAD=1` |
# | `all` | FVC + structure + instance | both flags |
# 

# ## 1 · Setup

# In[ ]:


import os
import sys
from pathlib import Path

# ── project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
print('Working directory:', os.getcwd())

# ── run mode ──────────────────────────────────────────────────────────────────
# Options: 'semantic' | 'structure' | 'instance' | 'all'
RUN_MODE = os.environ.get('RUN_MODE', 'all').lower()
if RUN_MODE not in {'semantic', 'structure', 'instance', 'all'}:
    raise ValueError(f'Unsupported RUN_MODE: {RUN_MODE!r}')

os.environ['USE_STRUCTURE_HEAD'] = '1' if RUN_MODE in ('structure', 'all') else '0'
os.environ['USE_INSTANCE_HEAD']  = '1' if RUN_MODE in ('instance',  'all') else '0'

print(f'Mode: {RUN_MODE}')
print(f'  USE_STRUCTURE_HEAD = {os.environ["USE_STRUCTURE_HEAD"]}')
print(f'  USE_INSTANCE_HEAD  = {os.environ["USE_INSTANCE_HEAD"]}')


# In[ ]:


import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio
import geopandas as gpd

import config_param
from model.unet_module import UNetModule
from model.unet_model_architecture import UNetModel
from dataset.calperum_dataset import CalperumDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
print('IN_CHANNELS:', config_param.IN_CHANNELS)
print('OUT_CHANNELS (FVC):', config_param.OUT_CHANNELS)


# ## 2 · Mask Preprocessing

# ### 2a · Inspect a tile's raw inputs
# Shows the FVC raster and structure raster for a chosen tile before any generation.

# In[ ]:


TILE_ID = 16   # change to any available tile ID

BASE = Path('/home/laura/Documents/uas_data/Calperum/randomSamplingData/site1_1_DD0001/inputs/masks/tiles_3072/raw')

fvc_path    = BASE / 'fvc_class/annotation_raster_5cm'    / f'mask_fvc_3072.{TILE_ID}.tif'
struct_path = BASE / 'structure_class/annotation_raster_5cm' / f'mask_structure_3072.{TILE_ID}.tif'
shp_path    = BASE / 'structure_class/annotations_shp'    / f'mask_fvc_3072.{TILE_ID}.shp'

FVC_LABELS    = {0:'BE', 1:'NPV', 2:'PV', 3:'SI', 4:'WI'}
FVC_COLORS    = ['#d4a373','#8d9e71','#4d7c42','#b0b8c1','#4a90d9']
STRUCTURE_TO_LIDAR = {
    'branch_stem_dead': 65,
    'branch_stem_standing': 65,
    'cwd': 65,
    'grass_hummock': 66,
    'grass_hummock_senescent': 66,
    'shrub': 67,
    'shrub_chenopod': 67,
    'shrub_chenopod_senescent': 67,
    'mallee': 68,
}
LIDAR_TO_MAPLIBRE = {65: 3, 66: 0, 67: 1, 68: 2}
STRUCT_LABELS = {65: 'Woody debris', 66: 'Hummock', 67: 'Shrub', 68: 'Mallee'}
STRUCT_COLORS = ['#8d6748', '#a8c66c', '#e07b4a', '#5e8c47']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, path, labels, colors, title in [
    (axes[0], fvc_path,    FVC_LABELS,    FVC_COLORS,    f'FVC mask — tile {TILE_ID}'),
]:
    if not path.exists():
        ax.set_title(f'{title}\n(file not found)')
        continue
    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
    cmap = plt.cm.colors.ListedColormap(colors)
    im = ax.imshow(arr, cmap=cmap, vmin=-0.5, vmax=len(labels)-0.5)
    patches = [mpatches.Patch(color=colors[i], label=f'{i}: {labels[i]}') for i in labels]
    ax.legend(handles=patches, loc='lower right', fontsize=8)
    ax.set_title(title)
    ax.axis('off')

if not struct_path.exists():
    axes[1].set_title(f'Structure mask — tile {TILE_ID}\n(file not found)')
else:
    with rasterio.open(struct_path) as src:
        structure_arr = src.read(1)
        structure_nodata = src.nodata
    if structure_nodata is not None:
        structure_arr = np.ma.masked_equal(structure_arr, structure_nodata)
    structure_cmap = plt.cm.colors.ListedColormap(STRUCT_COLORS)
    structure_cmap.set_bad(color='white')
    structure_norm = plt.cm.colors.BoundaryNorm([64.5, 65.5, 66.5, 67.5, 68.5], structure_cmap.N)
    axes[1].imshow(structure_arr, cmap=structure_cmap, norm=structure_norm)
    patches = [
        mpatches.Patch(
            color=STRUCT_COLORS[index],
            label=f'{code}: {label} (MapLibre {LIDAR_TO_MAPLIBRE[code]})',
        )
        for index, (code, label) in enumerate(STRUCT_LABELS.items())
    ]
    axes[1].legend(handles=patches, loc='lower right', fontsize=8)
    axes[1].set_title(f'Structure mask — tile {TILE_ID}')
    axes[1].axis('off')

plt.tight_layout()
plt.show()

if shp_path.exists():
    gdf = gpd.read_file(shp_path)
    print(f'Shapefile: {len(gdf)} individual plant polygons')
    gdf['lidar_classification'] = gdf['structure'].map(STRUCTURE_TO_LIDAR)
    gdf['structure_class'] = gdf['lidar_classification'].map(STRUCT_LABELS)
    unrecognized = gdf['structure_class'].isna()
    if unrecognized.any():
        print('Unrecognized structure labels:', sorted(gdf.loc[unrecognized, 'structure'].unique()))
    print(gdf['structure_class'].value_counts().reindex(STRUCT_LABELS.values(), fill_value=0).to_string())


# ### 2b · Generate instance targets
# Reads all 15 tile shapefiles and writes `center_3072.<id>.tif` and `offset_3072.<id>.tif`.
# **Skip this cell if already generated.**

# In[ ]:


center_dir = BASE / 'structure_class/instance_center_heatmap'
offset_dir = BASE / 'structure_class/instance_offset_map'
tile_ids = [path.stem.rsplit('.', 1)[-1] for path in (BASE / 'structure_class/annotations_shp').glob('*.shp')]
missing_target_ids = [
    tile_id for tile_id in tile_ids
    if not (center_dir / f'center_3072.{tile_id}.tif').exists()
    or not (offset_dir / f'offset_3072.{tile_id}.tif').exists()
]
already_done = bool(tile_ids) and not missing_target_ids

if RUN_MODE not in {'instance', 'all'}:
    print('Skipping instance-target generation outside instance modes.')
elif already_done:
    print(f'Instance targets already exist for all {len(tile_ids)} tiles. Skipping generation.')
else:
    print(f'Generating instance targets for {len(missing_target_ids)} missing tiles...')
    import subprocess, sys
    result = subprocess.run(
        [sys.executable, 'dataset/generate_instance_targets.py'],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print('STDERR:', result.stderr)


# ### 2c · Visualise generated instance targets

# In[ ]:


center_path = BASE / 'structure_class/instance_center_heatmap' / f'center_3072.{TILE_ID}.tif'
offset_path = BASE / 'structure_class/instance_offset_map'     / f'offset_3072.{TILE_ID}.tif'

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Structure mask
if struct_path.exists():
    with rasterio.open(struct_path) as src:
        s = src.read(1)
        structure_nodata = src.nodata
    if structure_nodata is not None:
        s = np.ma.masked_equal(s, structure_nodata)
    axes[0].imshow(s, cmap=structure_cmap, norm=structure_norm)
    axes[0].set_title(f'Structure classes (65-68) — tile {TILE_ID}')
    axes[0].axis('off')

# Center heatmap
if center_path.exists():
    with rasterio.open(center_path) as src:
        c = src.read(1)
    axes[1].imshow(c, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title(f'Center heatmap — tile {TILE_ID}\n(peaks = plant centers)')
    axes[1].axis('off')
else:
    axes[1].set_title('Center heatmap not found — run 2b first')

# Offset magnitude
if offset_path.exists():
    with rasterio.open(offset_path) as src:
        off = src.read()  # (2, H, W)
    mag = np.sqrt(off[0]**2 + off[1]**2)
    axes[2].imshow(mag, cmap='viridis')
    axes[2].set_title(f'Offset magnitude — tile {TILE_ID}\n(distance in pixels to center)')
    axes[2].axis('off')
else:
    axes[2].set_title('Offset map not found — run 2b first')

plt.tight_layout()
plt.show()


# ## 3 · Training

# Training is launched as a subprocess so it inherits the environment variables set in Section 1.
# Logs and checkpoints go to `config_param.CHECKPOINT_DIR`.

# In[ ]:


# Preview the command that will be run
flags = []
if os.environ.get('USE_STRUCTURE_HEAD') == '1': flags.append('USE_STRUCTURE_HEAD=1')
if os.environ.get('USE_INSTANCE_HEAD')  == '1': flags.append('USE_INSTANCE_HEAD=1')
cmd = ' '.join(flags + ['python main_site_specific_models.py'])
print('Command to run:')
print(f'  {cmd}')
print()
print('Checkpoint dir:', config_param.CHECKPOINT_DIR)


# In[ ]:


# ── Uncomment to run training inline (streams output to notebook) ─────────────
# import subprocess, sys
# env = {**os.environ}
# proc = subprocess.Popen(
#     [sys.executable, 'main_site_specific_models.py'],
#     env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
# )
# for line in proc.stdout:
#     print(line, end='')
# proc.wait()
# print('Exit code:', proc.returncode)

print('Training cell is commented out — uncomment to run.')
print('Or launch from terminal with the command shown above.')


# ## 4 · Validation

# In[ ]:


import glob

# ── find best checkpoint ───────────────────────────────────────────────────────
CHECKPOINT_DIR = config_param.CHECKPOINT_DIR
BLOCK = 0  # which CV block to evaluate

best_file = os.path.join(CHECKPOINT_DIR, 'best_model_paths_and_validation_losses.txt')
checkpoint_path = None

if os.path.exists(best_file):
    import re
    with open(best_file) as f:
        for line in f:
            m = re.search(r'block[_ ]?0.*?:\s*(.+?\.pth)', line, re.IGNORECASE)
            if m and os.path.exists(m.group(1).strip()):
                checkpoint_path = m.group(1).strip()
                break

if checkpoint_path is None:
    candidates = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, f'block_{BLOCK}_epoch_*.pth')))
    checkpoint_path = candidates[-1] if candidates else None

if checkpoint_path:
    print('Checkpoint:', checkpoint_path)
else:
    print('No checkpoint found in', CHECKPOINT_DIR)
    print('Train first (Section 3) or set CHECKPOINT_DIR in config_param.py')


# In[ ]:


if checkpoint_path:
    model = UNetModule()
    state = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state.get('state_dict', state))
    model.eval().to(DEVICE)
    print('Model loaded.')
    
    # quick sanity: count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Parameters: {n_params:,}')
    active_heads = []
    if model.use_structure_head: active_heads.append('structure')
    if model.use_instance_head:  active_heads.append('instance (center+offset)')
    print('Active heads:', active_heads if active_heads else ['FVC semantic only'])


# In[ ]:


if checkpoint_path:
    from torchmetrics import JaccardIndex
    import torchmetrics
    from dataset.data_loaders_fold_blockcross_subsampling import combine_and_process_paths, block_cross_validation, get_dataset_splits

    val_loader = model.val_dataloader()

    fvc_iou   = JaccardIndex(task='multiclass', num_classes=config_param.OUT_CHANNELS, ignore_index=-1, average='none').to(DEVICE)
    fvc_f1    = torchmetrics.F1Score(task='multiclass', num_classes=config_param.OUT_CHANNELS, ignore_index=-1, average='none').to(DEVICE)

    all_losses = []
    with torch.no_grad():
        for batch in val_loader:
            imgs, masks = batch[0].to(DEVICE), batch[1].to(DEVICE)
            out = model(imgs)
            sem = out[0] if isinstance(out, tuple) else out
            preds = torch.argmax(sem, dim=1)
            loss = model.criterion(sem, masks.squeeze(1).long())
            all_losses.append(loss.item())
            fvc_iou(preds, masks.squeeze(1))
            fvc_f1(preds, masks.squeeze(1))

    iou_per_class = fvc_iou.compute().cpu().numpy()
    f1_per_class  = fvc_f1.compute().cpu().numpy()
    fvc_names = list(config_param.CLASS_LABELS.keys()) if hasattr(config_param, 'CLASS_LABELS') else [str(i) for i in range(config_param.OUT_CHANNELS)]

    print(f'Val loss: {np.mean(all_losses):.4f}')
    print(f'Mean IoU: {np.nanmean(iou_per_class):.4f}')
    print()
    print(f'{"Class":<14} {"IoU":>8} {"F1":>8}')
    print('-' * 32)
    for i, name in enumerate(fvc_names[:len(iou_per_class)]):
        print(f'{name:<14} {iou_per_class[i]:>8.4f} {f1_per_class[i]:>8.4f}')


# In[ ]:


# ── Per-class IoU bar chart ───────────────────────────────────────────────────
if checkpoint_path:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(iou_per_class))
    bars = ax.bar(x, iou_per_class, color=FVC_COLORS[:len(iou_per_class)])
    ax.set_xticks(x)
    ax.set_xticklabels(fvc_names[:len(iou_per_class)])
    ax.set_ylabel('IoU')
    ax.set_ylim(0, 1)
    ax.set_title(f'FVC IoU per class — val set (mode: {RUN_MODE})')
    ax.axhline(np.nanmean(iou_per_class), color='black', linestyle='--', label=f'mean={np.nanmean(iou_per_class):.3f}')
    ax.legend()
    plt.tight_layout()
    plt.show()


# ## 5 · Inference on a single tile

# In[ ]:


from dataset.image_preprocessing import load_raw_multispectral_image
from scipy.ndimage import maximum_filter, label as scipy_label

# ── pick a tile image ─────────────────────────────────────────────────────────
# Update IMAGE_FOLDER if needed; uses config_param default
IMAGE_FOLDER = config_param.IMAGE_FOLDER[0]
import glob as _glob
image_files = sorted(_glob.glob(os.path.join(IMAGE_FOLDER, '*.tif')))
print(f'Found {len(image_files)} image tiles in {IMAGE_FOLDER}')

INFER_TILE = image_files[0] if image_files else None
if INFER_TILE:
    print('Inference tile:', os.path.basename(INFER_TILE))


# In[ ]:


fvc_pred = struct_pred = center_pred = offset_pred = None

if INFER_TILE and checkpoint_path:
    image, profile = load_raw_multispectral_image(
        INFER_TILE,
        target_channels=config_param.IN_CHANNELS,
        selected_band_indices=config_param.SELECTED_BAND_INDICES,
    )
    img_tensor = torch.from_numpy(image).float().unsqueeze(0).to(DEVICE)  # (1, C, H, W)
    print('Input shape:', img_tensor.shape)

    with torch.no_grad():
        out = model(img_tensor)

    # Unpack outputs
    if isinstance(out, tuple) and len(out) == 4:
        sem_logits, struct_logits, pred_center, pred_offset = out
    elif isinstance(out, tuple) and len(out) == 3:
        sem_logits, pred_center, pred_offset = out
        struct_logits = None
    elif isinstance(out, tuple) and len(out) == 2:
        sem_logits, struct_logits = out
        pred_center, pred_offset = None, None
    else:
        sem_logits = out
        struct_logits = pred_center = pred_offset = None

    fvc_pred    = torch.argmax(sem_logits, dim=1).squeeze(0).cpu().numpy()
    struct_pred = torch.argmax(struct_logits, dim=1).squeeze(0).cpu().numpy() if struct_logits is not None else None
    center_pred = pred_center.squeeze().cpu().numpy() if pred_center is not None else None
    offset_pred = pred_offset.squeeze(0).cpu().numpy() if pred_offset is not None else None  # (2, H, W)

    print('FVC pred shape:', fvc_pred.shape)
    print('Unique FVC classes predicted:', np.unique(fvc_pred))


# In[ ]:


if INFER_TILE and checkpoint_path:
    n_panels = 2 + (1 if struct_pred is not None else 0) + (2 if center_pred is not None else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    ax_idx = 0

    # RGB preview (bands 2,1,0 for RGB if available)
    rgb_bands = [2, 1, 0] if image.shape[0] >= 3 else [0, 0, 0]
    rgb = image[rgb_bands].transpose(1, 2, 0).astype(np.float32)
    rgb = (rgb - rgb.min()) / (rgb.ptp() + 1e-8)
    axes[ax_idx].imshow(rgb.clip(0, 1))
    axes[ax_idx].set_title('Image (RGB)')
    axes[ax_idx].axis('off')
    ax_idx += 1

    # FVC prediction
    cmap_fvc = plt.cm.colors.ListedColormap(FVC_COLORS[:config_param.OUT_CHANNELS])
    axes[ax_idx].imshow(fvc_pred, cmap=cmap_fvc, vmin=0, vmax=config_param.OUT_CHANNELS - 1)
    patches = [mpatches.Patch(color=FVC_COLORS[i], label=f'{i}:{list(config_param.CLASS_LABELS.keys())[i]}') for i in range(min(config_param.OUT_CHANNELS, len(FVC_COLORS)))]
    axes[ax_idx].legend(handles=patches, loc='lower right', fontsize=7)
    axes[ax_idx].set_title('FVC prediction')
    axes[ax_idx].axis('off')
    ax_idx += 1

    # Structure prediction
    if struct_pred is not None:
        cmap_struct = plt.cm.colors.ListedColormap(STRUCT_COLORS)
        axes[ax_idx].imshow(struct_pred, cmap=cmap_struct, vmin=0, vmax=4)
        s_patches = [mpatches.Patch(color=STRUCT_COLORS[i], label=STRUCT_LABELS[i]) for i in range(5)]
        axes[ax_idx].legend(handles=s_patches, loc='lower right', fontsize=7)
        axes[ax_idx].set_title('Structure prediction')
        axes[ax_idx].axis('off')
        ax_idx += 1

    # Center heatmap
    if center_pred is not None:
        axes[ax_idx].imshow(center_pred, cmap='hot', vmin=0, vmax=1)
        axes[ax_idx].set_title('Center heatmap')
        axes[ax_idx].axis('off')
        ax_idx += 1

    # Offset magnitude
    if offset_pred is not None:
        mag = np.sqrt(offset_pred[0]**2 + offset_pred[1]**2)
        axes[ax_idx].imshow(mag, cmap='viridis')
        axes[ax_idx].set_title('Offset magnitude (px to center)')
        axes[ax_idx].axis('off')

    plt.suptitle(f'Inference — {os.path.basename(INFER_TILE)} — mode: {RUN_MODE}', y=1.01)
    plt.tight_layout()
    plt.show()


# ### 5b · Instance post-processing (mode `instance` or `all` only)
# Detect plant centers from heatmap peaks, then group pixels to nearest center using the offset map.

# In[ ]:


def detect_peaks(heatmap, threshold=0.3, min_distance=5):
    """Return (row, col) for each detected plant center peak."""
    local_max = maximum_filter(heatmap, size=min_distance)
    peaks_mask = (heatmap == local_max) & (heatmap >= threshold)
    rows, cols = np.where(peaks_mask)
    return list(zip(rows.tolist(), cols.tolist()))


def group_by_nearest_center(offset_map, centers):
    """Assign each pixel to its nearest center via offset vectors.
    offset_map: (2, H, W) — band0=dx (col), band1=dy (row)
    centers: list of (row, col) tuples
    Returns instance_map (H, W) int — 0=background, 1..N=instance IDs
    """
    H, W = offset_map.shape[1], offset_map.shape[2]
    rows_grid, cols_grid = np.mgrid[0:H, 0:W]  # pixel coordinates

    # predicted center for each pixel
    pred_center_row = rows_grid + offset_map[1]  # row + dy
    pred_center_col = cols_grid + offset_map[0]  # col + dx

    if not centers:
        return np.zeros((H, W), dtype=np.int32)

    centers_arr = np.array(centers, dtype=np.float32)  # (N, 2)
    # distance from each pixel's predicted center to each detected peak
    dist_r = pred_center_row[:, :, None] - centers_arr[:, 0]  # (H, W, N)
    dist_c = pred_center_col[:, :, None] - centers_arr[:, 1]  # (H, W, N)
    dist   = np.sqrt(dist_r**2 + dist_c**2)                   # (H, W, N)
    instance_map = dist.argmin(axis=2).astype(np.int32) + 1   # 1-indexed
    return instance_map


if center_pred is not None and offset_pred is not None:
    PEAK_THRESHOLD = 0.3  # adjust: lower = more instances detected
    MIN_DISTANCE   = 7    # minimum pixels between two peaks

    centers = detect_peaks(center_pred, threshold=PEAK_THRESHOLD, min_distance=MIN_DISTANCE)
    print(f'Detected {len(centers)} plant centers (threshold={PEAK_THRESHOLD})')

    instance_map = group_by_nearest_center(offset_pred, centers)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(center_pred, cmap='hot', vmin=0, vmax=1)
    rows_px = [c[0] for c in centers]
    cols_px = [c[1] for c in centers]
    axes[0].scatter(cols_px, rows_px, s=10, c='cyan', linewidths=0.5, edgecolors='white')
    axes[0].set_title(f'Detected centers ({len(centers)} plants)')
    axes[0].axis('off')

    axes[1].imshow(instance_map, cmap='nipy_spectral')
    axes[1].set_title('Instance map (each colour = one plant)')
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
else:
    if RUN_MODE in {'instance', 'all'}:
        print('Instance inference did not run: provide both a checkpoint and an input tile.')
    else:
        print('Instance heads not active — set RUN_MODE to "instance" or "all".')

