import argparse
from pathlib import Path

import numpy as np
import rasterio


def _t_identity(array):
    return array


def _t_rot90(array):
    return np.rot90(array, 1, axes=(-2, -1) if array.ndim == 3 else (0, 1))


def _t_rot180(array):
    return np.rot90(array, 2, axes=(-2, -1) if array.ndim == 3 else (0, 1))


def _t_rot270(array):
    return np.rot90(array, 3, axes=(-2, -1) if array.ndim == 3 else (0, 1))


def _t_hflip(array):
    return np.flip(array, axis=-1 if array.ndim == 3 else 1)


def _t_vflip(array):
    return np.flip(array, axis=-2 if array.ndim == 3 else 0)


def _t_hflip_rot90(array):
    return _t_rot90(_t_hflip(array))


def _t_vflip_rot90(array):
    return _t_rot90(_t_vflip(array))


TRANSFORMS = {
    "identity": _t_identity,
    "rot90": _t_rot90,
    "rot180": _t_rot180,
    "rot270": _t_rot270,
    "hflip": _t_hflip,
    "vflip": _t_vflip,
    "hflip_rot90": _t_hflip_rot90,
    "vflip_rot90": _t_vflip_rot90,
}


def _load_image(path):
    with rasterio.open(path) as src:
        return src.read()


def _load_mask(path):
    with rasterio.open(path) as src:
        return src.read(1)


def _image_score(source_image, augmented_image):
    band = source_image[0].astype(np.float64)
    aug_band = augmented_image[0].astype(np.float64)
    valid = np.isfinite(band) & np.isfinite(aug_band)
    if valid.sum() == 0:
        return float("-inf")

    x = band[valid]
    y = aug_band[valid]
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    if denom == 0:
        return float("-inf")
    return float((x * y).sum() / denom)


def _mask_score(source_mask, augmented_mask):
    valid = (source_mask != -1) & (augmented_mask != -1)
    if valid.sum() == 0:
        return float("-inf")
    return float((source_mask[valid] == augmented_mask[valid]).mean())


def _best_transform(source_array, augmented_array, scorer):
    return max(
        ((name, scorer(transform(source_array), augmented_array)) for name, transform in TRANSFORMS.items()),
        key=lambda item: item[1],
    )


def _iter_augmented_pairs(aug_root):
    for block_dir in sorted(p for p in aug_root.iterdir() if p.is_dir() and p.name.startswith("block")):
        image_dir = block_dir / "predictor_10b"
        mask_dir = block_dir / "mask_fvc"
        if not image_dir.exists() or not mask_dir.exists():
            continue

        for image_path in sorted(
            p for p in image_dir.iterdir() if p.suffix.lower() in {".dat", ".img", ".tif", ".tiff"}
        ):
            stem_parts = image_path.stem.split("_", 1)
            if len(stem_parts) != 2:
                continue

            aug_prefix, source_stem = stem_parts
            source_image_name = source_stem + image_path.suffix
            source_mask_name = f"mask_{source_stem}.tif"
            augmented_mask_name = f"{aug_prefix}_mask_{source_stem}.tif"

            yield block_dir.name, image_path, mask_dir / augmented_mask_name, source_image_name, source_mask_name


def main():
    parser = argparse.ArgumentParser(
        description="Verify that augmented predictors and masks received the same spatial transform."
    )
    parser.add_argument("--subsample-image-dir", required=True)
    parser.add_argument("--subsample-mask-dir", required=True)
    parser.add_argument("--aug-root", required=True)
    args = parser.parse_args()

    subsample_image_dir = Path(args.subsample_image_dir)
    subsample_mask_dir = Path(args.subsample_mask_dir)
    aug_root = Path(args.aug_root)

    checked = 0
    mismatches = []
    missing = []

    for block_name, augmented_image_path, augmented_mask_path, source_image_name, source_mask_name in _iter_augmented_pairs(aug_root):
        source_image_path = subsample_image_dir / source_image_name
        source_mask_path = subsample_mask_dir / source_mask_name

        if not augmented_mask_path.exists() or not source_image_path.exists() or not source_mask_path.exists():
            missing.append(
                {
                    "block": block_name,
                    "augmented_image": str(augmented_image_path),
                    "augmented_mask": str(augmented_mask_path),
                    "source_image": str(source_image_path),
                    "source_mask": str(source_mask_path),
                }
            )
            continue

        source_image = _load_image(source_image_path)
        augmented_image = _load_image(augmented_image_path)
        source_mask = _load_mask(source_mask_path)
        augmented_mask = _load_mask(augmented_mask_path)

        image_best = _best_transform(source_image, augmented_image, _image_score)
        mask_best = _best_transform(source_mask, augmented_mask, _mask_score)

        checked += 1
        if image_best[0] != mask_best[0]:
            mismatches.append(
                {
                    "block": block_name,
                    "augmented_image": str(augmented_image_path),
                    "augmented_mask": str(augmented_mask_path),
                    "image_best": image_best,
                    "mask_best": mask_best,
                }
            )

    print(f"checked_pairs={checked}")
    print(f"missing_pairs={len(missing)}")
    print(f"transform_mismatches={len(mismatches)}")

    if missing:
        print("\nMissing files:")
        for item in missing[:20]:
            print(item)

    if mismatches:
        print("\nTransform mismatches:")
        for item in mismatches[:20]:
            print(item)
    else:
        print("\nAll checked augmented predictor/mask pairs share the same inferred spatial transform.")


if __name__ == "__main__":
    main()