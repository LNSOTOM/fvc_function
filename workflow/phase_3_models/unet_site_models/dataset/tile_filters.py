import os
import re


_TRUTHY = {"1", "true", "yes", "y", "on"}


def extract_tile_id_from_path(path):
    stem = os.path.splitext(os.path.basename(str(path)))[0].lower()
    match = re.search(r'tiles_(?:multi|hyper)spectral_(\d+)', stem)
    if not match:
        return None
    return int(match.group(1))


def extract_subtile_key_from_path(path):
    """Return ``"109_r01_c02"`` for sub-tile images, ``None`` for full tiles."""
    stem = os.path.splitext(os.path.basename(str(path)))[0].lower()
    match = re.search(r'tiles_(?:multi|hyper)spectral_(\d+_r\d+_c\d+)', stem)
    if not match:
        return None
    return match.group(1)


def load_numeric_id_list(raw_ids="", ids_file="", default_ids_file=""):
    tile_ids = set()

    if raw_ids:
        for token in re.split(r"[\s,]+", raw_ids):
            if not token:
                continue
            tile_ids.add(int(token))

    resolved_ids_file = ids_file.strip() if ids_file else ""
    if not resolved_ids_file and default_ids_file and os.path.exists(default_ids_file):
        resolved_ids_file = default_ids_file

    if resolved_ids_file:
        with open(resolved_ids_file, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                for token in re.split(r"[\s,]+", line):
                    if not token:
                        continue
                    tile_ids.add(int(token))

    return tile_ids


def load_train_only_tile_ids(default_ids_file=None):
    if default_ids_file is None:
        import config_param

        default_ids_file = getattr(config_param, "DEFAULT_TRAIN_ONLY_TILE_IDS_FILE", "")

    return load_numeric_id_list(
        raw_ids=os.getenv("TRAIN_ONLY_TILE_IDS", "").strip(),
        ids_file=os.getenv("TRAIN_ONLY_TILE_IDS_FILE", "").strip(),
        default_ids_file=default_ids_file,
    )


def load_augmentation_excluded_tile_ids(default_ids_file=None):
    if default_ids_file is None:
        import config_param

        default_ids_file = getattr(config_param, "DEFAULT_TRAIN_ONLY_TILE_IDS_FILE", "")

    use_default_train_only = os.getenv("AUGMENT_EXCLUDE_USE_DEFAULT_TRAIN_ONLY", "0").strip().lower()
    effective_default_file = default_ids_file if use_default_train_only in _TRUTHY else ""

    return load_numeric_id_list(
        raw_ids=os.getenv("AUGMENT_EXCLUDE_TILE_IDS", "").strip(),
        ids_file=os.getenv("AUGMENT_EXCLUDE_TILE_IDS_FILE", "").strip(),
        default_ids_file=effective_default_file,
    )