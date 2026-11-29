import ctypes
import os
import sys
from pathlib import Path


def _infer_python_env_root() -> str | None:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and Path(conda_prefix, "lib").is_dir():
        return conda_prefix

    exe_path = Path(sys.executable).resolve()
    if exe_path.parent.name == "bin":
        candidate = exe_path.parent.parent
        if (candidate / "lib").is_dir():
            return str(candidate)

    return None


def _preload_env_shared_libs() -> None:
    env_root = _infer_python_env_root()
    if not env_root:
        return

    lib_dir = Path(env_root) / "lib"
    for lib_name in ("libjpeg.so.8", "libtiff.so.6"):
        lib_path = lib_dir / lib_name
        if not lib_path.exists():
            continue
        try:
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue


def import_rasterio_with_env_libs():
    _preload_env_shared_libs()
    import rasterio

    return rasterio