"""Point an environment at the local Isaac Sim asset pack.

hospital.usd and office_flt.usd store absolute paths into the asset pack of the PC they were made on
(/home/<user>/isaac_sim_assets/Assets/Isaac/6.0/...). Paths that do not exist here are redirected to our asset root.
Only the layer in memory changes; the file on disk is never saved.
"""
from pathlib import Path
import re

PACK_PATH = re.compile(r"^.+/Isaac/\d+(?:\.\d+)+/((?:Isaac|NVIDIA)/.+)$")


def local_asset_path(path, asset_root):
    """`path` unchanged if it exists or does not lie in an asset pack, else the same asset under `asset_root`."""
    match = PACK_PATH.match(path)
    if not match or Path(path).is_file():
        return path
    candidate = f"{str(asset_root).rstrip('/')}/{match.group(1)}"
    if "://" in str(asset_root) or Path(candidate).is_file():
        return candidate
    return path


def redirect_asset_paths(usd_file, asset_root):
    """Redirect the asset paths of `usd_file` before it is referenced. Returns (layer, changed); keep the layer alive."""
    from pxr import Sdf, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(usd_file))
    changed = 0

    def redirect(path):
        nonlocal changed
        new = local_asset_path(path, asset_root)
        changed += new != path
        return new

    if layer is not None and asset_root:
        UsdUtils.ModifyAssetPaths(layer, redirect)
    return layer, changed
