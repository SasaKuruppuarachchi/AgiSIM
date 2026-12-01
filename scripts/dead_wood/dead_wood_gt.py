#!/usr/bin/env python3
"""Ground-truth voxel maps of DEAD_WOOD in the sim world frame (after the wrapper's recentring).

    python3 scripts/dead_wood/dead_wood_gt.py --out-dir <dir> [--res 0.1]

Reads the built layers (isaac_envs/dead_wood/dead_wood_{hard,soft}.usdc) and the recentring translate of
isaac_envs/dead_wood.usda, and writes AGVOXEL1 files (same format as scripts/forest_fi/forest_gt.py):
  dead_wood_gt.voxels      hard + soft meshes: everything the mesh lidar (DEAD_WOOD_MESH) can see
  dead_wood_hard.voxels    hard meshes only: what a vehicle can collide with
  dead_wood_trunks.voxels  trunks + dead wood (mapping metrics)
Soft discs are sampled at their four corners and centre (a disc is ~0.1-0.3 m, about one voxel).
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forest_fi"))
from _isaacpy import bootstrap  # noqa: E402

ENVS = HERE.parents[1] / "extensions/pegasus.simulator/pegasus/simulator/assets/Worlds/isaac_envs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", type=Path, default=ENVS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--res", type=float, default=0.1)
    a = ap.parse_args()
    bootstrap()
    import numpy as np
    from pxr import Usd, UsdGeom
    from forest_gt import pack, surface_samples, unpack, write_vox

    wrapper = (a.envs / "dead_wood.usda").read_text()
    t = re.search(r"xformOp:translate = \(([^)]*)\)", wrapper).group(1)
    offset = np.array([float(v) for v in t.split(",")])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    step = a.res / 5.0
    codes = {}
    for layer in ("hard", "soft"):
        stage = Usd.Stage.Open(str(a.envs / f"dead_wood/dead_wood_{layer}.usdc"))
        for p in stage.Traverse():
            if not p.IsA(UsdGeom.Mesh) or p.GetName() == "CatchFloor":
                continue
            mesh = UsdGeom.Mesh(p)
            V = np.asarray(mesh.GetPointsAttr().Get(), np.float64) + offset
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
            if (counts == 4).all():  # soft discs
                Q = V[idx.reshape(-1, 4)]
                S = np.concatenate([Q.reshape(-1, 3), Q.mean(1)])
            else:
                S = surface_samples(V, idx.reshape(-1, 3), step).astype(np.float64)
            codes[p.GetName()] = np.unique(pack(np.floor(S / a.res)))
            print(f"{layer}/{p.GetName()}: {len(codes[p.GetName()])} voxels", flush=True)
    src = dict(wrapper="dead_wood.usda", translate=offset.tolist(), sample_step_m=step,
               layers=["dead_wood/dead_wood_hard.usdc", "dead_wood/dead_wood_soft.usdc"])
    groups = {"gt": ("ground", "trunks", "dead_wood", "rocks", "vegetation"),
              "hard": ("ground", "trunks", "dead_wood", "rocks"), "trunks": ("trunks", "dead_wood")}
    content = {"gt": "hard (ground, trunks, dead wood, rocks) + soft vegetation discs: what the mesh lidar sees",
               "hard": "hard meshes only (colliders)", "trunks": "trunks + dead wood"}
    per = {k: int(len(v)) for k, v in codes.items()}
    for name, parts in groups.items():
        keys = unpack(np.unique(np.concatenate([codes[p] for p in parts])))
        write_vox(str(a.out_dir / f"dead_wood_{name}.voxels"), keys, a.res,
                  dict(source=src, content=content[name], voxels_per_mesh_before_union=per))
    (a.out_dir / "dead_wood_gt_summary.json").write_text(json.dumps(dict(res=a.res, per_mesh=per), indent=1))


if __name__ == "__main__":
    main()
