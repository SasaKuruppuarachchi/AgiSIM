#!/usr/bin/env python3
"""Summarise dead_wood_lidar_probe.py runs: returns per surface, height-above-ground layers, splat/mesh
double returns, and top/side plots of one scan.

    python3 examples/dead_wood_lidar_report.py --out DIR RUN_DIR [RUN_DIR ...]

Heights above ground come from the hard ground mesh (isaac_envs/dead_wood/dead_wood_hard.usdc) in the sim
world frame. Layers: ground < 0.5 m, understory 0.5-3 m, mid 3-10 m, canopy > 10 m (the delivery README
does not state its bin edges, so its 17/17/31/23 % is a reference, not a like-for-like target).
A splat return counts as "on a mesh" when a GT mesh voxel (0.1 m, hard + soft) lies within 0.25 m.
"""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts/forest_fi"))
from _isaacpy import bootstrap  # noqa: E402

ENVS = HERE.parent / "extensions/pegasus.simulator/pegasus/simulator/assets/Worlds/isaac_envs"
EDGES = (-1e9, 0.5, 3.0, 10.0, 1e9)
LAYERS = ("ground", "understory", "mid", "canopy")
README = dict(sim=(17, 17, 31, 23), real=(18, 16, 37, 29))


def ground_lookup():
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.interpolate import LinearNDInterpolator  # noqa: F401  (grid is regular; nearest cell is enough)
    t = re.search(r"xformOp:translate = \(([^)]*)\)", (ENVS / "dead_wood.usda").read_text()).group(1)
    off = np.array([float(v) for v in t.split(",")])
    stage = Usd.Stage.Open(str(ENVS / "dead_wood/dead_wood_hard.usdc"))
    V = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath("/dead_wood_hard/ground")).GetPointsAttr().Get(), np.float64) + off
    x0, y0 = V[:, 0].min(), V[:, 1].min()
    ix = np.round((V[:, 0] - x0) / 0.2).astype(int)
    iy = np.round((V[:, 1] - y0) / 0.2).astype(int)
    H = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    H[iy, ix] = V[:, 2]

    def gz(x, y):
        i = np.clip(np.round((y - y0) / 0.2).astype(int), 0, H.shape[0] - 1)
        j = np.clip(np.round((x - x0) / 0.2).astype(int), 0, H.shape[1] - 1)
        return H[i, j]
    return gz


def mesh_voxels(path):
    import numpy as np
    with open(path, "rb") as f:
        assert f.read(8) == b"AGVOXEL1"
        res = float(np.frombuffer(f.read(8), np.float64)[0])
        n = int(np.frombuffer(f.read(8), np.uint64)[0])
        keys = np.frombuffer(f.read(12 * n), "<i4").reshape(-1, 3)
    from scipy.spatial import cKDTree
    return cKDTree((keys + 0.5) * res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gt-voxels", type=Path, help="dead_wood_gt.voxels (enables on-mesh / free-space split)")
    ap.add_argument("runs", nargs="+", type=Path)
    a = ap.parse_args()
    bootstrap()
    import numpy as np
    import matplotlib.pyplot as plt
    a.out.mkdir(parents=True, exist_ok=True)
    gz = ground_lookup()
    tree = mesh_voxels(a.gt_voxels) if a.gt_voxels else None
    report = {}
    for run in a.runs:
        z = np.load(run / "points.npz")
        xyz, lab, frame, pose = z["xyz"], z["label"], z["frame"], z["pose"]
        names = [str(n) for n in z["labels"]]
        summary = json.loads((run / "summary.json").read_text())
        poses = [p["pose"] for p in summary["per_pose"]]
        nframes = sum(p["frames"] for p in summary["per_pose"])
        hag = xyz[:, 2] - gz(xyz[:, 0], xyz[:, 1])
        surface = np.array([names[i] if names[i] != "unknown" else "splat" for i in lab])
        is_splat = surface == "splat"
        r = dict(frames=int(nframes), poses=len(poses), returns_per_frame=float(len(xyz) / max(nframes, 1)),
                 per_surface_per_frame={s: float((surface == s).sum() / max(nframes, 1))
                                        for s in ("ground", "trunks", "dead_wood", "rocks", "soft", "splat")})

        def layer_pct(mask):
            c = np.histogram(hag[mask], EDGES)[0]
            return dict(zip(LAYERS, (100 * c / max(c.sum(), 1)).round(1).tolist()))
        r["layers_all_pct"] = layer_pct(np.ones(len(xyz), bool))
        if is_splat.any() and (~is_splat).any():
            r["layers_mesh_pct"] = layer_pct(~is_splat)
            r["layers_splat_pct"] = layer_pct(is_splat)
        if tree is not None and is_splat.any():
            d, _ = tree.query(xyz[is_splat], k=1, distance_upper_bound=2.0, workers=-1)
            r["splat_returns_on_mesh_frac"] = float(np.mean(d <= 0.25))
            r["splat_returns_free_space_frac"] = float(np.mean(d > 0.25))
            r["splat_return_dist_to_mesh_p50_p90"] = [float(np.percentile(np.minimum(d, 2.0), q)) for q in (50, 90)]
        report[run.name] = r
        # plots of one scan (pose 0, first frame)
        sel = (pose == 0) & (frame == 0)
        colors = dict(ground="#8c6d46", trunks="#222222", dead_wood="#d08c2c", rocks="#888888",
                      soft="#2e9e44", splat="#d6336c")
        fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
        for s, c in colors.items():
            m = sel & (surface == s)
            if m.any():
                ax[0].scatter(xyz[m, 0], xyz[m, 1], s=0.6, c=c, label=f"{s} ({m.sum()})")
                ax[1].scatter(xyz[m, 0], xyz[m, 2], s=0.6, c=c)
        p0 = poses[0]
        ax[0].plot(p0[0], p0[1], "b^", ms=10)
        ax[1].plot(p0[0], p0[2], "b^", ms=10)
        ax[0].set_aspect("equal"); ax[0].set_title(f"{run.name}: top view, one 0.1 s scan at {p0}")
        ax[1].set_aspect("equal"); ax[1].set_title("side view (x-z)")
        ax[0].legend(markerscale=12, loc="upper right", fontsize=8)
        for x in ax:
            x.grid(alpha=0.3)
        ax[0].set_xlim(p0[0] - 25, p0[0] + 25); ax[0].set_ylim(p0[1] - 25, p0[1] + 25)
        ax[1].set_xlim(p0[0] - 25, p0[0] + 25); ax[1].set_ylim(p0[2] - 8, p0[2] + 20)
        plt.tight_layout()
        plt.savefig(a.out / f"scan_{run.name}.png", dpi=80)
        plt.close(fig)
    # layer bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    series = [("README sim discs", dict(zip(LAYERS, README["sim"]))), ("README real Mid-360", dict(zip(LAYERS, README["real"])))]
    series += [(k, v["layers_all_pct"]) for k, v in report.items()]
    w = 0.8 / len(series)
    for i, (name, v) in enumerate(series):
        ax.bar(np.arange(4) + i * w, [v[l] for l in LAYERS], w, label=name)
    ax.set_xticks(np.arange(4) + 0.4 - w / 2)
    ax.set_xticklabels(["ground\n< 0.5 m", "understory\n0.5-3 m", "mid\n3-10 m", "canopy\n> 10 m"])
    ax.set_ylabel("% of returns"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Returns per height-above-ground layer (README bins unknown: reference only)")
    plt.tight_layout(); plt.savefig(a.out / "layers.png", dpi=80)
    (a.out / "lidar_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
