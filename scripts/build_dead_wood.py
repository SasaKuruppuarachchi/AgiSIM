#!/usr/bin/env python3
"""Build the DEAD_WOOD world (isaac_envs/dead_wood.usda + dead_wood/) from the raw delivery.

Raw delivery (kept out of the pushed tree, e.g. isaac_envs/archive/dead_wood_sim/):
  splat/dead_wood_15M.ply (+ 6M/3M PlayCanvas-compressed subsets), mesh_hard/{hard_ground,hard_objects}.ply,
  mesh_soft/soft_lidar.ply; one frame (metres, Z up) for all of them.

Sensor split (the delivery's intent): cameras see only the Gaussian splat; the RTX lidar sees only the
meshes (hard + soft); physics uses only the hard meshes.
  * meshes: primvars:hideForCamera = 1 ("Invisible to Primary Ray"): not rendered by cameras, still hit
            by the RTX lidar. Hard meshes carry triangle-mesh colliders; soft discs have no collision.
            They still block the dome light's shadow rays for the Gaussians (splat ~5x darker), so the
            splat world's DomeLight excludes them by shadow linking. doNotCastShadows is not the fix:
            with hideForCamera it removes the meshes from the lidar too; invisibleToSecondaryRays makes
            them camera-visible again (2026-11-25 check).
  * splat:  Isaac Sim 6.0.1 has no per-sensor visibility for ParticleField Gaussians: hideForCamera hides
            them from cameras AND the lidar; invisibleToSecondaryRays, doNotCastShadows, holdoutObject,
            isMatteObject, isVolume, ghostFactor, omni:rtx:skip, purpose and a non-visual material change
            nothing for the lidar (dead_wood lidar check, 2026-11-24). So two wrappers are written:
      dead_wood.usda       DEAD_WOOD: cameras see the splat; the lidar sees the meshes AND the Gaussians
                           (Gaussians in front of a mesh take that beam's return).
      dead_wood_mesh.usda  DEAD_WOOD_MESH: no splat; the lidar sees exactly the meshes (the delivery's lidar
                           model); cameras see the meshes in their delivery colours; motion BVH can stay on.
The spawn column is moved to the origin with its ground at z = 0 (default (17.5, -1.5): open sky, flat
splat-measured ground, >= 3 m from the nearest trunk).

    python3 scripts/build_dead_wood.py --raw <isaac_envs>/archive/dead_wood_sim --splat 6M
    python3 scripts/build_dead_wood.py --raw ... --splat 15M --only splat   # other densities for comparison

The 6M/3M splats take the Gaussians of the compressed subsets at full precision from the 15M PLY.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "forest_fi"))
sys.path.insert(0, str(HERE / "dead_wood"))
from _isaacpy import bootstrap  # noqa: E402

ENVS = HERE.parent / "extensions/pegasus.simulator/pegasus/simulator/assets/Worlds/isaac_envs"
GIT_LFS_LIMIT = 2_000_000_000
SPAWN_XY = (17.5, -1.5)


def log(message):
    print(f"[dead_wood {time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def build_splat(raw, out_dir, density, parts=None):
    import numpy as np
    import splat_usd
    from plyio import read_elements
    full_ply = raw / "splat/dead_wood_15M.ply"
    report = dict(source=full_ply.name, density=density)
    if density == "15M":
        indices = None
        count = len(read_elements(full_ply)["vertex"])
    else:
        vertex = read_elements(full_ply)["vertex"]
        comp = splat_usd.decode_compressed(raw / f"splat/dead_wood_{density}_compressed.ply")
        idx, report["subset_match"] = splat_usd.subset_indices(splat_usd.matching_features(vertex), comp)
        indices = np.unique(idx)
        count = len(indices)
        log(f"{density}: {count:,} unique Gaussians matched in the 15M PLY {report['subset_match']}")
    data = splat_usd.load_full_ply(full_ply, indices)
    parts = parts or max(1, int(np.ceil(count * splat_usd.BYTES_PER_GAUSSIAN / (0.9 * GIT_LFS_LIMIT))))
    files = []
    for k, idx in enumerate(splat_usd.split_spatially(data["positions"], parts)):
        name = f"dead_wood_splat_{density}" + (f"_part{k}" if parts > 1 else "") + ".usdz"
        log(f"writing {name}: {len(idx):,} Gaussians")
        info = splat_usd.write_particle_field_usdz(
            data, idx, str(out_dir / name),
            doc=f"dead_wood Gaussian splat, {density} density, part {k + 1}/{parts}; scene frame (m, Z up)")
        if info["bytes"] >= GIT_LFS_LIMIT:
            raise RuntimeError(f"{name} is {info['bytes']} B, over the 2 GB git-LFS limit")
        files.append(info)
    report.update(gaussians=int(count), parts=parts, files=files)
    return report


def spawn_column(raw, xy):
    """Ground height under the spawn (mean of ground vertices within 0.35 m) and object clearance."""
    import numpy as np
    from plyio import read_trimesh
    gv, _, _ = read_trimesh(raw / "mesh_hard/hard_ground.ply")
    d = np.hypot(gv[:, 0] - xy[0], gv[:, 1] - xy[1])
    near = gv[d < 0.35]
    patch = gv[d < 1.0]
    ov, _, oc = read_trimesh(raw / "mesh_hard/hard_objects.ply")
    od = np.hypot(ov[:, 0] - xy[0], ov[:, 1] - xy[1])
    return dict(xy=list(xy), ground_z=float(near[:, 2].mean()),
                ground_relief_1m=float(patch[:, 2].max() - patch[:, 2].min()),
                nearest_object_m=float(od.min()),
                nearest_trunk_m=float(od[(oc == (90, 60, 40)).all(1)].min()))


WRAPPER = '''#usda 1.0
(
    defaultPrim = "World"
    doc = """Sim-ready wrapper for the dead_wood forest (dead_wood/), built by AgiSIM scripts/build_dead_wood.py.
    Frame: the spawn column ({sx}, {sy}) of the dead_wood scene frame (metres, Z up) is moved to the origin
    and its ground (z = {gz:.3f}) to z = 0; open sky above, nearest trunk {trunk:.1f} m.
{split}"""
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def Xform "dead_wood"
    {{
        double3 xformOp:translate = ({tx}, {ty}, {tz})
        uniform token[] xformOpOrder = ["xformOp:translate"]

{splat_block}
        # HARD: triangle colliders, lidar-visible (ground, trunks, dead wood, rocks; invisible CatchFloor).
        def Xform "hard" (
            prepend references = @./dead_wood/dead_wood_hard.usdc@
        )
        {{
{hard_over}
        }}

        # SOFT: vegetation discs, lidar-visible, no collision.
        def Xform "soft" (
            prepend references = @./dead_wood/dead_wood_soft.usdc@
        )
        {{
{soft_over}
        }}
    }}

{dome}
}}
'''
DOME = """    def DomeLight "DomeLight"
    {
        float inputs:intensity = 1000
    }"""
# The RTX renderer shades the Gaussians with the dome light and traces their shadow rays against the
# meshes even though hideForCamera keeps the meshes out of the image: with the meshes in the shadow set the
# splat renders ~5x darker (ground blocks the lower hemisphere, vegetation discs most of the rest) and
# mesh-shaped dark patches appear (2026-11-25 check). Shadow linking drops the meshes from the dome's
# shadow rays only: camera images are pixel-identical to the splat alone, lidar hits are unchanged.
DOME_SPLAT = """    def DomeLight "DomeLight" (
        prepend apiSchemas = ["ShadowAPI"]
    )
    {
        float inputs:intensity = 1000
        bool collection:shadowLink:includeRoot = 1
        rel collection:shadowLink:excludes = [</World/dead_wood/hard>, </World/dead_wood/soft>]
    }"""

SPLAT_PRIM = '''            def Xform "{name}" (
                prepend payload = @./dead_wood/{file}@
            )
            {{
            }}'''


SPLIT_SPLAT = """    Sensor split: cameras see the Gaussian splat ({density}, {gaussians:,} Gaussians); the meshes carry
    primvars:hideForCamera (cameras do not render them, the RTX lidar does). The RTX lidar ALSO returns hits on
    the Gaussians (Isaac Sim 6.0.1 has no lidar-only visibility switch for ParticleField prims); for the
    delivery's mesh-only lidar use dead_wood_mesh.usda (DEAD_WOOD_MESH). Physics uses only the hard meshes.
    The dome light's shadow link excludes the meshes: hidden meshes would otherwise shadow the Gaussians
    (splat ~5x darker, mesh-shaped dark patches). Rendering needs motion BVH disabled
    ("Gaussians do not support motion BVH")."""
SPLIT_MESH = """    Mesh-only variant of dead_wood.usda (DEAD_WOOD_MESH): no Gaussian splat, so the RTX lidar sees exactly the
    hard + soft meshes (the delivery's lidar model) and cameras see the meshes in their delivery colours
    (hideForCamera overridden off). Physics uses only the hard meshes. Works with motion BVH on."""
SPLAT_BLOCK = """        # Gaussian splat (ParticleField3DGaussianSplat, radiance baked in).
        def Xform "splat"
        {{
{splat_prims}
        }}
"""
CAMERA_VISIBLE = """            over "{name}"
            {{
                bool primvars:hideForCamera = 0 (
                    interpolation = "constant"
                )
            }}"""


def write_wrapper(out_usda, splat, spawn, mesh_only=False):
    common = dict(sx=spawn["xy"][0], sy=spawn["xy"][1], gz=spawn["ground_z"], trunk=spawn["nearest_trunk_m"],
                  tx=-spawn["xy"][0], ty=-spawn["xy"][1], tz=round(-spawn["ground_z"], 4))
    if mesh_only:
        objects = "\n".join("    " + line if line else line for line in "\n\n".join(
            CAMERA_VISIBLE.format(name=n) for n in ("trunks", "dead_wood", "rocks")).split("\n"))
        text = WRAPPER.format(split=SPLIT_MESH, splat_block="",
                              hard_over=CAMERA_VISIBLE.format(name="ground") + '\n\n            over "objects"\n'
                              "            {\n" + objects + "\n            }",
                              soft_over=CAMERA_VISIBLE.format(name="vegetation"), dome=DOME, **common)
    else:
        prims = "\n\n".join(SPLAT_PRIM.format(name=f"part{k}", file=Path(f["path"]).name)
                             for k, f in enumerate(splat["files"]))
        text = WRAPPER.format(split=SPLIT_SPLAT.format(density=splat["density"], gaussians=splat["gaussians"]),
                              splat_block=SPLAT_BLOCK.format(splat_prims=prims), hard_over="", soft_over="",
                              dome=DOME_SPLAT, **common)
    out_usda.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=ENVS / "archive/dead_wood_sim", help="raw delivery folder")
    parser.add_argument("--envs", type=Path, default=ENVS, help="isaac_envs root (wrapper + dead_wood/ go here)")
    parser.add_argument("--splat", choices=("3M", "6M", "15M"), default="6M")
    parser.add_argument("--parts", type=int, help="splat files (default: as few as fit under 2 GB each)")
    parser.add_argument("--splat-dir", type=Path, help="write the splat here instead (density comparisons)")
    parser.add_argument("--only", choices=("splat", "meshes", "wrapper"), action="append")
    parser.add_argument("--spawn", type=float, nargs=2, default=SPAWN_XY)
    args = parser.parse_args()
    bootstrap()
    raw, envs = args.raw.resolve(), args.envs.resolve()
    out = envs / "dead_wood"
    out.mkdir(exist_ok=True)
    steps = set(args.only or ("splat", "meshes", "wrapper"))
    manifest_path = out / "build_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if "splat" in steps:
        splat_dir = (args.splat_dir or out).resolve()
        splat_dir.mkdir(parents=True, exist_ok=True)
        report = build_splat(raw, splat_dir, args.splat, args.parts)
        if args.splat_dir:
            log(json.dumps(report, indent=1))
            steps.discard("wrapper")
        else:
            manifest["splat"] = report
    if "meshes" in steps:
        import meshes
        log("hard meshes")
        manifest["hard"] = meshes.build_hard(raw / "mesh_hard/hard_ground.ply", raw / "mesh_hard/hard_objects.ply",
                                             str(out / "dead_wood_hard.usdc"))
        log("soft mesh")
        manifest["soft"] = meshes.build_soft(raw / "mesh_soft/soft_lidar.ply", str(out / "dead_wood_soft.usdc"))
    if "wrapper" in steps:
        manifest["spawn"] = spawn_column(raw, tuple(args.spawn))
        write_wrapper(envs / "dead_wood.usda", manifest["splat"], manifest["spawn"])
        write_wrapper(envs / "dead_wood_mesh.usda", None, manifest["spawn"], mesh_only=True)
        manifest["source_sha256"] = {str(p.relative_to(raw)): sha256(p) for p in sorted(raw.rglob("*.ply"))}
        manifest["built"] = {f.name: dict(bytes=f.stat().st_size) for f in sorted(out.iterdir())
                             if f.suffix in (".usdz", ".usdc")}
        log(f"spawn {manifest['spawn']}")
    for f in manifest.get("splat", {}).get("files", []):
        f["path"] = Path(f["path"]).name  # no workstation paths in the pushed manifest
    manifest_path.write_text(json.dumps(manifest, indent=1))
    log("done")


if __name__ == "__main__":
    main()
