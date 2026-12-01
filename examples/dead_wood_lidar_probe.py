"""DEAD_WOOD sensor-split probe: what the AgiSIM Mid-360 RTX lidar and an RTX camera see.

Standalone Isaac Sim 6 (no PX4/ROS). Loads isaac_envs/dead_wood.usda, optionally overrides the
camera/lidar visibility primvars of the splat and the meshes, places the Mid-360 (AgiSIM mount: 45 deg
pitch, config "Mid_360") at one or more poses, and records:
  * every lidar return in world coordinates with the USD prim it hit (GMO objId -> StableIdMap),
    grouped as ground / trunks / dead_wood / rocks / soft (vegetation discs) / splat (Gaussians) / other;
  * one RGB image per camera view (same pose as the lidar, horizontal, and a fixed overview).

    ~/isaacsim/python.sh examples/dead_wood_lidar_probe.py --out DIR [--splat-flag secondary|hidecam|none]
        [--mesh-flag hidecam|none] [--no-splat] [--no-meshes] [--poses 'x,y,z;x,y,z'] [--frames 20]

Writes DIR/points.npz (xyz world, label index, frame, pose), DIR/summary.json, DIR/rgb_*.png.
Run one configuration per process; the RTX scene is not rebuilt between overrides.
"""
import argparse
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--world", type=Path, default=Path(__file__).resolve().parents[1] /
                    "extensions/pegasus.simulator/pegasus/simulator/assets/Worlds/isaac_envs/dead_wood.usda")
parser.add_argument("--splat-flag", choices=("asbuilt", "none", "secondary", "hidecam", "matte"), default="asbuilt")
parser.add_argument("--mesh-flag", choices=("asbuilt", "none", "hidecam"), default="asbuilt")
parser.add_argument("--splat-primvar", action="append", default=[],
                    help="extra primvar on the splat prims, name=value (bool 0/1 or float), e.g. doNotCastShadows=1")
parser.add_argument("--setting", action="append", default=[], help="carb setting path=value applied after load")
parser.add_argument("--splat-purpose", choices=("default", "render", "proxy", "guide"))
parser.add_argument("--splat-nvm", help="bind ParticleFieldEmissive.mdl with non-visual material base,coating,attributes")
parser.add_argument("--max-returns", type=int, help="override omni:sensor:Core:maxReturns (Mid_360 asset: 2)")
parser.add_argument("--no-splat", action="store_true")
parser.add_argument("--no-meshes", action="store_true")
parser.add_argument("--poses", default="0,0,1.5", help="lidar rig positions x,y,z;x,y,z;... (world frame)")
parser.add_argument("--yaw", type=float, default=0.0, help="rig yaw (deg) for lidar and camera")
parser.add_argument("--frames", type=int, default=20, help="GMO frames kept per pose")
parser.add_argument("--overview", default="-6,-8,6,2,4,1.5", help="eye x,y,z,target x,y,z of the overview camera")
parser.add_argument("--res", default="1280,720")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "enable_motion_bvh": False,
                     "extra_args": ["--/rtx-transient/stableIds/enabled=true"]})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from isaacsim.sensors.experimental.rtx import (  # noqa: E402
    parse_generic_model_output_data, parse_object_ids, parse_stable_id_map_data)

LABELS = ["ground", "trunks", "dead_wood", "rocks", "soft", "splat", "other", "unknown"]
LIDAR_ORI_WXYZ = (0.9238795, 0.0, 0.3826834, 0.0)  # examples/8_agipix.py lidar mount
LIDAR_TRANS = (0.0795, 0.0, 0.0323)


def label_of(path):
    if not path:
        return "unknown"
    if "/hard/ground" in path:
        return "ground"
    for name in ("trunks", "dead_wood", "rocks"):
        if f"/hard/objects/{name}" in path:
            return name
    if "/soft/" in path:
        return "soft"
    if "/splat/" in path:
        return "splat"
    return "other"


def set_primvar(prim, name, value):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(name, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(value)


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = omni.usd.get_context()
    ctx.open_stage(str(args.world))
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    root = "/World/dead_wood"
    splat_prims = [p for p in stage.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
    mesh_roots = [stage.GetPrimAtPath(root + "/hard"), stage.GetPrimAtPath(root + "/soft")]
    mesh_prims = [p for r in mesh_roots for p in Usd.PrimRange(r)
                  if p.IsA(UsdGeom.Mesh) and p.GetName() != "CatchFloor"]
    if args.no_splat:
        stage.GetPrimAtPath(root + "/splat").SetActive(False)
    if args.no_meshes:
        for r in mesh_roots:
            r.SetActive(False)
    if not args.no_splat:
        for p in splat_prims:
            if args.splat_flag == "none":
                set_primvar(p, "invisibleToSecondaryRays", False)
                set_primvar(p, "hideForCamera", False)
            elif args.splat_flag == "secondary":
                set_primvar(p, "invisibleToSecondaryRays", True)
            elif args.splat_flag == "hidecam":
                set_primvar(p, "invisibleToSecondaryRays", False)
                set_primvar(p, "hideForCamera", True)
            elif args.splat_flag == "matte":
                set_primvar(p, "invisibleToSecondaryRays", False)
                set_primvar(p, "isMatteObject", True)
    if args.splat_nvm:
        from pxr import UsdShade
        base, coating, attrs = (args.splat_nvm.split(",") + ["none", "none"])[:3]
        mat = UsdShade.Material.Define(stage, "/World/probe_looks/splat_nvm")
        sh = UsdShade.Shader.Define(stage, "/World/probe_looks/splat_nvm/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath("ParticleFieldEmissive.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("ParticleFieldEmissive", "mdl")
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        for prefix in ("omni:simready:nonvisual:", "inputs:nonvisual:"):
            mat.GetPrim().CreateAttribute(prefix + "base", Sdf.ValueTypeNames.Token).Set(base)
            mat.GetPrim().CreateAttribute(prefix + "coating", Sdf.ValueTypeNames.Token).Set(coating)
            mat.GetPrim().CreateAttribute(prefix + "attributes", Sdf.ValueTypeNames.Token).Set(attrs)
        for p in splat_prims:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat)
    if args.splat_purpose:
        for p in splat_prims:
            UsdGeom.Imageable(p).CreatePurposeAttr().Set(args.splat_purpose)
    for spec in args.splat_primvar:
        name, value = spec.split("=")
        for p in splat_prims:
            if "." in value:
                UsdGeom.PrimvarsAPI(p).CreatePrimvar(name, Sdf.ValueTypeNames.Float, UsdGeom.Tokens.constant).Set(float(value))
            else:
                set_primvar(p, name, bool(int(value)))
    for spec in args.setting:
        path, value = spec.split("=")
        settings = carb.settings.get_settings()
        if value in ("true", "false"):
            settings.set_bool(path, value == "true")
        elif "." in value:
            settings.set_float(path, float(value))
        else:
            settings.set_int(path, int(value))
    if not args.no_meshes:
        for p in mesh_prims:
            if args.mesh_flag == "none":
                set_primvar(p, "hideForCamera", False)
            elif args.mesh_flag == "hidecam":
                set_primvar(p, "hideForCamera", True)
    flags = {str(p.GetPath()): {a.GetName(): a.Get() for a in p.GetAttributes()
                                 if a.GetName() in ("primvars:hideForCamera", "primvars:invisibleToSecondaryRays",
                                                    "primvars:isMatteObject")
                                 or a.GetName().startswith("primvars:") and a.GetName()[9:] in
                                 [x.split("=")[0] for x in args.splat_primvar]}
             for p in splat_prims + mesh_prims if p.IsValid()}

    rig = UsdGeom.Xform.Define(stage, "/World/probe_rig")
    rig_t = rig.AddTranslateOp()
    rig_r = rig.AddRotateZOp()
    rig_r.Set(args.yaw)
    _, lidar = omni.kit.commands.execute(
        "IsaacSensorCreateRtxLidar", path="lidar", parent="/World/probe_rig", config="Mid_360",
        translation=LIDAR_TRANS, orientation=Gf.Quatd(*LIDAR_ORI_WXYZ))
    lidar.CreateAttribute("_replicator:rendervar:GenericModelOutput:channels",
                          Sdf.ValueTypeNames.StringArray, True).Set(["FULL"])
    if args.max_returns:
        lidar.GetAttribute("omni:sensor:Core:maxReturns").Set(args.max_returns)
    lidar_path = str(lidar.GetPath())
    w, h = map(int, args.res.split(","))
    cam = UsdGeom.Camera.Define(stage, "/World/probe_rig/cam")
    cam.CreateFocalLengthAttr(12.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * h / w)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500))
    # USD camera looks down -Z; turn it to look along +X (rig forward), Z up
    cam.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, -90))
    ov = [float(v) for v in args.overview.split(",")]
    ocam = UsdGeom.Camera.Define(stage, "/World/probe_overview")
    ocam.CreateFocalLengthAttr(14.0)
    ocam.CreateHorizontalApertureAttr(20.955)
    ocam.CreateVerticalApertureAttr(20.955 * h / w)
    ocam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500))
    ocam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*ov[:3]), Gf.Vec3d(*ov[3:]), Gf.Vec3d(0, 0, 1)).GetInverse())

    lidar_rp = rep.create.render_product(lidar_path, [1, 1], name="probe_lidar")
    gmo_ann = rep.annotators.get("GenericModelOutput")
    gmo_ann.attach(lidar_rp)
    sid_ann = rep.annotators.get("StableIdMap")
    sid_ann.attach(lidar_rp)
    cam_rp = rep.create.render_product(str(cam.GetPath()), (w, h), name="probe_cam")
    rgb = rep.annotators.get("rgb")
    rgb.attach(cam_rp)
    ov_rp = rep.create.render_product(str(ocam.GetPath()), (w, h), name="probe_overview")
    rgb_ov = rep.annotators.get("rgb")
    rgb_ov.attach(ov_rp)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    sid_map = {}
    all_xyz, all_lab, all_frame, all_pose = [], [], [], []
    per_pose = []
    for pi, pose in enumerate(args.poses.split(";")):
        pos = [float(v) for v in pose.split(",")]
        rig_t.Set(Gf.Vec3d(*pos))
        for _ in range(30):  # settle: render/stream the scene at this pose
            app.update()
        seen = set()
        frames = 0
        tries = 0
        counts = {k: 0 for k in LABELS}
        while frames < args.frames and tries < args.frames * 20:
            app.update()
            tries += 1
            sraw = sid_ann.get_data()
            if isinstance(sraw, dict):
                sraw = sraw.get("data")
            if sraw is not None and len(sraw):
                try:
                    sid_map.update(parse_stable_id_map_data(sraw))
                except Exception as e:  # noqa: BLE001
                    carb.log_warn(f"StableIdMap parse: {e}")
            raw = gmo_ann.get_data()
            if isinstance(raw, dict):
                raw = raw.get("data")
            if raw is None or not len(raw):
                continue
            g = parse_generic_model_output_data(raw)
            n = int(g.numElements)
            key = (int(g.timestampNs), int(g.frameId))
            if not n or key in seen:
                continue
            seen.add(key)
            coords = np.stack([g.x, g.y, g.z], 1).astype(np.float64)
            if int(g.elementsCoordsType) == 1:  # spherical: azimuth, elevation (deg), range
                az, el, r = np.radians(coords[:, 0]), np.radians(coords[:, 1]), coords[:, 2]
                coords = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
            ok = np.isfinite(coords).all(1) & (np.linalg.norm(coords, axis=1) > 0.05)
            # GMO points are in the sensor frame: lidar pose = rig translate * yaw * mount
            Rm = Rotation.from_quat([LIDAR_ORI_WXYZ[1], LIDAR_ORI_WXYZ[2], LIDAR_ORI_WXYZ[3], LIDAR_ORI_WXYZ[0]])
            Ry = Rotation.from_euler("z", args.yaw, degrees=True)
            world = Ry.apply(Rm.apply(coords) + np.array(LIDAR_TRANS)) + np.array(pos)
            ids = parse_object_ids(g.objId) if getattr(g, "objId", None) is not None and g.objId.size else [None] * n
            labs = np.array([LABELS.index(label_of(sid_map.get(i))) for i in ids], np.int8)
            all_xyz.append(world[ok].astype(np.float32))
            all_lab.append(labs[ok])
            all_frame.append(np.full(ok.sum(), frames, np.int16))
            all_pose.append(np.full(ok.sum(), pi, np.int16))
            for k in range(len(LABELS)):
                counts[LABELS[k]] += int((labs[ok] == k).sum())
            frames += 1
        img = rgb.get_data()
        if img is not None and np.asarray(img).size:
            Image.fromarray(np.asarray(img)[..., :3]).save(args.out / f"rgb_pose{pi}.png")
        per_pose.append(dict(pose=pos, frames=frames, updates=tries, counts=counts))
        print(f"PROBE pose {pos}: frames={frames} counts={counts}", flush=True)
    for _ in range(5):
        app.update()
    img = rgb_ov.get_data()
    if img is not None and np.asarray(img).size:
        Image.fromarray(np.asarray(img)[..., :3]).save(args.out / "rgb_overview.png")
    timeline.stop()
    np.savez_compressed(args.out / "points.npz", xyz=np.concatenate(all_xyz) if all_xyz else np.zeros((0, 3)),
                        label=np.concatenate(all_lab) if all_lab else np.zeros(0), labels=np.array(LABELS),
                        frame=np.concatenate(all_frame) if all_frame else np.zeros(0),
                        pose=np.concatenate(all_pose) if all_pose else np.zeros(0))
    summary = dict(args={k: str(v) for k, v in vars(args).items()}, flags=flags, per_pose=per_pose,
                   stable_ids=len(sid_map), hit_paths=sorted(set(sid_map.values()))[:50])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("PROBE_DONE", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    print("PROBE_FAILED", flush=True)
finally:
    app.close()
