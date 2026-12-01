"""dead_wood hard/soft PLY meshes -> USD crate layers.

HARD (dead_wood_hard.usdc): bare-earth ground + trunks / dead wood / rocks, triangle-mesh colliders
(PhysicsMeshCollisionAPI approximation "none", as the hv22 colliders), seen by the RTX lidar.
SOFT (dead_wood_soft.usdc): vegetation discs (one quad per splat Gaussian), no collision, seen by the
RTX lidar. Both carry primvars:hideForCamera = 1 (RTX "Invisible to Primary Ray": cameras do not see
them, RTX sensor rays still hit them -- verified in the dead_wood lidar check) and their delivery
vertex colours as displayColor, so turning hideForCamera off shows them for debugging.
A flat CatchFloor 10 m below the lowest ground (visibility invisible: physics only, neither cameras
nor lidar) stops a runaway vehicle that leaves the 71 x 72 m ground.
"""
import numpy as np

# hard_objects.ply vertex colours: the delivery's object classes
OBJECT_CLASSES = {(90, 60, 40): "trunks", (160, 110, 60): "dead_wood", (130, 130, 125): "rocks"}


def _mesh(stage, path, points, counts, indices, rgb, collider, double_sided, color_interp="vertex"):
    from pxr import Sdf, UsdGeom, UsdPhysics, Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    p = np.ascontiguousarray(points, np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(counts, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(indices.reshape(-1), np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([p.min(0), p.max(0)])))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(double_sided)
    color = mesh.CreateDisplayColorPrimvar(color_interp)
    color.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rgb, np.float32) / 255.0))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("hideForCamera", Sdf.ValueTypeNames.Bool,
                                            UsdGeom.Tokens.constant).Set(True)
    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
    return mesh


def _stage(path, root):
    from pxr import Sdf, Usd, UsdGeom
    layer = Sdf.Layer.CreateNew(path)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, "/" + root)
    stage.SetDefaultPrim(prim.GetPrim())
    return layer, stage


def _compact(v, f, rgb):
    used, inv = np.unique(f.reshape(-1), return_inverse=True)
    return v[used], inv.reshape(f.shape), rgb[used]


def build_hard(ground_ply, objects_ply, out_path):
    from plyio import read_trimesh
    from pxr import UsdGeom, UsdPhysics
    layer, stage = _stage(out_path, "dead_wood_hard")
    stats = {}
    gv, gf, gc = read_trimesh(ground_ply)
    _mesh(stage, "/dead_wood_hard/ground", gv, np.full(len(gf), 3), gf, gc, True, False)
    stats["ground"] = dict(vertices=len(gv), triangles=len(gf), z_min=float(gv[:, 2].min()))
    ov, of, oc = read_trimesh(objects_ply)
    face_class = [tuple(c) for c in oc[of[:, 0]]]
    UsdGeom.Xform.Define(stage, "/dead_wood_hard/objects")
    for color, name in OBJECT_CLASSES.items():
        sel = np.array([c == color for c in face_class])
        if not sel.any():
            continue
        v, f, c = _compact(ov, of[sel], oc)
        _mesh(stage, f"/dead_wood_hard/objects/{name}", v, np.full(len(f), 3), f, c, True, True)
        stats[name] = dict(vertices=len(v), triangles=len(f))
    unknown = len(face_class) - sum(s["triangles"] for k, s in stats.items() if k in OBJECT_CLASSES.values())
    if unknown:
        raise ValueError(f"{unknown} object triangles have an unknown class colour")
    z = float(gv[:, 2].min()) - 10.0
    lo, hi = gv.min(0) - 50.0, gv.max(0) + 50.0
    floor = UsdGeom.Mesh.Define(stage, "/dead_wood_hard/CatchFloor")
    floor.CreatePointsAttr([(lo[0], lo[1], z), (hi[0], lo[1], z), (hi[0], hi[1], z), (lo[0], hi[1], z)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateExtentAttr([(lo[0], lo[1], z), (hi[0], hi[1], z)])
    floor.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(floor.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
    stats["catch_floor_z"] = z
    layer.Save()
    return stats


def build_soft(soft_ply, out_path):
    """Soft discs are stored as the delivery's triangles re-joined into quads when every disc is a
    (a,b,c)+(a,c,d) triangle pair over 4 private vertices (smaller file, identical surface)."""
    from plyio import read_trimesh
    layer, stage = _stage(out_path, "dead_wood_soft")
    v, f, c = read_trimesh(soft_ply)
    quads = None
    if len(f) % 2 == 0 and len(v) == 2 * len(f):
        n = len(f) // 2  # the delivery lists every disc's first triangle, then every second triangle
        for t0, t1 in ((f[:n], f[n:]), (f[0::2], f[1::2])):
            if (t0[:, 0] == t1[:, 0]).all() and (t0[:, 2] == t1[:, 1]).all():
                quads = np.stack([t0[:, 0], t0[:, 1], t0[:, 2], t1[:, 2]], 1)
                break
    if quads is not None:
        # one colour per disc (all four corners share it): uniform (per-face) displayColor
        _mesh(stage, "/dead_wood_soft/vegetation", v, np.full(len(quads), 4), quads, c[quads[:, 0]], False, True,
              color_interp="uniform")
    else:
        _mesh(stage, "/dead_wood_soft/vegetation", v, np.full(len(f), 3), f, c, False, True)
    layer.Save()
    return dict(vertices=len(v), triangles=len(f), stored_as="quads" if quads is not None else "triangles",
                discs=len(quads) if quads is not None else None)
