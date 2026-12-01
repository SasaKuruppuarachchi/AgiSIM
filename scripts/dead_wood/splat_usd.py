"""3DGS PLY -> USD ParticleField3DGaussianSplat (the layout Isaac Sim 6 RTX renders; hv22 is the reference).

Vectorised (numpy -> Vt.*Array.FromNumpy); the bundled omni.kit.converter.gsplat writes the same schema
with per-Gaussian Python loops, which is impractical at 15 M Gaussians.

Per prim: positions point3f[], orientations quatf[] (normalised), scales float3[] (exp of the PLY log
scales), opacities float[] (sigmoid of the PLY logits), radiance:sphericalHarmonicsDegree (3),
radiance:sphericalHarmonicsCoefficients float3[] elementSize 16 (DC first, then the PLY's channel-major
f_rest reordered coefficient-major), projectionModeHint/sortingModeHint/colorSpace:name as in hv22.
The RTX renderer only reads the float attributes (it reports the half variants as missing), so no half
precision. The renderer limit is < 2^24 Gaussians per prim; the git-LFS limit is < 2 GB per file
(236 B per Gaussian), so large splats are split into several prims, one .usdz each.

The PlayCanvas "compressed" PLYs of the delivery are subsets of the full PLY; decode_compressed_positions()
decodes them so that subset_indices() can select the same Gaussians at full precision.
"""
import os
import zipfile

import numpy as np

SH_C0 = 0.28209479177387814
BYTES_PER_GAUSSIAN = 12 + 16 + 12 + 4 + 16 * 12


def load_full_ply(path, indices=None):
    """Return dict of float32 arrays from a standard 3DGS PLY (SH degree 3), optionally a row subset."""
    from plyio import read_elements
    v = read_elements(path)["vertex"]
    if indices is not None:
        v = v[np.sort(indices)]
    else:
        v = np.asarray(v)
    rest = np.stack([v[f"f_rest_{k}"] for k in range(45)], 1).reshape(-1, 3, 15)  # channel-major
    sh = np.empty((len(v), 16, 3), np.float32)
    sh[:, 0] = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    sh[:, 1:] = rest.transpose(0, 2, 1)
    q = np.stack([v["rot_1"], v["rot_2"], v["rot_3"], v["rot_0"]], 1).astype(np.float32)  # (x,y,z,w)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return dict(
        positions=np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32),
        orientations=q,
        scales=np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)).astype(np.float32),
        opacities=(1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))).astype(np.float32),
        sh=sh,
    )


def decode_compressed(path):
    """Positions, sigmoid opacity, base colour and log-scales of a PlayCanvas/SuperSplat compressed PLY
    (256 Gaussians per chunk; position/scale 11-10-11 bit and colour/opacity 8-bit lerps per chunk)."""
    from plyio import read_elements
    d = read_elements(path)
    chunk, vert = d["chunk"], d["vertex"]
    c = np.arange(len(vert)) // 256

    def lerp111011(packed, names):
        p = packed.astype(np.uint32)
        t = np.stack([((p >> 21) & 0x7FF) / 2047.0, ((p >> 11) & 0x3FF) / 1023.0, (p & 0x7FF) / 2047.0], 1)
        lo = np.stack([chunk["min_" + n] for n in names], 1)[c]
        hi = np.stack([chunk["max_" + n] for n in names], 1)[c]
        return lo + t * (hi - lo), (hi - lo) / np.array([2047.0, 1023.0, 2047.0])

    pos, quant = lerp111011(vert["packed_position"], ("x", "y", "z"))
    log_scale, _ = lerp111011(vert["packed_scale"], ("scale_x", "scale_y", "scale_z"))
    col = vert["packed_color"].astype(np.uint32)
    t = np.stack([(col >> 24) & 0xFF, (col >> 16) & 0xFF, (col >> 8) & 0xFF], 1) / 255.0
    lo = np.stack([chunk["min_r"], chunk["min_g"], chunk["min_b"]], 1)[c]
    hi = np.stack([chunk["max_r"], chunk["max_g"], chunk["max_b"]], 1)[c]
    return dict(positions=pos, quant=quant, log_scales=log_scale, color=lo + t * (hi - lo),
                opacity=(col & 0xFF) / 255.0)


def subset_indices(full, comp, k=16):
    """Row of the full PLY for every compressed Gaussian: among the k nearest positions, the one whose
    base colour, log-scales and opacity match best. `full` holds positions, color, log_scales, opacity."""
    from scipy.spatial import cKDTree
    tree = cKDTree(full["positions"])
    dist, cand = tree.query(comp["positions"], k=k, workers=-1)
    cost = (np.abs(full["color"][cand] - comp["color"][:, None]).sum(-1) / 0.02
            + np.abs(full["log_scales"][cand] - comp["log_scales"][:, None]).sum(-1) / 0.05
            + np.abs(full["opacity"][cand] - comp["opacity"][:, None]) / 0.01
            + dist / (np.linalg.norm(comp["quant"], axis=1)[:, None] + 1e-6))
    best = np.argmin(cost, 1)
    rows = np.arange(len(best))
    idx, d = cand[rows, best], dist[rows, best]
    tol = 0.51 * np.linalg.norm(comp["quant"], axis=1) + 1e-5
    report = dict(n=int(len(idx)), unique=int(len(np.unique(idx))), within_quantisation=float(np.mean(d <= tol)),
                  colour_err_p99=float(np.percentile(np.abs(full["color"][idx] - comp["color"]).max(1), 99)),
                  opacity_err_p99=float(np.percentile(np.abs(full["opacity"][idx] - comp["opacity"]), 99)),
                  dist_p50=float(np.median(d)), dist_p99=float(np.percentile(d, 99)))
    return idx, report


def matching_features(vertex):
    """Features of full-PLY rows comparable with decode_compressed() output."""
    return dict(positions=np.stack([vertex["x"], vertex["y"], vertex["z"]], 1).astype(np.float64),
                color=0.5 + SH_C0 * np.stack([vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]], 1),
                log_scales=np.stack([vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], 1),
                opacity=1.0 / (1.0 + np.exp(-vertex["opacity"].astype(np.float64))))


def split_spatially(positions, parts):
    """Index arrays of `parts` roughly equal slabs along the longer horizontal axis (keeps BVHs compact)."""
    if parts == 1:
        return [np.arange(len(positions))]
    ext = np.percentile(positions[:, :2], 99, 0) - np.percentile(positions[:, :2], 1, 0)
    axis = int(np.argmax(ext))
    order = np.argsort(positions[:, axis], kind="stable")
    return [np.sort(chunk) for chunk in np.array_split(order, parts)]


def write_particle_field_usdz(data, idx, usdz_path, doc=""):
    """Write one ParticleField3DGaussianSplat (prim /World/gaussians) as an uncompressed, aligned usdz."""
    from pxr import Sdf, Usd, UsdGeom, Vt
    stem = os.path.splitext(usdz_path)[0]
    crate = stem + "_gaussians.usdc"
    top = stem + "_default.usda"
    layer = Sdf.Layer.CreateNew(crate)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    prim = stage.DefinePrim("/World/gaussians", "ParticleField3DGaussianSplat")
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["ColorSpaceAPI"]))
    T = Sdf.ValueTypeNames
    pos = np.ascontiguousarray(data["positions"][idx])

    def attr(name, typ, value, uniform=False):
        a = prim.CreateAttribute(name, typ, False, Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying)
        a.Set(value)
        return a

    attr("positions", T.Point3fArray, Vt.Vec3fArray.FromNumpy(pos))
    attr("orientations", T.QuatfArray, Vt.QuatfArray.FromNumpy(np.ascontiguousarray(data["orientations"][idx])))
    attr("scales", T.Float3Array, Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data["scales"][idx])))
    attr("opacities", T.FloatArray, Vt.FloatArray.FromNumpy(np.ascontiguousarray(data["opacities"][idx])))
    attr("radiance:sphericalHarmonicsDegree", T.Int, 3, uniform=True)
    sh = attr("radiance:sphericalHarmonicsCoefficients", T.Float3Array,
              Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data["sh"][idx].reshape(-1, 3))))
    sh.SetMetadata("elementSize", 16)
    attr("projectionModeHint", T.Token, "perspective", uniform=True)
    attr("sortingModeHint", T.Token, "cameraDistance", uniform=True)
    attr("colorSpace:name", T.Token, "srgb_rec709_display", uniform=True)
    attr("extent", T.Float3Array, Vt.Vec3fArray.FromNumpy(np.stack([pos.min(0), pos.max(0)]).astype(np.float32)))
    layer.Save()
    del stage, layer
    with open(top, "w") as f:
        f.write('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
                f'    doc = """{doc}"""\n)\n\n'
                'def Xform "World" (\n    prepend references = @gaussians.usdc@\n)\n{\n}\n')
    from pxr import Sdf as _Sdf  # ZipFileWriter keeps the 64-byte alignment usdz requires
    if os.path.exists(usdz_path):
        os.remove(usdz_path)
    writer = _Sdf.ZipFileWriter.CreateNew(usdz_path)
    writer.AddFile(top, "default.usda")
    writer.AddFile(crate, "gaussians.usdc")
    writer.Save()
    os.remove(top)
    os.remove(crate)
    with zipfile.ZipFile(usdz_path) as z:
        names = [i.filename for i in z.infolist()]
        assert names == ["default.usda", "gaussians.usdc"], names
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    return dict(path=usdz_path, gaussians=int(len(idx)), bytes=os.path.getsize(usdz_path),
                extent=[pos.min(0).tolist(), pos.max(0).tolist()])
