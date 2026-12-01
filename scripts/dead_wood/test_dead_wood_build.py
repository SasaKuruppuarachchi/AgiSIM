"""Offline checks for the dead_wood converters; no Kit or GPU (pxr via Isaac Sim's bundled Python).

    python3 scripts/dead_wood/test_dead_wood_build.py
"""
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forest_fi"))
sys.path.insert(0, str(HERE))
from _isaacpy import bootstrap  # noqa: E402

if __name__ == "__main__":
    bootstrap()

import numpy as np  # noqa: E402


def write_3dgs_ply(path, n, rng):
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{k}" for k in range(45)] + [
        "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = rng.normal(size=(n, len(names))).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(
        f"property float {k}\n" for k in names) + "end_header\n"
    path.write_bytes(header.encode() + data.tobytes())
    return dict(zip(names, data.T))


def write_compressed_ply(path, positions, f_dc, opacity_sigmoid, log_scales):
    """Minimal PlayCanvas-style compressed PLY (one chunk per 256 Gaussians), as SuperSplat writes it."""
    n = len(positions)
    chunks = []
    vert = np.zeros(n, [("packed_position", "<u4"), ("packed_rotation", "<u4"), ("packed_scale", "<u4"),
                        ("packed_color", "<u4")])
    color = 0.5 + 0.28209479177387814 * f_dc

    def pack(v, lo, hi):
        t = np.clip((v - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
        return ((np.round(t[:, 0] * 2047).astype(np.uint32) << 21) | (np.round(t[:, 1] * 1023).astype(np.uint32) << 11)
                | np.round(t[:, 2] * 2047).astype(np.uint32))
    for c0 in range(0, n, 256):
        s = slice(c0, min(c0 + 256, n))
        lo, hi = positions[s].min(0), positions[s].max(0)
        slo, shi = log_scales[s].min(0), log_scales[s].max(0)
        clo, chi = color[s].min(0), color[s].max(0)
        chunks.append(np.concatenate([lo, hi, slo, shi, clo, chi]))
        vert["packed_position"][s] = pack(positions[s], lo, hi)
        vert["packed_scale"][s] = pack(log_scales[s], slo, shi)
        q = np.round(np.clip((color[s] - clo) / np.maximum(chi - clo, 1e-12), 0, 1) * 255).astype(np.uint32)
        a = np.round(opacity_sigmoid[s] * 255).astype(np.uint32)
        vert["packed_color"][s] = (q[:, 0] << 24) | (q[:, 1] << 16) | (q[:, 2] << 8) | a
    names = ["min_x", "min_y", "min_z", "max_x", "max_y", "max_z", "min_scale_x", "min_scale_y", "min_scale_z",
             "max_scale_x", "max_scale_y", "max_scale_z", "min_r", "min_g", "min_b", "max_r", "max_g", "max_b"]
    header = (f"ply\nformat binary_little_endian 1.0\nelement chunk {len(chunks)}\n"
              + "".join(f"property float {k}\n" for k in names)
              + f"element vertex {n}\n" + "".join(f"property uint {k}\n" for k in vert.dtype.names)
              + "end_header\n")
    path.write_bytes(header.encode() + np.asarray(chunks, "<f4").tobytes() + vert.tobytes())


class SplatTest(unittest.TestCase):
    def test_load_reorders_sh_and_quaternions(self):
        import splat_usd
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            raw = write_3dgs_ply(Path(d) / "s.ply", 50, rng)
            g = splat_usd.load_full_ply(Path(d) / "s.ply")
        np.testing.assert_allclose(g["sh"][:, 0, 1], raw["f_dc_1"])
        # PLY f_rest is channel-major: coefficient k of channel c is f_rest_{c*15+k}
        np.testing.assert_allclose(g["sh"][:, 1 + 4, 2], raw["f_rest_34"])
        np.testing.assert_allclose(g["sh"][:, 1 + 14, 0], raw["f_rest_14"])
        q = np.stack([raw["rot_1"], raw["rot_2"], raw["rot_3"], raw["rot_0"]], 1)
        np.testing.assert_allclose(g["orientations"], q / np.linalg.norm(q, axis=1, keepdims=True), rtol=1e-5)
        np.testing.assert_allclose(g["scales"][:, 2], np.exp(raw["scale_2"]), rtol=1e-5)
        np.testing.assert_allclose(g["opacities"], 1 / (1 + np.exp(-raw["opacity"].astype(float))), rtol=1e-5)

    def test_compressed_subset_is_recovered_at_full_precision(self):
        import splat_usd
        from plyio import read_elements
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as d:
            raw = write_3dgs_ply(Path(d) / "s.ply", 2000, rng)
            full = splat_usd.matching_features(read_elements(Path(d) / "s.ply")["vertex"])
            pick = np.sort(rng.choice(2000, 600, replace=False))
            write_compressed_ply(Path(d) / "c.ply", full["positions"][pick],
                                 np.stack([raw[f"f_dc_{i}"] for i in range(3)], 1)[pick],
                                 full["opacity"][pick], full["log_scales"][pick])
            idx, report = splat_usd.subset_indices(full, splat_usd.decode_compressed(Path(d) / "c.ply"))
        self.assertGreaterEqual(np.mean(idx == pick), 0.99, report)

    def test_usdz_has_the_rtx_particle_field_layout(self):
        import splat_usd
        from pxr import Usd
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            write_3dgs_ply(Path(d) / "s.ply", 40, rng)
            g = splat_usd.load_full_ply(Path(d) / "s.ply")
            info = splat_usd.write_particle_field_usdz(g, np.arange(40), str(Path(d) / "t.usdz"))
            stage = Usd.Stage.Open(info["path"])
            prim = stage.GetPrimAtPath("/World/gaussians")
            self.assertEqual(prim.GetTypeName(), "ParticleField3DGaussianSplat")
            self.assertEqual(len(prim.GetAttribute("positions").Get()), 40)
            sh = prim.GetAttribute("radiance:sphericalHarmonicsCoefficients")
            self.assertEqual(sh.GetMetadata("elementSize"), 16)
            self.assertEqual(len(sh.Get()), 40 * 16)
            q = prim.GetAttribute("orientations").Get()[0]
            self.assertAlmostEqual(q.GetReal(), float(g["orientations"][0, 3]), places=5)
            self.assertEqual(prim.GetAttribute("colorSpace:name").Get(), "srgb_rec709_display")


if __name__ == "__main__":
    unittest.main()
