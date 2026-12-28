"""Rotor ground effect (no Isaac)."""
import json
import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from agipix_ground_effect import RADIUS, ROTORS, GroundEffect, attach, load, thrust_factors


def state(z=0.0914, v=(0, 0, 0), roll=0.0, p=(0, 0)):
    return types.SimpleNamespace(position=np.array([*p, z], float), linear_velocity=np.array(v, float),
                                 attitude=np.array([math.sin(roll / 2), 0, 0, math.cos(roll / 2)]))


def effect(**spec):
    e = GroundEffect(spec)
    e.raycast = lambda o, d, m: float(o[2]) if o[2] <= m else None  # floor at z = 0
    return e


T = [4.0] * 4


def torque_x(f):
    return float((ROTORS[:, 1] * f * 4.0).sum())


class GroundEffectTest(unittest.TestCase):
    def test_level_equals_the_published_quadrotor_equation(self):
        R, z, d, kb = .12, .24, .4, 2.0  # eq. (4), square quadrotor
        rotors = np.array([[0, 0, 0], [d, 0, 0], [0, d, 0], [d, d, 0]])
        b2 = 2 * d * d
        want = 1 / (1 - (R / 4 / z) ** 2 - R**2 * z / (d * d + 4 * z * z) ** 1.5 - R**2 / 2 * z / (b2 + 4 * z * z) ** 1.5
                    - 2 * R**2 * kb * z / (b2 + 4 * z * z) ** 1.5)
        np.testing.assert_allclose(thrust_factors([z] * 4, z, rotors, R, kb), want, rtol=1e-12)

    def test_agipix_numbers_and_decay(self):
        for z, want in ((.0914, 1.0736), (.1914, 1.0411), (.2914, 1.0244), (.5914, 1.0078)):
            np.testing.assert_allclose(effect().factors(state(z), T, .004), want, atol=2e-3)
        np.testing.assert_array_equal(effect().factors(state(1.3), T, .004), 1)
        np.testing.assert_allclose(effect(gain=3).factors(state(), T, .004), 1 + 3 * .0736, atol=2e-3)

    def test_forward_speed_weakens_it(self):
        still, moving = (effect().factors(state(v=(v, 0, 0)), T, .004)[0] for v in (0, 5))
        self.assertGreater(still, moving)
        self.assertGreater(moving, 1.04)

    def test_tilt_gives_a_levelling_torque_of_the_measured_size(self):
        for roll in (math.radians(10), -math.radians(10)):
            t = torque_x(effect().factors(state(.12, roll=roll), T, .004))
            self.assertLess(t * roll, 0)
            # Yang et al. fig. 6: up to 4.5e-3 N m per N at 7 inch radius, i.e. 1.6e-3 scaled to these rotors.
            self.assertTrue(2e-4 < abs(t) / 16 < 2e-3, t / 16)

    def test_edge_pushes_the_drone_off_the_surface(self):
        f = effect(voids=[{"min": [-1, 0], "max": [1, 1]}]).factors(state(p=(0, -.01)), T, .004)
        left = ROTORS[:, 1] > 0  # over the void
        self.assertGreater(f[~left].min(), f[left].max())
        self.assertGreater(torque_x(f), -1)
        self.assertLess(torque_x(f), 0)  # the supported (right) side is lifted: it rolls towards the void

    def test_attach_does_not_accumulate_and_moves_the_barometer(self):
        class Curve:
            force = [0.0] * 4

            def update(self, s, dt):
                self.force[:] = T
                return self.force, [1] * 4, 0.0
        baro = types.SimpleNamespace(sensor_type="Barometer",
                                     update=lambda s, dt: {"absolute_pressure": 1000., "pressure_altitude": 100.})
        config = types.SimpleNamespace(thrust_curve=Curve(), sensors=[baro])
        attach(config, effect(baro_pa=24))
        for _ in range(3):
            forces, _, _ = config.thrust_curve.update(state(), .004)
            np.testing.assert_allclose(forces, 4 * 1.0736, rtol=2e-3)
        data = baro.update(state(), .004)
        self.assertAlmostEqual(data["absolute_pressure"], 1000.24, places=2)
        self.assertAlmostEqual(data["pressure_altitude"], 98.0, places=1)

    def test_spec_checks_and_log(self):
        for bad in ({"gains": 1}, {"gain": -1}, {"radius": 0}, {"voids": [{"min": [0, 0], "max": [0, 1]}]}):
            with self.assertRaises(ValueError):
                GroundEffect(bad)
        self.assertEqual(load().gain, 1)
        with tempfile.TemporaryDirectory() as d:
            spec = Path(d, "g.json")
            spec.write_text(json.dumps({"log": str(Path(d, "g.csv"))}))
            e = load(spec)
            e.raycast = lambda *a: .1144
            for _ in range(50):
                e.factors(state(), T, .004)
            e.close()
            rows = np.genfromtxt(Path(d, "g.csv"), delimiter=",", names=True)
            self.assertEqual(len(rows), 10)
            np.testing.assert_allclose(rows["f0"], 1.0736, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
