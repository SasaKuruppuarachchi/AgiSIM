"""Foot colliders: the sim Agipix rests at the real drone's height (no Isaac)."""
import re
import unittest
from pathlib import Path

import numpy as np

import agipix_feet as feet
from agipix_flow import FlowRangeEmulator, FlowRangeSettings, PX4_FLOW_PARAMS
from test_agipix_flow import flat_ground

DT = 0.004


class RestHeightTest(unittest.TestCase):
    def test_feet_bottom_on_the_real_floor_plane(self):
        self.assertAlmostEqual(feet.REST_HEIGHT, 0.0914, places=6)
        for x, y, z in feet.foot_centres():
            self.assertAlmostEqual(z - feet.FOOT_RADIUS, -0.0914, places=6)
            self.assertAlmostEqual(abs(x), 0.09884, places=5)
            self.assertAlmostEqual(abs(y), 0.1315, places=5)
        self.assertEqual(len({(np.sign(x), np.sign(y)) for x, y, _ in feet.foot_centres()}), 4)
        # 25.4 mm lower than the real drone before the feet.
        self.assertAlmostEqual(feet.REST_HEIGHT + feet.LEGACY_HULL_BOTTOM_Z, 0.0254, places=6)

    def test_feet_are_the_lowest_collider(self):
        # The hull (-0.066) and the lidar-cage hull (-0.0883) must stay above the floor when landed.
        self.assertLess(feet.FOOT_BOTTOM_Z, -0.0883)

    def test_spawn_settles_from_just_above_rest(self):
        self.assertGreater(feet.SPAWN_HEIGHT, feet.REST_HEIGHT)
        self.assertLess(feet.SPAWN_HEIGHT - feet.REST_HEIGHT, 0.01)

    def test_landed_sensor_gaps_match_the_cad(self):
        s = FlowRangeSettings()
        gap_flow, gap_range = feet.landed_sensor_heights([s.flow_position, s.range_position])
        self.assertAlmostEqual(gap_range, 0.010, places=4)     # user-measured ToF-face gap
        self.assertAlmostEqual(gap_flow, 0.0147, places=4)
        self.assertLess(max(gap_flow, gap_range), s.flow_min_distance)

    def test_min_rng_is_the_landed_imu_height(self):
        # EKF2 substitutes EKF2_MIN_RNG (range + lever arm = IMU height) while landed; the sim IMU is
        # at the body origin, so it must equal the rest height.
        self.assertAlmostEqual(float(PX4_FLOW_PARAMS["EKF2_MIN_RNG"]), feet.REST_HEIGHT, delta=0.001)
        s = FlowRangeSettings()
        lever = -s.range_position[2]
        self.assertAlmostEqual(feet.landed_sensor_heights([s.range_position])[0] + lever, feet.REST_HEIGHT, places=6)

    def test_emulator_on_the_feet_reads_the_real_gap(self):
        s = FlowRangeSettings(range_noise_m=0.0, range_noise_rel=0.0)
        flows, ranges = [], []
        e = FlowRangeEmulator(flat_ground(), flows.append, ranges.append, s)
        p = np.array([0.0, 0.0, feet.REST_HEIGHT])
        for k in range(251):
            e.step(k * DT, np.eye(3), p, np.zeros(3), np.zeros(3))
        self.assertTrue(ranges and all(r["current_distance"] == 1 and r["signal_quality"] == 100 for r in ranges))
        self.assertTrue(flows and all(m["quality"] == s.flow_quality_too_close for m in flows))
        self.assertAlmostEqual(e.ground_d, 0.0147, places=4)

    def test_rest_check(self):
        self.assertTrue(feet.check_rest_height(0.0915))
        self.assertFalse(feet.check_rest_height(0.066))
        self.assertFalse(feet.check_rest_height(float("nan")))


class CanonicalScriptTest(unittest.TestCase):
    def test_8_agipix_spawns_on_the_feet(self):
        source = Path(__file__).with_name("8_agipix.py").read_text()
        spawn = source[source.index("def _spawn_vehicle"):source.index("def _resolve_vehicle_material_assets")]
        self.assertIn("add_foot_colliders(", spawn)
        self.assertIn("[0.0, 0.0, SPAWN_HEIGHT]", spawn)
        self.assertIsNone(re.search(r"\[0\.0, 0\.0, 0\.07\]", spawn))


if __name__ == "__main__":
    unittest.main()
