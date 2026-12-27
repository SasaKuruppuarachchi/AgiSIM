"""Wind force field (no Isaac)."""
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from agipix_wind import WindDrag, WindField, load


def state(v=(0, 0, 0), p=(0, 0, 1), q=(0, 0, 0, 1)):
    return types.SimpleNamespace(position=np.array(p, float), attitude=np.array(q, float),
                                 linear_velocity=np.array(v, float))


class WindTest(unittest.TestCase):
    def test_still_air_equals_linear_drag(self):
        half = np.sqrt(.5)  # yawed 90 deg: world +y is body +x
        force = WindDrag({"drag": [.5, .3, 0]}).update(state((0, 2, 1), q=(0, 0, half, half)), .004)
        np.testing.assert_allclose(force, [-1, 0, 0], atol=1e-12)

    def test_wind_pushes_a_hovering_drone_and_vanishes_when_drifting_with_it(self):
        drag = WindDrag({"mean": [4, -2, 1]})
        np.testing.assert_allclose(drag.update(state(), .004), [2, -.6, .3])
        np.testing.assert_allclose(drag.update(state((4, -2, 1)), .004), 0, atol=1e-12)

    def test_gust_statistics_and_seed(self):
        def series(seed):
            f = WindField({"gust": {"std": [1.5, 1.5, .5], "tau": 1, "seed": seed}})
            return np.array([f.sample(np.zeros(3), 0, .02) for _ in range(100000)])
        a = series(3)
        np.testing.assert_allclose(a.std(0), [1.5, 1.5, .5], rtol=.1)
        self.assertAlmostEqual(np.corrcoef(a[:-50, 0], a[50:, 0])[0, 1], np.exp(-1), delta=.06)
        np.testing.assert_array_equal(a[:100], series(3)[:100])
        self.assertFalse(np.array_equal(a[:100], series(4)[:100]))

    def test_event_zone_and_ramp(self):
        f = WindField({"events": [{"t": 2, "duration": 1, "wind": [6, 0, 0], "period": 10}]})
        x = [f.sample(np.zeros(3), t, 0)[0] for t in (1.9, 2.5, 3.1, 12.5)]
        np.testing.assert_allclose(x, [0, 6, 0, 6], atol=1e-9)
        f = WindField({"zones": [{"min": [0, 0, 0], "max": [1, 1, 3], "wind": [0, 5, 0], "edge": .5}]})
        y = [f.sample(np.array(p, float), 0, 0)[1] for p in ((.5, .5, 1), (1.25, .5, 1), (2, .5, 1))]
        np.testing.assert_allclose(y, [5, 2.5, 0])
        f = WindField({"mean": [4, 0, 0], "start": 10, "ramp": 4})
        np.testing.assert_allclose([f.sample(np.zeros(3), t, 0)[0] for t in (9, 12, 20)], [0, 2, 4])

    def test_rejects_bad_specs(self):
        for spec in ({"men": [1, 0, 0]}, {"mean": [1, 0]}, {"gust": {"std": [1, 1, 1], "tau": 0}}, {"drag": [-1, 0, 0]},
                     {"events": [{"t": 0, "duration": 2, "period": 1, "wind": [1, 0, 0]}]},
                     {"zones": [{"min": [1, 0, 0], "max": [0, 1, 1], "wind": [1, 0, 0]}]}):
            with self.assertRaises(ValueError, msg=str(spec)):
                WindDrag(spec)

    def test_log(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wind.json"
            path.write_text(json.dumps({"mean": [2, 0, 0], "log": d + "/w.csv"}))
            drag = load(path)
            for _ in range(100):
                drag.update(state(), .004)
            drag.close()
            rows = np.genfromtxt(d + "/w.csv", delimiter=",", names=True)
            self.assertIn(len(rows), range(18, 23))
            self.assertAlmostEqual(rows["fx"][-1], 1.0)


if __name__ == "__main__":
    unittest.main()
