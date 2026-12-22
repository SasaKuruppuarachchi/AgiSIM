"""Mid_360_NR scan model and USD authoring: ~/isaacsim-6.3.0/python.sh -m pytest examples/test_mid360.py (needs pytest)."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "extensions/pegasus.simulator/pegasus/simulator/logic/graphical_sensors"))

from mid360_scan import SLOTS_PER_SCAN, Mid360Scan

SCAN = Mid360Scan()


def unit(az, el):
    az, el = np.radians(np.asarray(az, float)), np.radians(np.asarray(el, float))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def test_shape_range_and_type():
    az, el = SCAN.states(60)
    assert az.shape == el.shape == (60, SLOTS_PER_SCAN) and az.dtype == np.float32
    assert np.isfinite(az).all() and np.isfinite(el).all()
    assert az.min() >= -180 and az.max() < 180.001
    assert -7.5 < el.min() < -6.5 and 52 < el.max() < 53       # datasheet -7..52
    assert np.mean((el < -7) | (el > 52)) < 0.005


def test_line_order_matches_slot():
    """Lines differ by small, fixed offsets: a slot shifted by one belongs to another line."""
    az, el = SCAN.directions(np.arange(400))
    step = (np.diff(az)[::4] + 180) % 360 - 180
    assert 0 < np.median(np.abs(step)) < 5


def test_repeat_is_seamless_and_states_differ():
    f1, f2 = SCAN.closed_rates(60)
    assert abs(f1 / SCAN.f1 - 1) < 5e-4 and abs(f2 / SCAN.f2 - 1) < 5e-4
    n = 60 * SLOTS_PER_SCAN
    a, b = SCAN.directions(np.arange(200), f1, f2), SCAN.directions(np.arange(n, n + 200), f1, f2)
    assert np.abs(unit(*a) - unit(*b)).max() < 1e-6
    az, el = SCAN.states(60)
    angle = np.degrees(np.arccos(np.clip(np.sum(unit(az[0], el[0]) * unit(az[1], el[1]), -1), -1, 1)))
    assert np.median(angle) > 5


@pytest.mark.parametrize("states", [1, 10, 30, 60, 300])
def test_any_state_count(states):
    assert SCAN.states(states)[0].shape[0] == states


def test_fast_motor_turns_counter_clockwise():
    az, _ = SCAN.directions(np.arange(0, 4000, 4))
    step = (np.diff(az) + 180) % 360 - 180
    assert step.min() > 0 and 360 / step.mean() * 4 == pytest.approx(200000 / SCAN.f1, rel=0.02)


def test_coverage_grows():
    az, el = SCAN.states(60)
    cells = lambda k: len(np.unique(np.floor(az[:k] * 2).astype(int) * 1000 + np.floor(el[:k] * 2).astype(int)))
    assert cells(1) < 0.5 * cells(5)


def test_reference_directions():
    """Freeze the first slots: a change of the coefficients or the formula must be deliberate."""
    az, el = SCAN.directions(np.array([0, 1, 2, 3, 19999]))
    np.testing.assert_allclose(az, REF_AZ, atol=1e-3)
    np.testing.assert_allclose(el, REF_EL, atol=1e-3)


def test_usd_authoring():
    Usd = pytest.importorskip("pxr.Usd", reason="usd-core or a running Kit is needed")
    from mid360_profile import CORE, author_mid360
    stage = Usd.Stage.CreateInMemory()
    prim = author_mid360(stage, "/World/lidar", states=3)
    az, el = SCAN.states(3)
    assert prim.GetTypeName() == "OmniLidar"
    assert "OmniSensorGenericLidarCoreEmitterStateAPI:s003" in prim.GetPrimTypeInfo().GetAppliedAPISchemas()
    got = lambda n: np.array(prim.GetAttribute(CORE + "emitterState:s003:" + n).Get())
    np.testing.assert_array_equal(got("azimuthDeg"), -az[2])
    np.testing.assert_array_equal(got("elevationDeg"), el[2])
    assert got("fireTimeNs")[-1] == 99_995_000 and got("channelId")[0] == 1
    clean = author_mid360(stage, "/World/clean", states=1, noise=False)
    assert clean.GetAttribute(CORE + "rangeAccuracyM").Get() == 0


REF_AZ = [-0.428, -0.08, 0.2673, 0.6493, 41.9811]
REF_EL = [52.5871, 49.6156, 46.8988, 44.2339, 44.785]
