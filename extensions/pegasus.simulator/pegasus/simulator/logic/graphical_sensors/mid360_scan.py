"""Livox Mid-360 scan geometry as a compact two-motor model (NumPy only).

Every laser slot is 5 us; the four laser lines fire in turn (line = slot % 4). The beam direction is

    azimuth   = theta1 + A_line(theta1, theta2)
    elevation =          E_line(theta1, theta2)

with theta1 = 2 pi f1 t + phase1 (fast motor, 181.04 Hz) and theta2 = 2 pi f2 t + phase2 (slow motor, 9.84 Hz). A and E are
2-D Fourier series fitted to recordings of the AgiPix Mid-360 (mid360_scan.json). Unlike a replay there are no placeholder
directions: every slot has a direction, also where the real sensor got no return.
"""
import json
import os

import numpy as np

SLOT_NS = 5000
SLOTS_PER_SCAN = 20000
_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mid360_scan.json")


class Mid360Scan:
    """Beam directions of the sensor for any slot number."""

    def __init__(self, path=_JSON):
        with open(path) as stream:
            model = json.load(stream)
        self.f1, self.f2 = model["f1_hz"], model["f2_hz"]
        self.modes = np.array(model["modes"], dtype=float)
        self.const = np.radians(np.array(model["const_deg"]))  # [line][az, el]
        self.cos = np.radians(np.array(model["cos_deg"]))      # [line][az, el][mode]
        self.sin = np.radians(np.array(model["sin_deg"]))

    def closed_rates(self, states):
        """Motor rates nearest to the measured ones that make `states` scans of 0.1 s repeat without a seam."""
        span = states * 0.1
        return max(1, round(self.f1 * span)) / span, max(1, round(self.f2 * span)) / span

    def directions(self, slots, f1=None, f2=None, phase1=0.0, phase2=0.0):
        """Azimuth (counter-clockwise from +X, -180..180) and elevation in degrees for global slot numbers."""
        slots = np.asarray(slots, dtype=np.int64)
        t = slots * (SLOT_NS * 1e-9)
        theta1 = 2 * np.pi * (self.f1 if f1 is None else f1) * t + phase1
        theta2 = 2 * np.pi * (self.f2 if f2 is None else f2) * t + phase2
        azimuth, elevation = np.empty(slots.shape), np.empty(slots.shape)
        for line in range(4):
            sel = slots % 4 == line
            t1, t2 = theta1[sel], theta2[sel]
            a, e = np.full(t1.shape, self.const[line, 0]), np.full(t1.shape, self.const[line, 1])
            for k, (m, n) in enumerate(self.modes):
                c, s = np.cos(m * t1 + n * t2), np.sin(m * t1 + n * t2)
                a += self.cos[line, 0, k] * c + self.sin[line, 0, k] * s
                e += self.cos[line, 1, k] * c + self.sin[line, 1, k] * s
            azimuth[sel], elevation[sel] = t1 + a, e
        return (np.degrees(azimuth) + 180.0) % 360.0 - 180.0, np.degrees(elevation)

    def states(self, count):
        """Emitter states: azimuth and elevation arrays of shape (count, 20000), repeating seamlessly after `count` scans."""
        if count < 1:
            raise ValueError("count must be at least 1")
        f1, f2 = self.closed_rates(count) if count >= 30 else (self.f1, self.f2)  # short cycles would distort the rates
        az, el = self.directions(np.arange(count * SLOTS_PER_SCAN), f1, f2)
        return az.reshape(count, -1).astype(np.float32), el.reshape(count, -1).astype(np.float32)
