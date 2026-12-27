"""Wind force field for AgiSIM flights (--wind FILE.json). Unset (the default): still air, nothing changes.

Isaac Sim 6.3 ships no PhysX force-field extension, so the field acts through the vehicle's drag model:
F_body = -D * R^T * (v - w(x, t)), i.e. the drag of the air-relative velocity. w is the sum of

  mean        [x, y, z] m/s, world ENU, everywhere
  gust        {"std": [x, y, z] m/s, "tau": s, "seed": n}: random gusts (Ornstein-Uhlenbeck per axis)
  events      [{"t": s, "duration": s, "wind": [x, y, z], "period": s (optional)}]: 1-cos gusts
  zones       [{"min": [x, y, z], "max": [x, y, z], "wind": [x, y, z], "edge": m}]: local fields (draft through a
              doorway, fan). Full strength inside the box, fading to 0 over "edge" metres outside it.

Times count from the start of the simulation; "start"/"ramp" (s) fade the whole field in. Vehicle options:
  drag        [x, y, z] N/(m/s), body axes (default 0.5, 0.3, 0.3; still air uses 0.5, 0.3, 0)
  cp          [x, y, z] m, centre of pressure in the body frame: wind then also tilts the drone (default 0)
  log         CSV written at 50 Hz: wall time, sim time, position, wind, force (world)
"""
import json
import math
import time
from pathlib import Path

import numpy as np

KEYS = {"mean", "gust", "events", "zones", "start", "ramp", "drag", "cp", "log", "note"}


def _vec(value, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f"wind: {name} needs three finite numbers, got {value!r}")
    return out


class WindField:
    """w(x, t) in world ENU [m/s]. sample() advances the random gust, so call it once per physics step."""

    def __init__(self, spec):
        unknown = set(spec) - KEYS
        if unknown:
            raise ValueError(f"wind: unknown keys {sorted(unknown)}; known: {sorted(KEYS)}")
        self.mean = _vec(spec.get("mean", (0, 0, 0)), "mean")
        gust = spec.get("gust") or {}
        self.gust_std = _vec(gust.get("std", (0, 0, 0)), "gust.std")
        self.gust_tau = float(gust.get("tau", 1.0))
        self._rng = np.random.default_rng(int(gust.get("seed", 1)))
        self._gust = self.gust_std * self._rng.standard_normal(3)
        self.events = [(float(e["t"]), float(e["duration"]), _vec(e["wind"], "event wind"), float(e.get("period", 0)))
                       for e in spec.get("events", ())]
        self.zones = [(_vec(z["min"], "zone min"), _vec(z["max"], "zone max"), _vec(z["wind"], "zone wind"),
                       float(z.get("edge", 0.3))) for z in spec.get("zones", ())]
        self.start, self.ramp = float(spec.get("start", 0)), float(spec.get("ramp", 0))
        if (self.gust_std < 0).any() or self.gust_tau <= 0 or self.ramp < 0:
            raise ValueError("wind: gust std and ramp must be >= 0 and gust tau > 0")
        if any(d <= 0 or 0 < p < d for _, d, _, p in self.events):
            raise ValueError("wind: an event needs duration > 0 and period >= duration")
        if any((hi <= lo).any() or edge < 0 for lo, hi, _, edge in self.zones):
            raise ValueError("wind: a zone needs max > min and edge >= 0")

    def sample(self, position, t, dt):
        if dt > 0 and self.gust_std.any():
            k = math.exp(-dt / self.gust_tau)
            self._gust = k * self._gust + self.gust_std * math.sqrt(1 - k * k) * self._rng.standard_normal(3)
        if t < self.start:
            return np.zeros(3)
        wind = self.mean + self._gust
        for t0, duration, peak, period in self.events:
            s = t - t0
            if period > 0 and s > 0:
                s %= period
            if 0 < s < duration:
                wind = wind + peak * 0.5 * (1 - math.cos(2 * math.pi * s / duration))
        for lo, hi, peak, edge in self.zones:
            distance = float(np.linalg.norm(np.maximum(np.maximum(lo - position, position - hi), 0)))
            weight = float(distance == 0) if edge == 0 else max(0.0, 1 - distance / edge)
            wind = wind + weight * peak
        return wind * (min(1.0, (t - self.start) / self.ramp) if self.ramp > 0 else 1.0)


class WindDrag:
    """Drag model for MultirotorConfig.drag (same update() contract as pegasus LinearDrag)."""

    def __init__(self, spec):
        self.field = WindField(spec)
        self.coefficients = _vec(spec.get("drag", (0.5, 0.3, 0.3)), "drag")
        self.cp = _vec(spec.get("cp", (0, 0, 0)), "cp")
        if (self.coefficients < 0).any():
            raise ValueError("wind: drag coefficients must be >= 0")
        self.time, self._next_log, self._log = 0.0, 0.0, None
        if spec.get("log"):
            self._log = open(spec["log"], "w", buffering=1 << 16)
            self._log.write("wall,sim,x,y,z,wx,wy,wz,fx,fy,fz\n")
        self.drag = np.zeros(3)

    def update(self, state, dt):
        self.time += dt
        x, y, z, w = state.attitude
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        wind = self.field.sample(state.position, self.time, dt)
        self.drag = -self.coefficients * (rotation.T @ (state.linear_velocity - wind))
        if self._log and self.time >= self._next_log:
            self._next_log = self.time + 0.02
            row = (*state.position, *wind, *(rotation @ self.drag))
            self._log.write(f"{time.time():.3f},{self.time:.3f}," + ",".join(f"{v:.4f}" for v in row) + "\n")
        return self.drag

    def close(self):
        if self._log:
            self._log.close()
            self._log = None


def load(path):
    return WindDrag(json.loads(Path(path).read_text()))
