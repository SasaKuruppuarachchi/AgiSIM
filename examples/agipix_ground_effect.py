"""Rotor ground effect for AgiSIM flights (--ground-effect [FILE.json]). Unset (the default): off, nothing changes.

Thrust of rotor i = free-air thrust * f_i, from Sanchez-Cuevas, Heredia and Ollero, "Characterization of the Aerodynamic
Ground Effect and Its Influence in Multirotor Control", Int. J. Aerospace Eng. 2017, eq. (4) (images of all four rotors
plus an empirical body lift term, Kb = 2), evaluated per rotor with the height of each rotor over the surface below it:

  1/f_i = 1 - k_V [ (R/4z_i)^2 + R^2/2 sum_j z/(d_ij^2+4z^2)^1.5 + 2 R^2 Kb z_c/(b^2+4z_c^2)^1.5 ],  z = (z_i+z_j)/2

Four rotors at one height give eq. (4) exactly. A tilted drone gets a levelling torque, and a drone over the edge of a
table or a step gets the partial ground effect (rotors without a surface below them take no part). k_V = 1/(1+(V/v_h)^2)
fades the effect with forward speed (Cheeseman and Bennett 1955; v_h = induced hover speed). The rotor torque and speed
are unchanged. Heights come from ray casts against the scene colliders.

Not modelled: turbulence of the recirculating air, the roughly 40 % lower rotor drag near the ground (Yang et al.,
arXiv 2506.19424, measured on 7 inch radius props) and wind slowing down near the ground.

AgiPix: R = 65 mm (5.1 inch props) and the rotors stand 0.114 m above the floor when landed (1.76 R), so the gain is
7 % landed, 4 % with the feet 0.1 m up, 2 % at 0.2 m and below 1 % at 0.5 m.

JSON keys (all optional):
  gain        scales f-1 (default 1); 2..4 covers the uncertainty of the model
  radius      rotor radius [m] (default 0.065)
  kb          body lift coefficient (default 2)
  hover_thrust  N per rotor, for v_h (default 4.0)
  voids       [{"min": [x, y], "max": [x, y]}]: world areas treated as having no surface (landing on an edge)
  baro_pa     static pressure error [Pa] of the barometer landed at hover thrust, fading with the effect (default 0;
              +12 Pa reads 1 m too low)
  log         CSV written at 50 Hz: wall time, sim time, position, rotor heights, f per rotor, thrust per rotor, tilt [deg]
"""
import json
import math
import time
from pathlib import Path

import numpy as np

# Rotor axes and plane in the body frame (FLU, m), in the order of the rotor prims of agipixv2_1.usd.
ROTORS = np.array([[.09856, -.1315, .023], [-.09856, .1315, .023], [.09856, .1315, .023], [-.09856, -.1315, .023]])
RADIUS = 0.065
MIN_HEIGHT = 0.5          # z/R below which the model has no data; the height is held there
RANGE = 12.0              # z/R above which the effect is ignored (below 0.6 %)
AIR_DENSITY = 1.225
KEYS = {"gain", "radius", "kb", "hover_thrust", "voids", "baro_pa", "log", "note"}


def thrust_factors(heights, centre, rotors=ROTORS, radius=RADIUS, kb=2.0, fade=1.0):
    """f per rotor. heights: rotor plane to surface [m], None = no surface; centre: the same below the body centre."""
    n, r2 = len(rotors), radius * radius
    z = [None if h is None or h > RANGE * radius else max(h, MIN_HEIGHT * radius) for h in heights]
    span = max(np.hypot(*(a - b)[:2]) for a in rotors for b in rotors)
    body = 0.0
    if centre is not None and centre <= RANGE * radius:
        c = max(centre, MIN_HEIGHT * radius)
        # Lift of the air rising between the rotors: only as strong as the share of rotors blowing on a surface.
        body = 2 * r2 * kb * c / (span ** 2 + 4 * c * c) ** 1.5 * sum(h is not None for h in z) / n
    out = np.ones(n)
    for i in range(n):
        loss = body
        if z[i] is not None:
            loss += (radius / (4 * z[i])) ** 2
            for j in range(n):
                if j != i and z[j] is not None:
                    h = .5 * (z[i] + z[j])
                    loss += .5 * r2 * h / (np.hypot(*(rotors[i] - rotors[j])[:2]) ** 2 + 4 * h * h) ** 1.5
        out[i] = 1 / (1 - fade * loss)
    return out


class GroundEffect:
    """factors(state, thrusts, dt): thrust multiplier per rotor. raycast(origin, direction, distance) -> m or None."""

    def __init__(self, spec):
        unknown = set(spec) - KEYS
        if unknown:
            raise ValueError(f"ground effect: unknown keys {sorted(unknown)}; known: {sorted(KEYS)}")
        self.gain, self.radius = float(spec.get("gain", 1)), float(spec.get("radius", RADIUS))
        self.kb, hover = float(spec.get("kb", 2)), float(spec.get("hover_thrust", 4.0))
        self.baro_pa = float(spec.get("baro_pa", 0))
        self.voids = [(np.asarray(v["min"], float), np.asarray(v["max"], float)) for v in spec.get("voids", ())]
        values = (self.gain, self.radius, self.kb, hover, self.baro_pa)
        if not all(map(math.isfinite, values)) or min(self.gain, self.kb) < 0 or min(self.radius, hover) <= 0:
            raise ValueError("ground effect: gain and kb must be >= 0, radius and hover_thrust > 0")
        if any(a.shape != (2,) or b.shape != (2,) or (b <= a).any() for a, b in self.voids):
            raise ValueError("ground effect: a void needs min [x, y] < max [x, y]")
        self.hover_thrust = hover
        self.induced = math.sqrt(hover / (2 * AIR_DENSITY * math.pi * self.radius ** 2))
        landed = 0.1144
        self._landed = thrust_factors([landed] * 4, landed, radius=self.radius, kb=self.kb).mean() - 1
        self.raycast = None
        self.baro_error_pa, self.time, self._next_log, self._log = 0.0, 0.0, 0.0, None
        if spec.get("log"):
            self._log = open(spec["log"], "w", buffering=1 << 16)
            self._log.write("wall,sim,x,y,z," + ",".join(k + str(i) for k in ("h", "f", "t") for i in range(4)) + ",tilt\n")

    def _height(self, point):
        if any((point[:2] >= a).all() and (point[:2] <= b).all() for a, b in self.voids):
            return None
        return self.raycast(point, (0.0, 0.0, -1.0), RANGE * self.radius)

    def factors(self, state, thrusts, dt):
        self.time += dt
        heights, f = [None] * 4, np.ones(4)
        if self.raycast is not None and max(thrusts) > 0:
            x, y, z, w = state.attitude
            rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            position = np.asarray(state.position, float)
            heights = [self._height(position + rotation @ r) for r in ROTORS]
            speed = float(np.hypot(*np.asarray(state.linear_velocity, float)[:2]))
            f = thrust_factors(heights, self._height(position + rotation @ (0, 0, ROTORS[0, 2])), radius=self.radius,
                               kb=self.kb, fade=1 / (1 + (speed / self.induced) ** 2))
            f = 1 + self.gain * (f - 1)
        load = min(1.5, float(np.mean(thrusts)) / self.hover_thrust)
        share = (f.mean() - 1) / (self.gain * self._landed) if self.gain > 0 else 0.0
        self.baro_error_pa = self.baro_pa * share * load
        if self._log and self.time >= self._next_log:
            self._next_log = self.time + 0.02
            row = [*state.position, *(-1 if h is None else h for h in heights), *f, *(f * np.asarray(thrusts, float)),
                   math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (state.attitude[0] ** 2 + state.attitude[1] ** 2)))))]
            self._log.write(f"{time.time():.3f},{self.time:.3f}," + ",".join(f"{v:.4f}" for v in row) + "\n")
        return f

    def close(self):
        if self._log:
            self._log.close()
            self._log = None


def attach(config, effect):
    """Put the effect into a MultirotorConfig: rotor thrust, and the barometer when baro_pa is set."""
    curve, plain = config.thrust_curve, config.thrust_curve.update

    def update(state, dt):
        forces, velocity, moment = plain(state, dt)
        factors = effect.factors(state, forces, dt)
        for i, factor in enumerate(factors):  # recomputed from the rotor speed on every step
            forces[i] = forces[i] * factor
        return forces, velocity, moment

    curve.update = update
    if effect.baro_pa:
        baro = next(s for s in config.sensors if s.sensor_type == "Barometer")
        read = baro.update

        def pressure(state, dt):
            data = read(state, dt)
            if data:
                data = dict(data, absolute_pressure=data["absolute_pressure"] + .01 * effect.baro_error_pa,
                            pressure_altitude=data["pressure_altitude"] - effect.baro_error_pa / (9.81 * AIR_DENSITY))
            return data

        baro.update = pressure
    return effect


def load(path=None):
    return GroundEffect(json.loads(Path(path).read_text()) if path else {})
