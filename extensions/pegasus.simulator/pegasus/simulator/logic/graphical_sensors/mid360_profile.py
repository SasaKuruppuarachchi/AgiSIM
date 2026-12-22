"""Author the non-repetitive Mid-360 profile on a USD stage (Isaac Sim 6.3 or later).

One emitter state is one 0.1 s scan of 20 000 slots (5 us each). Directions come from the two-motor model in
mid360_scan.py; the state count only sets after how long the pattern repeats (60 states = 6 s).
"""
import numpy as np
from pxr import Sdf, Vt

try:
    from .mid360_scan import SLOT_NS, SLOTS_PER_SCAN, Mid360Scan
except ImportError:  # run from this folder (tests, tools)
    from mid360_scan import SLOT_NS, SLOTS_PER_SCAN, Mid360Scan

CORE = "omni:sensor:Core:"
DEFAULT_STATES = 60
_T = Sdf.ValueTypeNames

# name: (type, value). Origin of each number: D datasheet, M measured on our recordings, S software setting.
ATTRIBUTES = {
    "scanType": (_T.Token, "SOLID_STATE"),            # S slot times stay inside the pose interval
    "rayType": (_T.Token, "IDEALIZED"),               # S
    "rotationDirection": (_T.Token, "CCW"),           # S unused by SOLID_STATE
    "elementsCoordsType": (_T.Token, "CARTESIAN"),    # S required
    "scanRateBaseHz": (_T.UInt, 10),                  # D
    "patternFiringRateHz": (_T.UInt, 10),             # S one pattern per scan
    "numberOfEmitters": (_T.UInt, SLOTS_PER_SCAN),    # D 200 000 slots/s
    "numberOfChannels": (_T.UInt, SLOTS_PER_SCAN),    # S
    "maxReturns": (_T.UInt, 1),                       # D first return
    "stateResolutionStep": (_T.UInt, 1),              # S
    "accumulateOutputs": (_T.Bool, True),             # S
    "skipDroppingInvalidPoints": (_T.Bool, False),    # M the Livox driver sends no empty returns
    "outputFrameOfReference": (_T.Token, "SENSOR"),   # M
    "outputMotionCompensationState": (_T.Token, "NONCOMPENSATED"),  # M each point in the sensor frame at its fire time
    "nearRangeM": (_T.Float, 0.1),                    # D and M (smallest recorded range 0.098 m)
    "farRangeM": (_T.Float, 70.0),                    # D 70 m at 80 %
    "rangeCount": (_T.UInt, 1),
    "rangesMinM": (_T.FloatArray, [0.1]),
    "rangesMaxM": (_T.FloatArray, [70.0]),
    # Reflectivity limit off. RTX applies minReflectance as one fixed intensity threshold at every range (measured on known
    # panels in 6.3), not the r^2 law of the sensor (10 % at 55 m in our flights). At 0.1 it removes 86-99 % of the
    # returns in AKW_C and Hospital, whose materials carry no lidar reflectance.
    "minReflectance": (_T.Float, 0.0001),             # S
    "minReflectionRangeM": (_T.Float, 200.0),         # S
    # RTX noise grows with range: sigma = 0.018 x 0.20 at 4 m, 0.41 at 10 m, 0.73 at 20 m, 1.0 at 30 m (measured in 6.3), i.e.
    # 3.7 / 7.4 / 13 / 18 mm. Our sensor: 4 / 7 / 13 / 20 mm.
    "rangeAccuracyM": (_T.Float, 0.018),              # M
    "rangeResolutionM": (_T.Float, 0.001),            # M millimetre output
    "azimuthErrorMean": (_T.Float, 0.0),
    "azimuthErrorStd": (_T.Float, 0.025),             # M direction error of the reported point (datasheet bound 0.15)
    "elevationErrorMean": (_T.Float, 0.0),
    "elevationErrorStd": (_T.Float, 0.025),           # M
    "waveLengthNm": (_T.Float, 905.0),                # D
}


def author_mid360(stage, path, states=DEFAULT_STATES, noise=True):
    """Create (or complete) an OmniLidar prim at `path`. Transform ops are left to the caller. Returns the prim."""
    if not 1 <= states <= 999:
        raise ValueError("states must be between 1 and 999")
    prim = stage.DefinePrim(path, "OmniLidar")
    names = ["s%03d" % (i + 1) for i in range(states)]
    for schema in ["OmniSensorGenericLidarCoreAPI"] + ["OmniSensorGenericLidarCoreEmitterStateAPI:" + n for n in names]:
        prim.AddAppliedSchema(schema)

    def put(name, kind, value):
        prim.CreateAttribute(name, kind, False).Set(value)

    put("omni:sensor:tickRate", _T.Float, 10.0)
    put("omni:sensor:modelName", _T.String, "Mid_360_NR")
    for name, (kind, value) in ATTRIBUTES.items():
        if not noise and name in ("rangeAccuracyM", "rangeResolutionM", "azimuthErrorStd", "elevationErrorStd"):
            value = 0.0
        put(CORE + name, kind, value)
    azimuth, elevation = Mid360Scan().states(states)
    fire = Vt.UIntArray.FromNumpy(np.arange(SLOTS_PER_SCAN, dtype=np.uint32) * SLOT_NS)
    channel = Vt.UIntArray.FromNumpy(np.arange(1, SLOTS_PER_SCAN + 1, dtype=np.uint32))
    ranges = Vt.UIntArray.FromNumpy(np.zeros(SLOTS_PER_SCAN, dtype=np.uint32))
    for i, name in enumerate(names):
        state = CORE + "emitterState:" + name + ":"
        # USD azimuth grows towards -Y, the Livox frame counts counter-clockwise.
        put(state + "azimuthDeg", _T.FloatArray, Vt.FloatArray.FromNumpy(np.ascontiguousarray(-azimuth[i])))
        put(state + "elevationDeg", _T.FloatArray, Vt.FloatArray.FromNumpy(np.ascontiguousarray(elevation[i])))
        put(state + "fireTimeNs", _T.UIntArray, fire)
        put(state + "channelId", _T.UIntArray, channel)
        put(state + "rangeId", _T.UIntArray, ranges)
    return prim
