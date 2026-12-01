"""Opt-in test obstacles for AgiSIM flights: AGIPIX_TEST_BOXES="xmin,ymin,xmax,ymax,height;..." (world ENU, m).

Each entry becomes a static box standing on z = 0 with a collider, so the PhysX ray casts of the ARK
Flow MR emulation (and the vehicle) see it. Used by the range/height-policy tests (a known box/table
under the flight path). Unset (the default): nothing is added.
"""
import os

ENV = "AGIPIX_TEST_BOXES"


def parse_boxes(text):
    boxes = []
    for part in (text or "").split(";"):
        if not part.strip():
            continue
        values = [float(v) for v in part.split(",")]
        if len(values) != 5:
            raise ValueError(f"{ENV} entries need xmin,ymin,xmax,ymax,height: {part!r}")
        xmin, ymin, xmax, ymax, height = values
        if not (xmax > xmin and ymax > ymin and height > 0):
            raise ValueError(f"{ENV} box must have positive size: {part!r}")
        boxes.append((xmin, ymin, xmax, ymax, height))
    return boxes


def boxes_from_env(environ=None):
    return parse_boxes((os.environ if environ is None else environ).get(ENV, ""))


def add_boxes(stage, boxes, root="/World/test_obstacles"):
    """Static collider cubes (unit cube scaled to each box). Returns the prim paths."""
    from pxr import Gf, UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, root)
    paths = []
    for i, (xmin, ymin, xmax, ymax, height) in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, f"{root}/box_{i}")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.42, 0.30)])
        xform = UsdGeom.XformCommonAPI(cube)
        xform.SetTranslate(Gf.Vec3d((xmin + xmax) / 2, (ymin + ymax) / 2, height / 2))
        xform.SetScale(Gf.Vec3f(xmax - xmin, ymax - ymin, height))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        paths.append(str(cube.GetPath()))
    return paths
