"""Agipix landing-gear foot colliders: the sim vehicle stands on its feet at the real drone's height.

The bundled Agipix v2 USD has one collider that reaches the floor, the `body` mesh as a convex hull. Its
lowest point is z = -0.066 m, so the sim vehicle rested 25.4 mm lower than the real drone. The real
drone rests on four rubber landing dampers whose bottoms are at z = -0.0914 m in the CAD body frame
(= the sim body frame), under the leg tubes on the motor axes (+-98.84, +-131.5) mm
(assets/cad/camera_mounts/landing_gear_mounts/README.md, the 5.4 mm tube extension in
assets/cad/exports/ark_flow_mr/README.md). Landed, the ARK Flow MR's ToF face (z -0.0814) is then
10.0 mm above the floor, as the user measured on the real drone, and the PAA3905 (z -0.0767) 14.7 mm.

add_foot_colliders() authors four invisible sphere colliders under the vehicle's rigid body, with
their lowest points on that plane. Spheres give one clean contact each (no edge chatter on landing).
They carry no mass: the body's authored mass, centre of mass and inertia stay in force. A rubber
physics material (no restitution) is bound to them.

Not changed: the visual mesh (its legs still end 25.4 mm higher; the feet are guide-purpose, so the
cameras and the RTX lidar never see them) and the other colliders.
"""
import math

# CAD body frame (FLU, m). Leg/motor axes and the damper bottom plane.
FOOT_XY = ((0.09884, 0.1315), (0.09884, -0.1315), (-0.09884, 0.1315), (-0.09884, -0.1315))
FOOT_NAMES = ("foot_FL", "foot_FR", "foot_RL", "foot_RR")
FOOT_BOTTOM_Z = -0.0914          # damper bottoms = the floor when landed
FOOT_RADIUS = 0.015              # collider sphere; the real damper bottom is r 23 mm, flat
# Landed rest height of the body origin (= IMU/CoM in the sim) above a flat floor.
REST_HEIGHT = -FOOT_BOTTOM_Z
# Spawn the body origin a few mm above its rest height so the feet settle without depenetration.
SPAWN_HEIGHT = round(REST_HEIGHT + 0.004, 4)
# Previous (hull-only) values, kept for reference in tests and reports.
LEGACY_HULL_BOTTOM_Z = -0.066
LEGACY_SPAWN_HEIGHT = 0.07
# Rubber damper on a hard floor: high friction, no bounce.
FOOT_STATIC_FRICTION = 0.9
FOOT_DYNAMIC_FRICTION = 0.8
FOOT_RESTITUTION = 0.0


def foot_centres():
    """Sphere centres in the body frame (FLU, m)."""
    z = FOOT_BOTTOM_Z + FOOT_RADIUS
    return [(x, y, z) for x, y in FOOT_XY]


def landed_sensor_heights(sensor_positions):
    """Height above the floor of each body-frame point while the vehicle stands level on its feet."""
    return [REST_HEIGHT + float(p[2]) for p in sensor_positions]


def add_foot_colliders(stage, body_path):
    """Author the four foot colliders under the rigid body at body_path. Returns the prim paths."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    material_path = Sdf.Path(body_path).AppendChild("foot_rubber")
    material = UsdShade.Material.Define(stage, material_path)
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(FOOT_STATIC_FRICTION)
    physics_material.CreateDynamicFrictionAttr(FOOT_DYNAMIC_FRICTION)
    physics_material.CreateRestitutionAttr(FOOT_RESTITUTION)
    paths = []
    for name, centre in zip(FOOT_NAMES, foot_centres()):
        path = Sdf.Path(body_path).AppendChild(name)
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(FOOT_RADIUS)
        sphere.CreateExtentAttr([Gf.Vec3f(-FOOT_RADIUS), Gf.Vec3f(FOOT_RADIUS)])
        sphere.CreatePurposeAttr(UsdGeom.Tokens.guide)
        xform = UsdGeom.XformCommonAPI(sphere)
        xform.SetTranslate(Gf.Vec3d(*centre))
        prim = sphere.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics")
        paths.append(str(path))
    return paths


def check_rest_height(z, tolerance=0.002):
    """True when a measured landed body-origin height matches the real drone's rest height."""
    return math.isfinite(z) and abs(z - REST_HEIGHT) <= tolerance
