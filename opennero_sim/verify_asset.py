"""Verify USD composition or exercise the actual Isaac Sim OpenNero articulation.

Run from the repository root as ``python -m opennero_sim.verify_asset``. Static mode
uses OpenUSD alone; live mode exercises CPU PhysX and the three RTX RGB views.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from opennero_sim.asset_spec import (
    ARM_NAMES, BOTTLE_SPECS, CAMERAS, DATASET, DEFAULT_BOTTLE_VARIANT, FINGER_NAMES, READY_Q16, ROOT, SIDES,
    TOP_JOINT_NAME, TOP_JOINT_RAD, URDF_PATH, sample_bottle_mass_and_com,
)
from opennero_sim.scene_builder import (
    AMBIENT_LIGHT_PATH, BOTTLE_PATH, CEILING_LIGHT_CENTERS_XY, CEILING_LIGHT_PATHS,
    D405_BRACKET_MATERIAL_PATH, D405_HOUSING_MATERIAL_PATH, DECOR_PATH, FLOOR_FILL_LIGHT_PATH,
    FRONT_FILL_LIGHT_PATH, GRIPPER_MATERIAL_PATH, KEY_LIGHT_PATH, LAB_SHELL_PATH, LAB_SHELL_USD,
    LEGACY_WRIST_LINKS, RACK_OVERVIEW_VIEW, ROBOT_PATH, ROBOT_STAND_PATH, ROOM_ARCH_VIEW, ROOM_PATH,
    SHELF_PHYSICS_MATERIAL_PATH, SHELF_TOP_Z, TRAY_PATH, WINDOW_PORTAL_LIGHT_PATH,
    OpenNeroSimEnv, _set_visuals, bottle_placements, build_stage,
)
from opennero_sim.kinematics import rpy_to_rot

DEFAULT_OUTPUT = ROOT / "outputs/verify_preview"
# Recorded feedback, not actions: ep0 rows 0 and 390 from DATASET's first parquet.
REAL_POSES = {
    0: [-1.7453292457503267e-05, 1.5200246572494507, -1.5696792602539062, .21001547574996948,
        -5.2359879191499203e-05, 5.2359879191499203e-05, 5.2359879191499203e-05, .0007880000048317015,
        .00015707963029854, 1.520373821258545, 1.5702378749847412, .2105914205312729,
        -1.7453292457503267e-05, .00017453292093705386, 8.726646046852693e-05, 1.4000000192027073e-05],
    390: [-.015655603259801865, 1.544825792312622, -1.5687367916107178, .1313360333442688,
          -.009180432185530663, -.0553094856441021, -.04879940673708916, .0007880000048317015,
          .6873106360435486, 1.533620834350586, 1.5112806558609009, .8120144605636597,
          -.01621410809457302, .07970918715000153, -.038065630942583084, .05142299830913544],
}
TOL = 1e-3  # radians and meters, depending on DOF type


def require(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def independent_urdf_joints() -> dict[str, ET.Element]:
    return {j.attrib["name"]: j for j in ET.parse(URDF_PATH).findall("joint") if j.get("type") != "fixed"}


def _error(actual, expected) -> float:
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"unexpected comparison shape: {actual.shape} vs {expected.shape}")
    return float(np.max(np.abs(actual - expected)))


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _rotation_error(actual: np.ndarray, expected: np.ndarray) -> float:
    # Extract the full angle, not just its sine; a mirrored joint can differ by pi.
    relative = actual @ expected.T
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def check_link_transforms(stage, joint_specs, positions) -> dict[str, float]:
    """Compare link-relative USD pose to the URDF joint, independent of the DOF map."""
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    errors = {"joint_origin_m": 0.0, "joint_angle_rad": 0.0}
    for name, joint in joint_specs.items():
        child_name = joint.find("child").attrib["link"]
        # The importer changed the top stand's capitalization in the USD.
        if name == TOP_JOINT_NAME:
            child_name = "top_camera_stand_Link"
        parent_name = joint.find("parent").attrib["link"]
        parent = stage.GetPrimAtPath(f"{ROBOT_PATH}/{parent_name}")
        child = stage.GetPrimAtPath(f"{ROBOT_PATH}/{child_name}")
        require(parent and child, f"{name}: missing parent or child prim")
        relative = cache.GetLocalToWorldTransform(child) * cache.GetLocalToWorldTransform(parent).GetInverse()
        measured_xyz = np.asarray(relative.ExtractTranslation())
        measured_rot = np.asarray(relative.ExtractRotationMatrix()).T
        origin = joint.find("origin").attrib
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rot = rpy_to_rot(*np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        q = positions[name]
        if joint.get("type") == "revolute":
            rot = rot @ _axis_rotation(axis, q)
        else:
            xyz = xyz + rot @ (axis * q)
        linear_error = float(np.linalg.norm(measured_xyz - xyz))
        angle_error = _rotation_error(measured_rot, rot)
        require(linear_error < TOL and angle_error < TOL,
                f"{name}: link relative transform vs URDF at q={q:+.6f}: "
                f"{linear_error:.6g} m, {angle_error:.6g} rad")
        errors["joint_origin_m"] = max(errors["joint_origin_m"], linear_error)
        errors["joint_angle_rad"] = max(errors["joint_angle_rad"], angle_error)
    return errors


def _expected_dofs(q16: np.ndarray) -> dict[str, float]:
    # Deliberately not DofMap or ARM_INDICES: catches sign and slicing mistakes.
    q = dict(zip(ARM_NAMES, np.r_[q16[:7], q16[8:15]]))
    left, right = float(q16[7]), float(q16[15])
    q.update(zip(FINGER_NAMES, (left / 2, -left / 2, right / 2, -right / 2)))
    q[TOP_JOINT_NAME] = TOP_JOINT_RAD
    return q


def _expected_limits(dof_names, joint_specs) -> np.ndarray:
    return np.array([[float(joint_specs[name].find("limit").attrib[k]) for k in ("lower", "upper")]
                     for name in dof_names])


def _read_visuals(stage) -> dict:
    from pxr import UsdLux

    key = UsdLux.DistantLight.Get(stage, KEY_LIGHT_PATH)
    dome = UsdLux.DomeLight.Get(stage, AMBIENT_LIGHT_PATH)
    require(key and dome, "Expected one lab side key and one ambient dome")
    return {
        "key_rotate_xyz_deg": tuple(key.GetRotateXYZOp().Get()),
        "key_color": tuple(key.GetColorAttr().Get()),
        "key_intensity": key.GetIntensityAttr().Get(),
        "dome_intensity": dome.GetIntensityAttr().Get(),
    }


def _read_rect_fill(stage, path: str, label: str) -> dict:
    from pxr import Gf, UsdGeom, UsdLux

    fill = UsdLux.RectLight.Get(stage, path)
    require(fill, f"Expected {label} RectLight at {path}")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(fill.GetPrim())
    width, height = fill.GetWidthAttr().Get(), fill.GetHeightAttr().Get()
    max_z = max(transform.Transform(Gf.Vec3d(x, y, 0.))[2]
                for x, y in product((-width / 2, width / 2), (-height / 2, height / 2)))
    return {"center_m": tuple(transform.ExtractTranslation()),
            "direction": tuple(transform.TransformDir(Gf.Vec3d(0., 0., -1.))),
            "size_m": (width, height), "max_emitter_z_m": max_z, "normalize": fill.GetNormalizeAttr().Get(),
            "color": tuple(fill.GetColorAttr().Get()), "intensity": fill.GetIntensityAttr().Get()}


def _read_nominal_fills(stage) -> dict:
    return {
        "front_fill": _read_rect_fill(stage, FRONT_FILL_LIGHT_PATH, "front fill"),
        "floor_fill": _read_rect_fill(stage, FLOOR_FILL_LIGHT_PATH, "floor fill"),
        "window_portal": _read_rect_fill(stage, WINDOW_PORTAL_LIGHT_PATH, "window portal"),
        "ceiling_lights": [_read_rect_fill(stage, p, p) for p in CEILING_LIGHT_PATHS],
    }


def _check_visual_randomization(env, baseline_rgb) -> dict:
    stage = env.stage
    nominal = _read_visuals(stage)
    nominal_fills = _read_nominal_fills(stage)

    def sample(seed):
        result = env.randomize_visuals(np.random.default_rng(seed))
        actual = _read_visuals(stage)
        require(actual.keys() == result.keys() and
                all(np.allclose(actual[key], result[key], atol=1e-6) for key in actual),
                f"Sampled lighting not applied to live USD: {result}, {actual}")
        require(_read_nominal_fills(stage) == nominal_fills,
                "Visual randomization changed nominal architectural or fill lights")
        return result

    try:
        first = sample(42)
        randomized_rgb = env.get_camera_rgb()
        mean_abs_delta = {name: float(np.abs(rgb.astype(np.float32) - baseline_rgb[name]).mean())
                          for name, rgb in randomized_rgb.items()}
        require(max(mean_abs_delta.values()) > 1., f"Lighting did not noticeably change live RGB: {mean_abs_delta}")
        second = sample(43)
        require(all(first[key] != second[key] and not np.allclose(first[key], nominal[key]) for key in nominal),
                "Visual randomization must vary both lights across independent seeds")
        require(sample(42) == first, "Visual randomization changed on repeated seed")
    finally:
        # Keep the reported and preview frames at nominal light, not the last sample.
        _set_visuals(stage, **nominal)
        env.reset(READY_Q16)
    return {"seed": 42, "sample": first, "mean_absolute_rgb_delta": mean_abs_delta}


def _bottle_colliders(prim):
    from pxr import Usd, UsdPhysics

    return [child for child in Usd.PrimRange(prim) if child.HasAPI(UsdPhysics.CollisionAPI)]


def _bounds(prim, bbox_cache):
    bound = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    require(not bound.IsEmpty(), f"{prim.GetPath()}: empty bounds")
    return np.array(bound.GetMin()), np.array(bound.GetMax())


def _check_prop_clearance(stage, bottles):
    from pxr import Usd, UsdGeom

    visible = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    guides = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide], False, True)
    tray = stage.GetPrimAtPath(TRAY_PATH)
    props = {TRAY_PATH: (_bounds(tray, visible), *(_bounds(p, guides) for p in _bottle_colliders(tray)))}
    visual_bounds = {}
    for path in bottles:
        visual_bounds[path] = _bounds(stage.GetPrimAtPath(f"{path}/Visuals"), visible)
        props[path] = (visual_bounds[path], *(_bounds(p, guides) for p in _bottle_colliders(bottles[path])))
    shelf_lo, shelf_hi = _bounds(stage.GetPrimAtPath(f"{ROOM_PATH}/ShelfTop"), visible)
    footprints = {}
    for path, bounds in props.items():
        lo = np.min([lo for lo, _ in bounds], axis=0)[:2]
        hi = np.max([hi for _, hi in bounds], axis=0)[:2]
        require(np.all(lo > shelf_lo[:2]) and np.all(hi < shelf_hi[:2]), f"{path} extends beyond shelf edge")
        footprints[path] = (lo, hi)
    for (path1, (lo1, hi1)), (path2, (lo2, hi2)) in combinations(footprints.items(), 2):
        require(np.any(hi1 < lo2) or np.any(hi2 < lo1), f"{path1} and {path2} overlap on the shelf")
    return visual_bounds


def _ray_aabb_hit(origin: np.ndarray, direction: np.ndarray, lo: np.ndarray, hi: np.ndarray, tmax: float) -> bool:
    tmin = 0.0
    for axis in range(3):
        d = direction[axis]
        if abs(d) < 1e-12:
            if origin[axis] < lo[axis] or origin[axis] > hi[axis]:
                return False
        else:
            t1 = (lo[axis] - origin[axis]) / d
            t2 = (hi[axis] - origin[axis]) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return tmin < tmax


def _rack_pose_clearance(stage, rack_parts, extra_static=None):
    """Broad-phase rigid robot geometry vs rack and static workcell at READY/f0/f390."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    static = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                     UsdGeom.Tokens.guide], False, True)
    root_path = f"{ROBOT_PATH}/base_link"
    robot_paths = {root_path}
    joint_specs = independent_urdf_joints()
    edges = {}
    for prim in stage.GetPrimAtPath(f"{ROBOT_PATH}/joints").GetChildren():
        joint = UsdPhysics.Joint(prim)
        if not joint:
            continue
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not parent or not child:
            continue  # world-to-base anchor
        parent, child = str(parent[0]), str(child[0])
        parent_xform = static.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
        child_xform = static.GetLocalToWorldTransform(stage.GetPrimAtPath(child))
        edges.setdefault(parent, []).append((child, prim.GetName(), child_xform * parent_xform.GetInverse()))
        robot_paths.update((parent, child))

    def geometry(path):
        prim = stage.GetPrimAtPath(path)
        result = []
        for item in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            image = UsdGeom.Imageable(item)
            visual_mesh = item.IsA(UsdGeom.Mesh) and image.ComputeVisibility() != UsdGeom.Tokens.invisible
            if not visual_mesh and not item.HasAPI(UsdPhysics.CollisionAPI):
                continue
            bound = bbox.ComputeRelativeBound(item, prim)
            if not bound.GetRange().IsEmpty():
                result.append((str(item.GetPath()), bound))
        return result

    shapes = {path: geometry(path) for path in robot_paths}
    rack_names = list(rack_parts)
    rack_min = np.array([rack_parts[name][0] for name in rack_names])
    rack_max = np.array([rack_parts[name][1] for name in rack_names])
    extra_static = extra_static or {}
    extra_names = list(extra_static)
    extra_min = np.array([extra_static[name][0] for name in extra_names]) if extra_names else np.zeros((0, 3))
    extra_max = np.array([extra_static[name][1] for name in extra_names]) if extra_names else np.zeros((0, 3))
    stand_interface = f"{ROBOT_STAND_PATH}/AdapterPlate"

    def pose(q16):
        joints = _expected_dofs(q16)
        world = {root_path: static.GetLocalToWorldTransform(stage.GetPrimAtPath(root_path))}
        queue = [root_path]
        for parent in queue:
            for child, joint, zero in edges.get(parent, ()):
                relative = zero
                if joint in joint_specs:
                    spec = joint_specs[joint]
                    origin = spec.find("origin").attrib
                    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    rot = rpy_to_rot(*np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
                    axis = np.fromstring(spec.find("axis").attrib["xyz"], sep=" ")
                    if spec.get("type") == "revolute":
                        rot = rot @ _axis_rotation(axis, joints[joint])
                    else:
                        xyz = xyz + rot @ (axis * joints[joint])
                    relative = Gf.Matrix4d(1.)
                    relative.SetRotateOnly(Gf.Matrix3d(*rot.T.ravel()))
                    relative.SetTranslateOnly(Gf.Vec3d(*xyz))
                world[child] = relative * world[parent]
                queue.append(child)
        require(set(world) == robot_paths, "Static rack FK did not reach every robot body")
        return world

    eye, aim, up, focal = RACK_OVERVIEW_VIEW
    overview = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(*up))
    half_aperture = np.array((18., 18. * 840 / 1200))  # 1200×840 inspection view
    report = {}
    for label, q16 in (("READY", READY_Q16), *((f"f{frame}", np.asarray(q)) for frame, q in REAL_POSES.items())):
        minimum = float("inf")
        closest = ()
        decor_min = float("inf")
        decor_closest = ()
        points = [list(product(*zip(lo, hi))) for lo, hi in zip(rack_min, rack_max, strict=True)]
        for path, transform in pose(q16).items():
            for shape, local_bound in shapes[path]:
                world_bound = Gf.BBox3d(local_bound)
                world_bound.Transform(transform)
                interval = world_bound.ComputeAlignedRange()
                lo, hi = np.array(interval.GetMin()), np.array(interval.GetMax())
                points.append(list(product(*zip(lo, hi))))
                # Axis-aligned bounding boxes; positive distance excludes any contact.
                separation = np.maximum(rack_min - hi, lo - rack_max)
                distances = np.where(np.any(separation > 0., axis=1),
                                     np.linalg.norm(np.maximum(separation, 0.), axis=1), separation.max(axis=1))
                idx = int(np.argmin(distances))
                if distances[idx] < minimum:
                    minimum = float(distances[idx])
                    closest = shape, rack_names[idx]
                if len(extra_names):
                    sep = np.maximum(extra_min - hi, lo - extra_max)
                    dists = np.where(np.any(sep > 0., axis=1),
                                     np.linalg.norm(np.maximum(sep, 0.), axis=1), sep.max(axis=1))
                    if path == root_path:
                        # Allow only the designed base_link ↔ AdapterPlate contact.
                        for j, ename in enumerate(extra_names):
                            if ename == stand_interface:
                                dists[j] = float("inf")
                    j = int(np.argmin(dists))
                    if dists[j] < decor_min:
                        decor_min = float(dists[j])
                        decor_closest = shape, extra_names[j]
        require(minimum > 0., f"{label}: robot/rack AABB conflict {minimum:.4f} m: {closest}")
        if len(extra_names):
            require(decor_min > 0., f"{label}: robot/workcell AABB conflict {decor_min:.4f} m: {decor_closest}")
        camera_xyz = np.array([overview.Transform(Gf.Vec3d(*p)) for p in np.concatenate(points)])
        require(np.all(camera_xyz[:, 2] < 0.), f"{label}: workcell falls behind overview camera")
        fill = np.max(np.abs(camera_xyz[:, :2] / -camera_xyz[:, 2:] * focal / half_aperture), axis=0)
        require(np.all(fill < .95), f"{label}: rack/robot too tight in overview: {fill}")
        entry = {"minimum_aabb_gap_m": minimum, "closest_pair": closest, "overview_ndc_max_abs_xy": fill.tolist()}
        if len(extra_names):
            entry["workcell_decor_min_gap_m"] = decor_min
            entry["workcell_decor_closest_pair"] = decor_closest
        report[label] = entry
    return report


def check_workcell(stage, bottle_variant: str, include_display_bottles: bool) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    for link in LEGACY_WRIST_LINKS:
        path = f"{ROBOT_PATH}/{link}"
        vis = UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/visuals"))
        coll = stage.GetPrimAtPath(f"{path}/collisions")
        require(vis.ComputeVisibility() == UsdGeom.Tokens.invisible and coll and not coll.IsActive(),
                f"Legacy wrist mesh/collider still active at {path}")
    top = UsdGeom.Imageable(stage.GetPrimAtPath(f"{ROBOT_PATH}/camera_link/visuals"))
    require(top and top.ComputeVisibility() == UsdGeom.Tokens.inherited and
            any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(top.GetPrim(), Usd.TraverseInstanceProxies())),
            "Top D435 housing is missing or hidden")
    cache = UsdGeom.XformCache()
    housing_checks = {}
    for side in SIDES:
        gripper = f"{ROBOT_PATH}/{side}_gripper_base"
        mesh = UsdGeom.Mesh.Get(stage, f"{gripper}/D405Body")
        require(mesh and len(mesh.GetFaceVertexCountsAttr().Get()) > 100, f"{side}: D405 mesh not composed")
        body = cache.GetLocalToWorldTransform(mesh.GetPrim())
        camera = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{gripper}/rgb_{side}_wrist"))
        rear = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{gripper}/D405Bracket/d405_mount_center"))
        lens_axis = np.asarray(body.TransformDir(Gf.Vec3d(0, 0, 1)))
        view_axis = np.asarray(camera.TransformDir(Gf.Vec3d(0, 0, -1)))
        alignment = float(lens_axis @ view_axis)
        seat_error = float(np.linalg.norm(np.asarray(body.Transform(Gf.Vec3d(0, 0, -.023)) - rear.ExtractTranslation())))
        require(alignment > .99999 and seat_error < 1e-6, f"{side}: lens alignment or mount seat mismatch")
        gripper_from_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(gripper)).GetInverse()
        eye_in_gripper = gripper_from_world.Transform(camera.ExtractTranslation())
        tilt = np.deg2rad(20.)
        require(eye_in_gripper[0] < 0. and _error(eye_in_gripper, (-.066106, .009, .036567)) < 1e-6 and
                _error(gripper_from_world.TransformDir(Gf.Vec3d(*view_axis)),
                       (np.sin(tilt), 0., np.cos(tilt))) < 1e-6,
                f"{side}: wrist camera not at ep081 preview_only -X/+9mm Y eye: {eye_in_gripper}")
        bracket = stage.GetPrimAtPath(f"{gripper}/D405Bracket/BracketMesh")
        pla, binding = UsdShade.MaterialBindingAPI(bracket).ComputeBoundMaterial()
        require(pla and str(pla.GetPath()) == D405_BRACKET_MATERIAL_PATH and
                UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(binding) == UsdShade.Tokens.strongerThanDescendants,
                f"{side}: bracket mesh is missing the overriding PLA material")
        dark, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        require(dark and str(dark.GetPath()) == D405_HOUSING_MATERIAL_PATH,
                f"{side}: housing must stay dark, separate from the PLA bracket")
        for material, expected in ((pla, (.88, .89, .90, .55, 0.)), (dark, (.20, .23, .26, .52, .38))):
            surface, _, _ = material.ComputeSurfaceSource()
            require(surface and _error((*surface.GetInput("diffuseColor").Get(), surface.GetInput("roughness").Get(),
                                       surface.GetInput("metallic").Get()), expected) < 1e-6,
                    f"{material.GetPath()}: wrong render surface")
        housing_checks[side] = {"lens_axis_dot_rgb_view": alignment, "rear_seat_error_m": seat_error,
                                "rgb_center_gripper_m": list(eye_in_gripper), "bracket_material": str(pla.GetPath())}

    all_active = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    require(len(all_active) == 1, f"Expected one articulation, found {all_active}")
    require(not any(stage.GetPrimAtPath(f"/World/{prim}") for prim in ("Bench", "Block", "Ground")),
            "Temporary bench, block or ground still in scene")
    for name in ("DomeLight", "OverheadKeyLight", "FrontFillLight", "SideRimLight"):
        require(not stage.GetPrimAtPath(f"{ROOM_PATH}/{name}").IsActive(), f"Duplicate room light {name}")
    nominal_visuals = _read_visuals(stage)
    key = UsdLux.DistantLight.Get(stage, KEY_LIGHT_PATH)
    key_angle = key.GetAngleAttr().Get()
    require(nominal_visuals["key_intensity"] == 1850. and nominal_visuals["dome_intensity"] == 380. and
            key_angle == 26. and _error(nominal_visuals["key_color"], (.99, .99, .98)) < 1e-6,
            f"Unexpected nominal window daylight key/dome: {nominal_visuals}, angle {key_angle}")
    light_direction = np.asarray(cache.GetLocalToWorldTransform(key.GetPrim()).TransformDir(Gf.Vec3d(0, 0, 1)))
    require(light_direction[1] < -.75 and light_direction[2] > .45,
            f"Key must light the room from above-right window side: {light_direction}")
    # Verify sun rays from tray, ESD table and robot floor pass cleanly through the real right-wall window opening.
    for pt_name, pt in (("tray", (.59, 0., .21)), ("esd", (-.83, .36, .05)), ("floor", (.02, 0., -.605))):
        t_win = (-1.99 - pt[1]) / light_direction[1]
        hit = np.asarray(pt) + t_win * light_direction
        require(-1.50 < hit[0] < 1.05 and .38 < hit[2] < 2.22,
                f"Key ray from {pt_name} misses window opening at y=-1.99: x={hit[0]:.3f}, z={hit[2]:.3f}")

    arch_fills = _read_nominal_fills(stage)
    fill = arch_fills["front_fill"]
    aim = np.array((.63, 0., .22)) - np.array(fill["center_m"])
    require(_error(fill["center_m"], (.25, -.12, .59)) < 1e-6 and
            _error(fill["direction"], aim / np.linalg.norm(aim)) < 1e-6 and
            _error(fill["size_m"], (1.2, .30)) < 1e-6 and _error(fill["color"], (.97, .985, 1.)) < 1e-6 and
            fill["intensity"] == 2000. and not fill["normalize"] and fill["max_emitter_z_m"] < .716,
            f"Unexpected nominal front fill: {fill}")
    floor_fill = arch_fills["floor_fill"]
    floor_aim = np.array((-.04, .12, -.60)) - np.array(floor_fill["center_m"])
    require(_error(floor_fill["center_m"], (.26, .12, .02)) < 1e-6 and
            _error(floor_fill["direction"], floor_aim / np.linalg.norm(floor_aim)) < 1e-6 and
            _error(floor_fill["size_m"], (1.0, .75)) < 1e-6 and _error(floor_fill["color"], (.98, .99, 1.)) < 1e-6 and
            floor_fill["intensity"] == 500. and not floor_fill["normalize"] and floor_fill["direction"][2] < -.5,
            f"Unexpected nominal floor fill: {floor_fill}")
    portal = arch_fills["window_portal"]
    portal_aim = np.array((-.225, .50, .65)) - np.array(portal["center_m"])
    require(_error(portal["center_m"], (-.225, -2.06, 1.30)) < 1e-6 and
            _error(portal["direction"], portal_aim / np.linalg.norm(portal_aim)) < 1e-6 and
            _error(portal["size_m"], (2.35, 1.66)) < 1e-6 and _error(portal["color"], (.94, .975, 1.)) < 1e-6 and
            portal["intensity"] == 3600. and not portal["normalize"] and
            portal["direction"][1] > .9 and portal["direction"][2] < 0.,
            f"Unexpected nominal window portal: {portal}")
    for cl, (cx, cy) in zip(arch_fills["ceiling_lights"], CEILING_LIGHT_CENTERS_XY, strict=True):
        require(_error(cl["center_m"], (cx, cy, 2.56)) < 1e-6 and
                _error(cl["direction"], (0., 0., -1.)) < 1e-6 and
                _error(cl["size_m"], (.58, .58)) < 1e-6 and _error(cl["color"], (.97, .985, 1.)) < 1e-6 and
                cl["intensity"] == 6500. and not cl["normalize"],
                f"Unexpected nominal ceiling light at {(cx, cy)}: {cl}")
    shelf = stage.GetPrimAtPath(f"{ROOM_PATH}/ShelfTop")
    require(shelf.IsA(UsdGeom.Mesh), "Shelf top visual mesh missing")
    finish_report = {}
    for mesh_name, material_name, expected in (
        ("ShelfTop", "WhiteShelfPainted", (.48, .03, .48, 0.)),
        ("LowerShelfTier", "WhiteShelfPainted", (.48, .03, .48, 0.)),
        ("ShelfFrontPriceRail", "ClearPriceRail", (.34, .12, .34, 0.)),
    ):
        deck = stage.GetPrimAtPath(f"{ROOM_PATH}/{mesh_name}")
        material, _ = UsdShade.MaterialBindingAPI(deck).ComputeBoundMaterial()
        require(material and str(material.GetPath()) == f"{ROOM_PATH}/Looks/{material_name}",
                f"{mesh_name}: V2 material binding changed")
        surface, _, _ = material.ComputeSurfaceSource()
        inputs = ("roughness", "clearcoat", "clearcoatRoughness", "metallic")
        authored = [surface.GetInput(name).Get() for name in inputs]
        require(_error(authored, expected) < 1e-6, f"{mesh_name}: expected softer shelf finish")
        finish_report[mesh_name] = dict(zip(inputs, authored))
        color = surface.GetInput("diffuseColor")
        if material_name == "WhiteShelfPainted":
            connected = color.GetConnectedSource()
            require(connected and connected[1] == "rgb", f"{mesh_name}: painted grain missing")
            tex_path = UsdShade.Shader(connected[0].GetPrim()).GetInput("file").Get().resolvedPath
            require(tex_path and Path(tex_path).is_file() and Path(tex_path).name == "shelf_white_matte_srgb.jpg",
                    f"{mesh_name}: matte shelf texture override missing ({tex_path})")
        else:
            require(_error(color.Get(), (.56, .575, .585)) < 1e-6, "Rail must retain a soft gray front band")
    for name in ("LeftSlottedPost", "RightSlottedPost", "ShelfFrontPriceRail"):
        prim = stage.GetPrimAtPath(f"{ROOM_PATH}/{name}")
        require(prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible,
                f"V2 shelf detail missing or hidden: {name}")
    shelf_collider = stage.GetPrimAtPath(f"{ROOM_PATH}/Colliders/ShelfTopCol")
    collision = UsdPhysics.CollisionAPI(shelf_collider)
    require(collision and collision.GetCollisionEnabledAttr().Get(), "Shelf top collider missing or disabled")

    def check_contact_settings(prim):
        api = UsdPhysics.CollisionAPI(prim)
        offset = prim.GetAttribute("physxCollision:contactOffset").Get()
        require(api and api.GetCollisionEnabledAttr().Get() and offset is not None and
                abs(offset - .002) < 1e-7 and prim.GetAttribute("physxCollision:restOffset").Get() == 0.,
                f"Unexpected contact settings: {prim.GetPath()}")

    def check_contact(prim):
        check_contact_settings(prim)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        require(material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI) and
                material.GetPrim().GetAttribute("physxMaterial:frictionCombineMode").Get() == "average",
                f"Expected average friction physics material: {prim.GetPath()}")
        return material

    bboxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    guide_bboxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.guide], False, True)

    def bounds(prim, bbox_cache=bboxes):
        return _bounds(prim, bbox_cache)

    rack_parts = {}
    deck_names = ("UpperShelfTier", "ShelfTop", "LowerShelfTier", "LowerShelfTier2", "BottomShelfDeck")
    deck_ranges = {}
    painted = f"{ROOM_PATH}/Looks/WhiteShelfPainted"
    rail = f"{ROOM_PATH}/Looks/ClearPriceRail"

    def visible_rack_mesh(name, material_path, expected=None):
        prim = stage.GetPrimAtPath(f"{ROOM_PATH}/{name}")
        require(prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible,
                f"Rack detail missing or hidden: {name}")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        require(material and str(material.GetPath()) == material_path, f"{name}: wrong rack material")
        world_range = bounds(prim)
        if expected is not None:
            require(_error(world_range, expected) < 1e-6, f"{name}: wrong rack bounds {world_range}")
        rack_parts[name] = world_range
        return world_range

    for name, z0, z1 in zip(deck_names, (.716, .186, -.109, -.364, -.575),
                            (.740, .210, -.085, -.340, -.551), strict=True):
        world_range = visible_rack_mesh(name, painted, ((.420, -.420, z0), (.820, .420, z1)))
        collider = stage.GetPrimAtPath(f"{ROOM_PATH}/Colliders/{name}Col")
        require(collider.IsA(UsdGeom.Cube) and UsdGeom.Imageable(collider).ComputeVisibility() == UsdGeom.Tokens.invisible
                and not any(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI)
                            for path in collider.GetPath().GetPrefixes()), f"{name}: no invisible static box collider")
        require(_error(bounds(collider, guide_bboxes), world_range) < 1e-7,
                f"{name}: collider does not match the visible deck")
        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
        require(material and str(material.GetPath()) == SHELF_PHYSICS_MATERIAL_PATH and
                material.GetPrim().HasAPI(UsdPhysics.MaterialAPI), f"{name}: wrong shelf physics material")
        if name != "ShelfTop":  # original task deck collider remains untouched
            check_contact_settings(collider)
        deck_ranges[name] = [v.tolist() for v in world_range]
        if name != "BottomShelfDeck":
            rail_name = "ShelfFrontPriceRail" if name == "ShelfTop" else f"{name}PriceRail"
            lo, hi = visible_rack_mesh(rail_name, rail)
            require(_error((lo[0], hi[0], lo[2], hi[2]), (.412, .420, z0, z1 + .002)) < 1e-6,
                    f"{rail_name}: rail does not follow the front edge")
            for side in ("Left", "Right"):
                blo, bhi = visible_rack_mesh(f"{name}{side}Bracket", painted)
                require(_error((blo[0], bhi[0], blo[2], bhi[2]), (.442, .805, z0 - .124, z0)) < 1e-6,
                        f"{name}: cantilever bracket does not meet the deck underside")

    # Verify Blender-authored LabShell USD standalone metadata, composed architectural
    # geometry, relative resolvable textures, zero physics schemas, and untouched FloorCol.
    shell_stage = Usd.Stage.Open(str(LAB_SHELL_USD.resolve(strict=True)))
    require(UsdGeom.GetStageUpAxis(shell_stage) == UsdGeom.Tokens.z and
            abs(UsdGeom.GetStageMetersPerUnit(shell_stage) - 1.0) < 1e-9 and
            str(shell_stage.GetDefaultPrim().GetPath()) == "/LabShell",
            "LabShell standalone USD metadata mismatch")
    shell_textures = []
    for p in shell_stage.Traverse():
        require(not any(sc.startswith(("Physics", "Physx")) for sc in p.GetAppliedSchemas()),
                f"LabShell must not author physics schemas: {p.GetPath()}")
        if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get() == "UsdUVTexture":
            ap = UsdShade.Shader(p).GetInput("file").Get()
            require(ap and not Path(ap.path).is_absolute() and ap.resolvedPath and Path(ap.resolvedPath).is_file(),
                    f"LabShell texture must be a resolvable relative path: {p.GetPath()} -> {ap}")
            shell_textures.append(ap.path)
    require(len(shell_textures) >= 4, f"Expected >=4 LabShell textures, found {shell_textures}")

    for old_name in ("BackWall", "LeftWall", "RightWall", "Floor"):
        require(not stage.GetPrimAtPath(f"{ROOM_PATH}/{old_name}").IsActive(),
                f"Old V2 shell slab still active: {old_name}")
    floor_col = stage.GetPrimAtPath(f"{ROOM_PATH}/Colliders/FloorCol")
    require(floor_col and UsdPhysics.CollisionAPI(floor_col).GetCollisionEnabledAttr().Get(),
            "V2 FloorCol must remain active and enabled")
    floor_col_hi = bounds(floor_col, guide_bboxes)[1]
    shell_floor_lo, shell_floor_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/TerrazzoFloor"))
    floor_z = float(shell_floor_hi[2])
    require(abs(floor_z + .605) < 1e-6 and abs(floor_col_hi[2] - floor_z) < 1e-6 and
            _error((shell_floor_lo[0], shell_floor_hi[0], shell_floor_lo[1], shell_floor_hi[1]),
                   (-2.25, 2.08, -2.04, 1.96)) < 1e-5,
            f"LabShell terrazzo floor or FloorCol elevation mismatch: {shell_floor_lo}..{shell_floor_hi}")
    back_wall_lo, back_wall_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/BackWall"))
    left_wall_lo, left_wall_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/LeftWall"))
    right_wall_lo, right_wall_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/RightWall"))
    ceil_lo, ceil_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/AcousticCeiling"))
    sky_lo, sky_hi = bounds(stage.GetPrimAtPath(f"{LAB_SHELL_PATH}/SkyBackdrop"))
    require(abs(back_wall_lo[0] - 2.03) < 1e-5 and abs(left_wall_lo[1] - 1.91) < 1e-5 and
            abs(right_wall_hi[1] + 1.99) < 1e-5 and abs(left_wall_lo[0] + 2.20) < 1e-5 and
            abs(ceil_lo[2] - 2.595) < 1e-5 and abs(sky_hi[1] + 2.80) < 1e-5,
            "LabShell architectural wall/ceiling/sky bounds mismatch")
    # Ensure both overview and architectural inspection cameras sit strictly inside the room shell.
    for view_name, view_cfg in (("overview_frame", RACK_OVERVIEW_VIEW), ("room_architecture", ROOM_ARCH_VIEW)):
        vx, vy, vz = view_cfg[0]
        require(-2.20 < vx < 2.03 and -1.99 < vy < 1.91 and floor_z < vz < 2.595,
                f"{view_name} camera eye {(vx, vy, vz)} is outside the interior lab shell")
    visible_rack_mesh("BottomShelfKickplate", painted, ((.412, -.420, floor_z), (.420, .420, -.551)))
    back_lo, back_hi = visible_rack_mesh("ShelfBackboard", painted)
    visible_rack_mesh("LowerShelfBackboard", painted, ((*back_lo[:2], -.575), (*back_hi[:2], back_lo[2])))
    for side in ("Left", "Right"):
        post_lo, post_hi = visible_rack_mesh(f"{side}SlottedPost", f"{ROOM_PATH}/Looks/SlottedSteelPost")
        require(abs(post_lo[2] + .515) < 1e-6, f"{side} V2 post bottom changed")
        visible_rack_mesh(f"{side}ShelfPostExtension", painted,
                          ((*post_lo[:2], floor_z), (*post_hi[:2], post_lo[2])))
        foot_lo, foot_hi = visible_rack_mesh(f"{side}ShelfBaseFoot", painted)
        require(_error((foot_lo[0], foot_hi[0], foot_lo[2], foot_hi[2]), (.420, post_hi[0], floor_z, -.551)) < 1e-6 and
                foot_lo[1] < post_lo[1] and foot_hi[1] > post_hi[1], f"{side} foot is not floor-aligned under its post")
    foam = stage.GetPrimAtPath(f"{ROOM_PATH}/FoamStripRight")
    require(not foam or not foam.IsActive(), "Foam strip overhangs the relocated lower shelf")

    # Verify real workcell static geometry (robot stand, shelf props, lab furniture):
    # strictly visual-only, floor-grounded, non-overlapping with robot & dynamic props.
    static_decor = {}
    for scope_path in (ROBOT_STAND_PATH, DECOR_PATH):
        scope_prim = stage.GetPrimAtPath(scope_path)
        require(scope_prim and scope_prim.IsActive(), f"Missing workcell scope {scope_path}")
        for item in Usd.PrimRange(scope_prim):
            require(not item.HasAPI(UsdPhysics.RigidBodyAPI) and not item.HasAPI(UsdPhysics.CollisionAPI),
                    f"{item.GetPath()}: static workcell decor must not carry physics or collision APIs")
            if item.IsA(UsdGeom.Mesh):
                require(UsdGeom.Imageable(item).ComputeVisibility() != UsdGeom.Tokens.invisible,
                        f"{item.GetPath()}: static decor mesh hidden")
                static_decor[str(item.GetPath())] = bounds(item)

    stand_lo, stand_hi = bounds(stage.GetPrimAtPath(ROBOT_STAND_PATH))
    plate_lo, plate_hi = bounds(stage.GetPrimAtPath(f"{ROBOT_STAND_PATH}/AdapterPlate"))
    pillar_lo, pillar_hi = bounds(stage.GetPrimAtPath(f"{ROBOT_STAND_PATH}/PillarCore"))
    require(abs(stand_lo[2] - floor_z) < 1e-6 and abs(plate_hi[2]) < 1e-6 and
            _error((pillar_hi - pillar_lo)[:2], (.080, .080)) < 1e-6,
            f"Robot stand dimensions or grounding mismatch: stand={stand_lo}..{stand_hi}, pillar={pillar_hi - pillar_lo}")

    tape_lo, tape_hi = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/Tape3M"))
    pouch_lo, pouch_hi = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/BeefJerkyPouch"))
    mat_lo, mat_hi = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/BeigePuzzleMat"))
    bin_lo, bin_hi = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/GrayStorageBin"))
    foam_lo, foam_hi = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/WhiteFoamBlocks"))
    drinks_scope = stage.GetPrimAtPath(f"{DECOR_PATH}/ShelfProps/UpperTierDrinks")
    drink_bodies = [p for p in drinks_scope.GetChildren() if p.GetName().endswith("_Body")]
    drinks_lo, drinks_hi = bounds(drinks_scope)
    require(abs(tape_lo[2] - SHELF_TOP_Z) < 1e-6 and tape_lo[1] > .097, "3M tape must rest left of tray on ShelfTop")
    require(abs(pouch_lo[2] + .085) < 1e-6 and pouch_hi[2] < .186, "Beef jerky pouch must rest on LowerShelfTier")
    require(abs(mat_lo[2] + .340) < 1e-6 and abs(bin_lo[2] - mat_hi[2]) < 1e-6 and bin_hi[2] < -.109,
            "Puzzle mat and gray bin must rest cleanly on LowerShelfTier2 below LowerShelfTier")
    require(np.all(foam_lo > bin_lo) and np.all(foam_hi < bin_hi), "White foam blocks must stay inside gray bin")
    require(10 <= len(drink_bodies) <= 12 and abs(drinks_lo[2] - .740) < 1e-6 and
            drinks_lo[0] >= .420 and drinks_hi[0] <= .820 and drinks_lo[1] >= -.420 and drinks_hi[1] <= .420,
            f"Upper tier must carry 10-12 drinks inside UpperShelfTier, found {len(drink_bodies)}")

    for furn in ("WhitePegboardFrames", "ControlBoxStack", "BlackWorkstationTower", "GreenESDTable"):
        flo, _ = bounds(stage.GetPrimAtPath(f"{DECOR_PATH}/LabFurniture/{furn}"))
        require(abs(flo[2] - floor_z) < 1e-6, f"{furn}: must rest on floor z={floor_z}, got {flo[2]}")

    for tex_mat, tex_file in (
        (f"{DECOR_PATH}/ShelfProps/Looks/BeefJerkyPouch", "beef_jerky_pouch.png"),
        (f"{DECOR_PATH}/LabFurniture/Looks/WhitePegboard", "pegboard_white.png"),
    ):
        mat_prim = UsdShade.Material.Get(stage, tex_mat)
        surface, _, _ = mat_prim.ComputeSurfaceSource()
        src = surface.GetInput("diffuseColor").GetConnectedSource()
        resolved = UsdShade.Shader(src[0].GetPrim()).GetInput("file").Get().resolvedPath if src else ""
        require(resolved and Path(resolved).is_file() and Path(resolved).name == tex_file,
                f"{tex_mat}: missing texture {tex_file}")

    for mesh_path, expected in (
        (f"{ROBOT_STAND_PATH}/HFrameCrossbar", (.62, .64, .66, .38, .45)),
        (f"{ROBOT_STAND_PATH}/HFrameLeftRail", (.62, .64, .66, .38, .45)),
        (f"{ROBOT_STAND_PATH}/HFrameRightRail", (.62, .64, .66, .38, .45)),
        (f"{ROBOT_STAND_PATH}/PillarCore", (.14, .15, .16, .42, .35)),
        (f"{ROBOT_STAND_PATH}/AdapterPlate", (.14, .15, .16, .42, .35)),
        (f"{DECOR_PATH}/LabFurniture/ControlBoxStack/BlackLowerUnit", (.16, .17, .19, .58, .15)),
        (f"{DECOR_PATH}/LabFurniture/BlackWorkstationTower/Chassis", (.16, .17, .19, .58, .15)),
    ):
        mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(mesh_path)).ComputeBoundMaterial()
        surface, _, _ = mat.ComputeSurfaceSource() if mat else (None, None, None)
        require(surface and _error((*surface.GetInput("diffuseColor").Get(), surface.GetInput("roughness").Get(),
                                   surface.GetInput("metallic").Get()), expected) < 1e-6,
                f"{mesh_path}: unexpected low-zone material surface")

    rack_clearance = _rack_pose_clearance(stage, rack_parts, static_decor)

    for name in FINGER_NAMES:
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{ROBOT_PATH}/joints/{name}"), "linear")
        require(drive and (drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get(),
                           drive.GetMaxForceAttr().Get()) == (1000., 100., 32.), f"{name}: incorrect linear drive")
    for side in SIDES:
        links = [stage.GetPrimAtPath(f"{ROBOT_PATH}/{side}_gripper_{name}") for name in ("base", "link1", "link2")]
        require(_error([UsdPhysics.MassAPI(link).GetMassAttr().Get() for link in links], (.45, .025, .025)) < 1e-6,
                f"{side}: AgileX gripper link masses changed")
        for link in links[1:]:
            scope = stage.GetPrimAtPath(link.GetPath().AppendChild("collisions"))
            shapes = [p for p in Usd.PrimRange(scope) if p.HasAPI(UsdPhysics.CollisionAPI)]
            require(len(shapes) == 1, f"{link.GetPath()}: expected one finger collider")
            material = check_contact(shapes[0])
            require(str(material.GetPath()) == GRIPPER_MATERIAL_PATH, f"{link.GetPath()}: missing finger rubber")
            api = UsdPhysics.MaterialAPI(material.GetPrim())
            require(_error((api.GetStaticFrictionAttr().Get(), api.GetDynamicFrictionAttr().Get(),
                            api.GetRestitutionAttr().Get()), (.9, .8, 0.)) < 1e-6, "Incorrect rubber friction")

    placements = bottle_placements(bottle_variant, include_display_bottles)
    bottles = {str(prim.GetPath()): prim for prim in stage.GetPrimAtPath("/World").GetChildren()
               if prim.GetName().startswith("Bottle_") or str(prim.GetPath()) == BOTTLE_PATH}
    require(set(bottles) == set(placements), f"Unexpected scene bottle paths: {list(bottles)}")
    bottle_report = {}
    for path, (variant, position) in placements.items():
        bottle = bottles[path]
        body = UsdPhysics.RigidBodyAPI(bottle)
        mass = UsdPhysics.MassAPI(bottle)
        require(body and body.GetRigidBodyEnabledAttr().Get() and not body.GetKinematicEnabledAttr().Get() and mass,
                f"{path}: dynamic bottle or nominal mass missing")
        source = Usd.Stage.Open(str(BOTTLE_SPECS[variant].usd_path))
        nominal = UsdPhysics.MassAPI(source.GetDefaultPrim())
        require(mass.GetMassAttr().Get() == nominal.GetMassAttr().Get() and
                mass.GetCenterOfMassAttr().Get() == nominal.GetCenterOfMassAttr().Get(),
                f"{path}: mass or CoM changed from {variant} source asset")
        require(_error(cache.GetLocalToWorldTransform(bottle).ExtractTranslation(), position) < 1e-7,
                f"{path}: misplaced {variant} bottle")
        shapes = _bottle_colliders(bottle)
        require({str(p.GetPath()) for p in shapes} == {f"{path}/Colliders/Col_{i}" for i in range(6)},
                f"{path}: bottle must have six authored sections, not a single hull")
        for collider in shapes:
            hull = UsdPhysics.MeshCollisionAPI(collider)
            supported_shape = (collider.IsA(UsdGeom.Cylinder) or
                               (collider.IsA(UsdGeom.Mesh) and hull and hull.GetApproximationAttr().Get() == "convexHull"))
            require(supported_shape and UsdGeom.Imageable(collider).ComputeVisibility() == UsdGeom.Tokens.invisible,
                    f"Unexpected bottle collider: {collider.GetPath()}")
            check_contact(collider)
        for name in ("BodyPET", "LabelSleeve", "Cap", "WaterMeniscus"):
            prim = stage.GetPrimAtPath(f"{path}/Visuals/{name}")
            require(prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible,
                    f"{path}: bottle mesh missing or hidden: {name}")
        bottle_report[variant] = {"path": path, "active": path == BOTTLE_PATH, "spawn_m": position,
                                  "mass_kg": mass.GetMassAttr().Get(), "com_m": list(mass.GetCenterOfMassAttr().Get()),
                                  "collider_count": len(shapes)}

    require(not stage.GetPrimAtPath("/World/GrayBasket"), "Legacy gray basket still in scene")
    tray = stage.GetPrimAtPath(TRAY_PATH)
    require(tray and tray.IsActive() and tray.HasAPI(UsdPhysics.RigidBodyAPI), "Dynamic cardboard tray missing")
    tray_mass_api = UsdPhysics.MassAPI(tray)
    require(tray_mass_api, "Tray has no mass API")
    tray_mass = tray_mass_api.GetMassAttr().Get()
    tray_com = list(tray_mass_api.GetCenterOfMassAttr().Get())
    require(abs(tray_mass - .0465) < 1e-7 and _error(tray_com, (0., 0., .00715)) < 1e-7,
            f"Incorrect cardboard mass or CoM: {tray_mass} kg, {tray_com} m")
    colliders = {str(p.GetPath()): p for p in Usd.PrimRange(tray) if p.HasAPI(UsdPhysics.CollisionAPI)}
    require(set(colliders) == {f"{TRAY_PATH}/{name}" for name in ("Floor", "WallXM", "WallXP", "WallYM", "WallYP")},
            f"Expected only the tray floor and four lip colliders, found {list(colliders)}")
    kraft = f"{TRAY_PATH}/Looks/Kraft"
    for path, prim in colliders.items():
        require(prim.IsA(UsdGeom.Cube) and UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible,
                f"{path}: missing invisible box collider")
        physics_material = check_contact(prim)
        require(str(physics_material.GetPath()) == kraft, f"{path}: missing kraft physics material")

    def check_textured_mesh(name, material_path, texture_name, face_count):
        mesh = UsdGeom.Mesh.Get(stage, f"{TRAY_PATH}/{name}")
        require(mesh and not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI) and
                UsdGeom.Imageable(mesh).ComputeVisibility() != UsdGeom.Tokens.invisible,
                f"{name}: expected a visual-only mesh")
        material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        require(material and str(material.GetPath()) == material_path, f"{name}: wrong visual material")
        surface, _, _ = material.ComputeSurfaceSource()
        connected = surface.GetInput("diffuseColor").GetConnectedSource()
        require(connected and connected[1] == "rgb", f"{name}: no RGB albedo source")
        texture = UsdShade.Shader(connected[0].GetPrim())
        path = texture.GetInput("file").Get().resolvedPath
        uv_source = texture.GetInput("st").GetConnectedSource()
        require(texture.GetIdAttr().Get() == "UsdUVTexture" and path and Path(path).is_file() and
                Path(path).name == texture_name and uv_source and uv_source[0].GetInput("varname").Get() == "st",
                f"{name}: albedo texture or primvar connection missing")
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
        uv = np.asarray(st.Get())
        require(list(mesh.GetFaceVertexCountsAttr().Get()) == [4] * face_count and
                st.GetInterpolation() == UsdGeom.Tokens.faceVarying and uv.shape == (4 * face_count, 2) and
                np.all(np.ptp(uv.reshape(-1, 4, 2), axis=1) > 0.), f"{name}: invalid face-varying UVs")
        return mesh

    panels_mesh = check_textured_mesh("KraftPanels", kraft, "kraft_fiber_srgb.jpg", 30)
    xm = bounds(colliders[f"{TRAY_PATH}/WallXM"], guide_bboxes)
    sticker_bounds = {}
    for direction, name, finish in ((-1., "BarcodeCornerYM", "Bars"), (1., "BarcodeCornerYP", "Soft")):
        label = check_textured_mesh(name, f"{TRAY_PATH}/Looks/PaperLabel{finish}", f"tray_label_{finish.lower()}.png", 1)
        lo, hi = bounds(label.GetPrim())
        require(_error(hi - lo, (0., .035, .020)) < 1e-7 and _error(xm[0][0] - lo[0], .00015) < 1e-7 and
                np.all(xm[0][1:] < lo[1:]) and np.all(hi[1:] < xm[1][1:]) and
                abs((lo[1] + hi[1] - xm[0][1] - xm[1][1]) / 2 - direction * .069) < 1e-7 and
                abs((lo[2] + hi[2]) / 2 - xm[0][2] - .012) < 1e-7,
                f"{name}: sticker must sit within a -X lip corner")
        sticker_bounds[name] = [lo.tolist(), hi.tolist()]

    slo, shi = bounds(shelf)
    tlo, thi = bounds(tray)
    panels = [bounds(colliders[f"{TRAY_PATH}/{name}"], guide_bboxes)
              for name in ("Floor", "WallXM", "WallXP", "WallYM", "WallYP")]
    visual_pose = cache.GetLocalToWorldTransform(panels_mesh.GetPrim())
    visual_points = np.array([visual_pose.Transform(Gf.Vec3d(*v)) for v in panels_mesh.GetPointsAttr().Get()])
    require(visual_points.shape == (40, 3), "Expected the original five render panels")
    for points, (lo, hi) in zip(visual_points.reshape(5, 8, 3), panels):
        require(_error((points.min(axis=0), points.max(axis=0)), (lo, hi)) < 1e-7,
                "A kraft render panel does not match its original collider")
    panel_min = np.min([lo for lo, _ in panels], axis=0)
    panel_max = np.max([hi for _, hi in panels], axis=0)
    tray_size = panel_max - panel_min  # exclude the visual-only stickers
    require(_error(tray_size, (.270, .194, .030)) < 1e-7, f"Tray dimensions mismatch: {tray_size}")
    volumes = [np.prod(hi - lo) for lo, hi in panels]
    z_centers = [(lo[2] + hi[2]) / 2 - panel_min[2] for lo, hi in panels]
    require(abs(np.average(z_centers, weights=volumes) - tray_com[2]) < 1e-7, "Tray CoM is not volume weighted")
    require(abs(shi[2] - SHELF_TOP_Z) < 1e-6 and abs(panel_min[2] - shi[2] - .0005) < 1e-6,
            "Shelf or tray spawn height mismatch")
    prop_visual_bounds = _check_prop_clearance(stage, bottles)
    for path, (lo, hi) in prop_visual_bounds.items():
        variant, _ = placements[path]
        require(abs(lo[2] - shi[2] - .001) < 1e-6 and
                abs(hi[2] - lo[2] - BOTTLE_SPECS[variant].height_m) < 1e-6,
                f"{path}: bottle or shelf spawn height mismatch")
        bottle_report[variant]["visual_bounds_m"] = [lo.tolist(), hi.tolist()]

    # Verify zero 3D overlap between dynamic props (tray + bottles) and any static decor/stand mesh.
    dynamic_boxes = {TRAY_PATH: (tlo, thi), **prop_visual_bounds}
    for dpath, (dlo, dhi) in dynamic_boxes.items():
        for spath, (slo_s, shi_s) in static_decor.items():
            require(np.any(dhi < slo_s) or np.any(shi_s < dlo),
                    f"Dynamic prop {dpath} overlaps static decor {spath}")

    # Verify unobstructed task sightlines from top camera to tray & bottles, and
    # unobstructed overview_frame sightlines from interior camera to rack & pillar.
    top_eye = np.asarray(cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(f"{ROBOT_PATH}/base_link/rgb_top")).ExtractTranslation())
    task_targets = [((tlo + thi) / 2), *(((lo + hi) / 2) for lo, hi in prop_visual_bounds.values())]
    for target in task_targets:
        ray = target - top_eye
        dist = float(np.linalg.norm(ray))
        for spath, (slo_s, shi_s) in static_decor.items():
            require(not _ray_aabb_hit(top_eye, ray / dist, slo_s, shi_s, dist - .005),
                    f"Static decor {spath} occludes top RGB ray to task target {target}")
    ov_eye = np.asarray(RACK_OVERVIEW_VIEW[0])
    ov_targets = [np.array((.023, 0., -.28)), np.array((.42, 0., -.56)), np.array((.59, 0., .22)), np.array((.42, 0., .73))]
    for target in ov_targets:
        ray = target - ov_eye
        dist = float(np.linalg.norm(ray))
        for spath, (slo_s, shi_s) in static_decor.items():
            if spath.startswith(f"{DECOR_PATH}/LabFurniture/"):
                require(not _ray_aabb_hit(ov_eye, ray / dist, slo_s, shi_s, dist - .01),
                        f"Furniture {spath} occludes overview_frame sightline to {target}")

    return {"housing": housing_checks,
            "nominal_lighting": {**nominal_visuals, "key_angle_deg": key_angle,
                                 "key_source_direction": list(light_direction), **arch_fills},
            "lab_shell": {
                "usd": str(LAB_SHELL_USD),
                "terrazzo_floor_bounds_m": [shell_floor_lo.tolist(), shell_floor_hi.tolist()],
                "ceiling_bottom_z_m": float(ceil_lo[2]),
                "inner_walls_m": {"back_x": float(back_wall_lo[0]), "left_y": float(left_wall_lo[1]),
                                  "right_y": float(right_wall_hi[1]), "open_x_min": float(left_wall_lo[0])},
                "sky_backdrop_y_m": float(sky_hi[1]),
                "textures": sorted(shell_textures),
            },
            "shelf_finish": finish_report,
            "shelf_bounds_m": [slo.tolist(), shi.tolist()],
            "lower_shelf_collider_bounds_m": deck_ranges["LowerShelfTier"],
            "rack_deck_collider_bounds_m": deck_ranges, "rack_floor_m": floor_z, "rack_fixed_pose_clearance": rack_clearance,
            "workcell_decor": {
                "robot_stand_bounds_m": [stand_lo.tolist(), stand_hi.tolist()],
                "tape_3m_bounds_m": [tape_lo.tolist(), tape_hi.tolist()],
                "beef_jerky_bounds_m": [pouch_lo.tolist(), pouch_hi.tolist()],
                "gray_bin_bounds_m": [bin_lo.tolist(), bin_hi.tolist()],
                "upper_tier_drink_count": len(drink_bodies),
                "static_decor_mesh_count": len(static_decor),
            },
            "bottles": bottle_report,
            "tray_bounds_m": [tlo.tolist(), thi.tolist()], "tray_dimensions_m": tray_size.tolist(),
            "tray_mass_kg": tray_mass, "tray_com_m": tray_com,
            "tray_box_colliders": sorted(p.GetName() for p in colliders.values()),
            "tray_barcode_sticker_bounds_m": sticker_bounds}


def verify_static(bottle_variant: str = DEFAULT_BOTTLE_VARIANT, include_display_bottles: bool = True) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    cameras = build_stage(stage, bottle_variant=bottle_variant, include_display_bottles=include_display_bottles)
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    all_prims = list(Usd.PrimRange(robot, Usd.TraverseInstanceProxies()))
    joints = [p for p in all_prims if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)]
    joint_specs = independent_urdf_joints()
    names = [p.GetName() for p in joints]
    require(len(names) == len(joint_specs) and set(names) == set(joint_specs), f"Unexpected USD joints {names}")
    usd_limits = []
    for prim in joints:
        if prim.IsA(UsdPhysics.PrismaticJoint):
            joint = UsdPhysics.PrismaticJoint(prim)
            scale = 1.0
        else:
            joint = UsdPhysics.RevoluteJoint(prim)
            scale = np.pi / 180.0
        usd_limits.append([joint.GetLowerLimitAttr().Get() * scale, joint.GetUpperLimitAttr().Get() * scale])
    limit_error = _error(usd_limits, _expected_limits(names, joint_specs))
    require(limit_error < TOL, f"Authored joint limit error: {limit_error:.6g}")
    transform_at_zero = check_link_transforms(stage, joint_specs, dict.fromkeys(joint_specs, 0.0))
    rgb_extrinsic_world = {}
    cache = UsdGeom.XformCache()
    for name, path in cameras.items():
        camera = UsdGeom.Camera.Get(stage, path)
        width, height = CAMERAS[name].resolution
        cam = camera.GetCamera()
        fx = cam.focalLength / cam.horizontalAperture * width
        fy = cam.focalLength / cam.verticalAperture * height
        cx = width / 2 - cam.horizontalApertureOffset / cam.horizontalAperture * width
        cy = height / 2 + cam.verticalApertureOffset / cam.verticalAperture * height
        spec = CAMERAS[name]
        intrinsic_error = _error((fx, fy, cx, cy), (spec.fx, spec.fy, spec.cx, spec.cy))
        require(intrinsic_error < TOL, f"{name}: USD RGB intrinsics differ by {intrinsic_error:.6g} px")
        rgb_extrinsic_world[name] = list(cache.GetLocalToWorldTransform(camera.GetPrim()).ExtractTranslation())
    return {
        "articulation_roots": [str(p.GetPath()) for p in all_prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)],
        "robot_meshes": sum(p.IsA(UsdGeom.Mesh) for p in all_prims),
        "composed_layers": sorted(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath),
        "usd_limit_max_error": limit_error,
        "usd_zero_pose_max_error": transform_at_zero,
        "camera_xyz_world_m_at_zero": rgb_extrinsic_world,
        "workcell": check_workcell(stage, bottle_variant, include_display_bottles),
    }


def verify_live(env: OpenNeroSimEnv, output_dir: Path) -> dict:
    from PIL import Image
    from pxr import UsdGeom, UsdPhysics

    joint_specs = independent_urdf_joints()
    names = env.dof_names
    require(len(names) == len(joint_specs) and set(names) == set(joint_specs), f"Unexpected PhysX names {names}")
    actual_limits = env.get_dof_limits()
    max_limit_error = _error(actual_limits, _expected_limits(names, joint_specs))
    require(max_limit_error < TOL, f"PhysX/URDF limit mismatch: {max_limit_error:.6g}")

    signed = np.array([.03, -.06, .09, -.12, .15, -.18, .21, .083,
                       -.04, .07, -.10, .13, -.16, .19, -.22, .029])
    pose_checks = {}
    for label, q in (("zero", np.zeros(16)), ("signed", signed), ("ready", READY_Q16)):
        feedback = env.reset(q)
        expected = _expected_dofs(q)
        max_16d_error = _error(feedback, q)
        max_dof_error = _error(env.get_dof_positions(), [expected[n] for n in names])
        require(max_16d_error < TOL and max_dof_error < TOL, f"{label}: PhysX round-trip error exceeds tolerance")
        pose_checks[label] = {
            "policy_max_error": max_16d_error,
            "dof_max_error": max_dof_error,
            **check_link_transforms(env.stage, joint_specs, expected),
        }

    max_width_error = 0.0
    max_geometry_error = 0.0
    for left, right in ((0.0, 0.1), (0.01, 0.075), (0.05, 0.05), (0.1, 0.0)):
        q = READY_Q16.copy()
        q[[7, 15]] = left, right
        observed = env.reset(q)[[7, 15]]
        max_width_error = max(max_width_error, _error(observed, (left, right)))
        cache = UsdGeom.XformCache()
        for side, expected_width in (("left", left), ("right", right)):
            parent = env.stage.GetPrimAtPath(f"{ROBOT_PATH}/{side}_gripper_base")
            parent_inv = cache.GetLocalToWorldTransform(parent).GetInverse()
            y = []
            for i in (1, 2):
                finger = env.stage.GetPrimAtPath(f"{ROBOT_PATH}/{side}_gripper_link{i}")
                y.append((cache.GetLocalToWorldTransform(finger) * parent_inv).ExtractTranslation()[1])
            max_geometry_error = max(max_geometry_error, abs((y[0] - y[1]) - expected_width))
    require(max_width_error < TOL and max_geometry_error < TOL,
            f"Gripper width round trip failed: feedback {max_width_error:.6g}, geometry {max_geometry_error:.6g} m")

    # A real dynamics check: no reset/teleport between these commanded ticks.
    env.reset(READY_Q16)
    props = {path: env.stage.GetPrimAtPath(path) for path in env._prop_positions}
    cache = UsdGeom.XformCache()
    initial = {name: np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation()) for name, prim in props.items()}
    goal = READY_Q16.copy()
    goal[[0, 8]] = 0.09, -0.08
    goal[[7, 15]] = 0.035, 0.065
    after = env.step(goal)
    for _ in range(19):
        after = env.step(goal)
    require(np.all((after[[0, 8]] - READY_Q16[[0, 8]]) * goal[[0, 8]] > 0.001),
            f"Signed motor targets did not move the actual articulation: {after[[0, 8]]}")
    require(np.all(after[[7, 15]] > 0.02), f"Gripper drives failed to open: {after[[7, 15]]}")
    env.get_camera_rgb()  # syncs the rigid-body poses without stepping the simulation
    cache = UsdGeom.XformCache()
    settled = {}
    for name, prim in props.items():
        pose = cache.GetLocalToWorldTransform(prim)
        after_xyz = np.array(pose.ExtractTranslation())
        drop = float(initial[name][2] - after_xyz[2])
        expected_drop = .0005 if name == TRAY_PATH else .001
        require(abs(drop - expected_drop) < .0003 and abs(after_xyz[2] - SHELF_TOP_Z) < .0003 and
                np.linalg.norm(initial[name][:2] - after_xyz[:2]) < .003 and pose.ExtractRotationMatrix()[2][2] > .999,
                f"Dynamic {name} did not settle upright on the shelf: {initial[name]} → {after_xyz}")
        settled[name] = (drop, after_xyz.tolist())

    _check_prop_clearance(env.stage, {path: props[path] for path in env._bottle_placements})

    def mass_and_com(path):
        view = env._rigid_props[path]
        return float(view.get_masses().numpy().item()), view.get_coms()[0].numpy()[0]

    sample = env.randomize_bottle_physics(np.random.default_rng(42))
    expected_mass, expected_com = sample_bottle_mass_and_com(sample["variant"], np.random.default_rng(42))
    bottle_mass = UsdPhysics.MassAPI(props[BOTTLE_PATH])
    live_mass, live_com = mass_and_com(BOTTLE_PATH)
    require(abs(live_mass - expected_mass) < 1e-6 and _error(live_com, expected_com) < 1e-6 and
            abs(bottle_mass.GetMassAttr().Get() - expected_mass) < 1e-6 and
            _error(bottle_mass.GetCenterOfMassAttr().Get(), expected_com) < 1e-6,
            f"Bottle randomization did not update USD and PhysX: {sample}; tensor values {live_mass}, {live_com}")

    env.reset(READY_Q16)
    nominal_top = env.get_camera_rgb()["top"].astype(np.float32)
    # Force a noticeable displacement, step once, and inspect the very first
    # RGB frame after reset. A tensor-only teleport can leave stale USD/RTX.
    displaced = {}
    for path, spawn in env._prop_positions.items():
        shift = (0., -.115, 0.) if path == BOTTLE_PATH else (.045, 0., 0.)
        displaced[path] = np.asarray(spawn) + shift
        env._rigid_props[path].set_world_poses(positions=[displaced[path]])
    env.step(READY_Q16)
    moved_top = env.get_camera_rgb()["top"].astype(np.float32)
    for path, target in displaced.items():
        xyz = env._rigid_props[path].get_world_poses()[0].numpy()[0]
        require(_error(xyz[:2], target[:2]) < .005,
                f"{path}: prop displacement to {target} did not reach PhysX: {xyz}")
    env.reset(READY_Q16)
    cache = UsdGeom.XformCache()
    for path, spawn in env._prop_positions.items():
        pose = cache.GetLocalToWorldTransform(props[path])
        xyz, rotation = pose.ExtractTranslation(), np.asarray(pose.ExtractRotationMatrix())
        require(_error(xyz, spawn) < 1e-6 and _error(rotation, np.eye(3)) < 1e-6,
                f"{path}: USD reset pose differs from spawn {spawn}: xyz={xyz}, rotation={rotation}")
    frames = env.get_camera_rgb()
    reset_top = frames["top"].astype(np.float32)
    changed = np.max(np.abs(moved_top - nominal_top), axis=2) > 55.
    require(np.count_nonzero(changed) > 1000, "Prop displacement did not register in top RGB")
    reset_error = float(np.abs(reset_top[changed] - nominal_top[changed]).mean())
    moved_error = float(np.abs(reset_top[changed] - moved_top[changed]).mean())
    require(reset_error < .4 * moved_error,
            f"First RGB frame after reset shows stale prop positions: reset error {reset_error}, moved error {moved_error}")
    bottle_checks = {}
    for path, (variant, spawn) in env._bottle_placements.items():
        positions, orientations = env._rigid_props[path].get_world_poses()
        xyz, quat = positions.numpy()[0], orientations.numpy()[0]
        require(_error(xyz, spawn) < 1e-6 and _error(np.abs(quat), (1., 0., 0., 0.)) < 1e-6,
                f"{path}: reset did not restore the spawn pose {spawn}: xyz={xyz}, quat={quat}")
        mass, com = mass_and_com(path)
        if path != BOTTLE_PATH:
            nominal = UsdPhysics.MassAPI(props[path])
            require(abs(mass - nominal.GetMassAttr().Get()) < 1e-6 and
                    _error(com, nominal.GetCenterOfMassAttr().Get()) < 1e-6,
                    f"{path}: display bottle did not retain its nominal mass and CoM")
        bottle_checks[variant] = {"path": path, "settle_m": settled[path][0], "settled_xyz_m": settled[path][1],
                                  "reset_xyz_m": xyz.tolist(), "mass_kg": mass, "com_m": com.tolist()}
    require(set(frames) == set(CAMERAS), f"Unexpected rendered camera names {list(frames)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb_checks = {}
    for name, image in frames.items():
        width, height = CAMERAS[name].resolution
        require(image.shape == (height, width, 3) and image.dtype == np.uint8 and image.flags.c_contiguous,
                f"{name}: malformed frame: {image.shape}, {image.dtype}")
        spatial_std = float(np.max(image.std(axis=(0, 1))))
        require(spatial_std > 2.0, f"{name}: RGB frame is blank or effectively constant (std {spatial_std:.3f})")
        path = output_dir / f"sim_{name}.png"
        Image.fromarray(image).save(path)
        rgb_checks[name] = {"path": str(path), "shape": list(image.shape), "dtype": str(image.dtype),
                            "min": int(image.min()), "max": int(image.max()), "spatial_std": spatial_std}
    return {
        "native_dof_names": names,
        "physx_limit_max_error": max_limit_error,
        "pose_round_trips": pose_checks,
        "width_feedback_max_error_m": max_width_error,
        "width_link_separation_max_error_m": max_geometry_error,
        "signed_motor_motion_rad": (after[[0, 8]] - READY_Q16[[0, 8]]).tolist(),
        "gripper_motor_opening_m": after[[7, 15]].tolist(),
        "bottles": bottle_checks,
        "first_reset_rgb": {"changed_pixels": int(np.count_nonzero(changed)),
                            "mae_to_nominal": reset_error, "mae_to_displaced": moved_error},
        "tray_settle_m": settled[TRAY_PATH][0],
        "tray_settled_xyz_m": settled[TRAY_PATH][1],
        "bottle_randomization": {**sample, "physx_mass_kg": live_mass, "physx_com_m": live_com.tolist()},
        "rgb": rgb_checks,
        "visual_randomization": _check_visual_randomization(env, frames),
    }


def render_previews(env: OpenNeroSimEnv, output_dir: Path) -> dict:
    from PIL import Image, ImageDraw
    from pxr import Gf, Usd, UsdGeom

    has_real_videos = (
        DATASET is not None
        and all((DATASET / f"videos/observation.images.{name}/chunk-000/file-000.mp4").is_file() for name in CAMERAS)
    )
    real = {}
    if has_real_videos:
        for name, spec in CAMERAS.items():
            w, h = spec.resolution
            video = DATASET / f"videos/observation.images.{name}/chunk-000/file-000.mp4"
            # Ep0 starts at frame 0 of these first video shards; decode by frame index.
            select = "+".join(f"eq(n\\,{i})" for i in REAL_POSES)
            raw = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1", "-i", str(video),
                 "-vf", f"select={select}", "-vsync", "0", "-frames:v", str(len(REAL_POSES)),
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, timeout=45,
            ).stdout
            real[name] = np.frombuffer(raw, dtype=np.uint8).reshape(len(REAL_POSES), h, w, 3)

    reports = {}
    for i, (frame, q16) in enumerate(REAL_POSES.items()):
        q_error = _error(env.reset(q16), q16)
        require(q_error < TOL, f"ep0 f{frame}: state replay error {q_error:.6g}")
        frames = env.get_camera_rgb()
        if has_real_videos:
            card = Image.new("RGB", (2 * 848, 44 + 3 * 505), (20, 25, 31))
            draw = ImageDraw.Draw(card)
            draw.text((10, 12), f"Real | episode 0 / frame {frame}", fill="white")
            draw.text((858, 12), "Isaac Sim | same robot state, nominal layout", fill="white")
            for row, (name, img) in enumerate(frames.items()):
                y = 44 + row * 505
                draw.text((10, y), name, fill="white")
                draw.text((858, y), name, fill="white")
                card.paste(Image.fromarray(real[name][i]), (0, y + 19))
                card.paste(Image.fromarray(img), (848, y + 19))
                Image.fromarray(real[name][i]).save(output_dir / f"real_ep0_f{frame}_{name}.png")
                Image.fromarray(img).save(output_dir / f"sim_ep0_f{frame}_{name}.png")
            path = output_dir / f"compare_ep0_f{frame}.png"
        else:
            card = Image.new("RGB", (848, 44 + 3 * 505), (20, 25, 31))
            draw = ImageDraw.Draw(card)
            draw.text((10, 12), f"Isaac Sim | replay pose f{frame} (no real dataset mounted)", fill="white")
            for row, (name, img) in enumerate(frames.items()):
                y = 44 + row * 505
                draw.text((10, y), name, fill="white")
                card.paste(Image.fromarray(img), (0, y + 19))
                Image.fromarray(img).save(output_dir / f"sim_ep0_f{frame}_{name}.png")
            path = output_dir / f"sim_ep0_f{frame}.png"
        card.save(path)
        reports[str(frame)] = {"path": str(path), "state_16d": list(q16), "state_error": q_error}

    env.reset(REAL_POSES[0])
    cache = UsdGeom.XformCache()
    views = {
        "overview_frame": RACK_OVERVIEW_VIEW,
        "room_architecture": ROOM_ARCH_VIEW,
        "overview_top": ((.34, 0., 2.05), (.34, 0., .13), (1., 0., 0.), 34.),
    }
    if env._include_display_bottles:
        # Face the labels across the shelf; show the real props, not a duplicate lineup.
        views["bottles_lineup"] = ((.19, .043, .53), (.635, .043, .325), (0., 0., 1.), 26.)
    for side, offset in (("left", .17), ("right", -.17)):
        gripper = env.stage.GetPrimAtPath(f"{ROBOT_PATH}/{side}_gripper_base")
        pose = cache.GetLocalToWorldTransform(gripper)
        eye = tuple(pose.Transform(Gf.Vec3d(-.21, offset, .17)))
        aim = tuple(pose.Transform(Gf.Vec3d(-.043, 0., .071)))
        views[f"wrist_{side}_closeup"] = (eye, aim, (0., 0., 1.), 54.)
    extent = (1200, 840)
    overview = {}
    for name, img in env.render_inspection_rgb(views, extent).items():
        require(img.shape == (extent[1], extent[0], 3) and img.dtype == np.uint8 and
                np.max(img.std(axis=(0, 1))) > 2., f"{name}: invalid inspection render {img.shape}")
        if name in ("overview_frame", "room_architecture"):
            spatial_std = float(np.max(img.std(axis=(0, 1))))
            require(spatial_std > 20., f"{name}: expected room/rack view, not a flat wall (RGB std={spatial_std:.2f})")
        path = output_dir / f"{name}.png"
        Image.fromarray(img).save(path)
        overview[name] = str(path)
    # Snapshot the authored composition without temporary render products;
    # joint values in this file are the asset defaults, not the replay pose.
    stage = Usd.Stage.CreateInMemory()
    build_stage(stage, bottle_variant=env._bottle_variant, include_display_bottles=env._include_display_bottles)
    usd = output_dir / "opennero_workcell.usd"
    require(stage.Export(str(usd)), f"Export failed: {usd}")
    return {"real_vs_sim": reports, "inspection": overview, "usd": str(usd)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-only", action="store_true", help="validate composed USD with no Isaac runtime")
    parser.add_argument("--active-gpu", "--gpu", type=int, default=1, help="Kit/Vulkan renderer device index")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="output directory for RGB PNGs and JSON")
    args = parser.parse_args()
    if args.static_only:
        print(json.dumps({"static": verify_static()}, indent=2), flush=True)
        return
    # Kit ships its own pxr ABI. Do not import standalone OpenUSD before Kit.
    with OpenNeroSimEnv(active_gpu=args.active_gpu) as env:
        output_dir = args.output_dir.resolve()
        report = {"static": verify_static(), "live": verify_live(env, output_dir),
                  "previews": render_previews(env, output_dir)}
        (output_dir / "verify_asset.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
