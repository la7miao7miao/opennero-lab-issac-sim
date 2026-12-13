"""A standalone Isaac Sim 6 scene for the OpenNero 16D policy interface.

Importing this module does not import or launch Kit. The environment owns one
SimulationApp and must be constructed, used, and closed on the same thread.
Kit's documented fast shutdown exits the standalone process from close();
flush files and finish all other resources before leaving the context.
"""
from __future__ import annotations

from contextlib import ExitStack
import math
from pathlib import Path
import struct
import traceback
from typing import Sequence

import numpy as np

from opennero_sim.asset_spec import (
    BOTTLE_SPECS,
    BRACKET_PATH,
    BRACKET_QUAT_WXYZ,
    BRACKET_XYZ_M,
    CAMERAS,
    D405_BODY_QUAT_WXYZ,
    D405_BODY_XYZ_M,
    D405_STL_PATH,
    DEFAULT_BOTTLE_VARIANT,
    DofMap,
    FINGER_NAMES,
    GRIPPER_CONTACT_OFFSET_M,
    GRIPPER_DAMPING,
    GRIPPER_DYNAMIC_FRICTION,
    GRIPPER_MAX_FORCE_N,
    GRIPPER_REST_OFFSET_M,
    GRIPPER_RESTITUTION,
    GRIPPER_STATIC_FRICTION,
    GRIPPER_STIFFNESS,
    READY_Q16,
    SHELF_ROOM_USD,
    SIDES,
    TRAY_USD,
    USD_PATH,
    sample_bottle_mass_and_com,
)

ROBOT_PATH = "/World/dual_nero"
ROOM_PATH = "/World/WorkcellRoom"
LAB_SHELL_PATH = "/World/LabShell"
ROBOT_STAND_PATH = "/World/RobotStand"
DECOR_PATH = "/World/WorkcellDecor"
BOTTLE_PATH = "/World/BlueBottle"
TRAY_PATH = "/World/CardboardTray"
# Preview placement: f390 right finger datum ~(.635,-.229,.310) m;
# allow ~100 mm from the bottle base to the gripping band. Not a measured shelf.
SHELF_TOP_Z = .21
ROOM_POSITION_M = (.48, -.04, SHELF_TOP_Z - .065)
ROOM_QUAT_WXYZ = (2**-.5, 0., 0., -2**-.5)
BOTTLE_POSITION_M = (.635, -.229, SHELF_TOP_Z + .001)
# Display bottles are on the left of the tray when viewed from the robot.
_DISPLAY_BOTTLE_POSITIONS_M = ((.635, .215, SHELF_TOP_Z + .001), (.635, .315, SHELF_TOP_Z + .001))
TRAY_POSITION_M = (.59, 0., SHELF_TOP_Z + .0005)
GRIPPER_MATERIAL_PATH = "/World/Materials/GripperRubberPhysMat"
D405_BRACKET_MATERIAL_PATH = "/World/Materials/D405BracketPLA"
D405_HOUSING_MATERIAL_PATH = "/World/Materials/D405Housing"
LOWER_SHELF_PATH = f"{ROOM_PATH}/LowerShelfTier"
SHELF_PHYSICS_MATERIAL_PATH = f"{ROOM_PATH}/Looks/ShelfPhysicsMat"
LAB_SHELL_USD = TRAY_USD.parent / "lab_room_shell.usd"
_TEXTURE_DIR = TRAY_USD.parent / "textures"
SHELF_MATTE_TEXTURE_PATH = _TEXTURE_DIR / "shelf_white_matte_srgb.jpg"
BEEF_POUCH_TEXTURE_PATH = _TEXTURE_DIR / "beef_jerky_pouch.png"
PEGBOARD_TEXTURE_PATH = _TEXTURE_DIR / "pegboard_white.png"
# Interior overview inside the expanded 4.23×3.90×3.20 m architectural lab shell.
RACK_OVERVIEW_VIEW = ((-1.35, -1.28, .88), (.38, 0., .18), (0., 0., 1.), 21.)
ROOM_ARCH_VIEW = ((-1.92, 1.52, 1.05), (.35, -.45, .65), (0., 0., 1.), 16.)
_RACK_ADDED_DECKS = (("UpperShelfTier", .716, .740), ("LowerShelfTier2", -.364, -.340),
                     ("BottomShelfDeck", -.575, -.551))
_V2_OBSOLETE_FURNITURE = (
    "LeftWorkstationDesk", "LeftMonitorBezel", "LeftMonitorScreen",
    "RightServerBase", "RightWhiteCabinet",
    "RightBlueDrawer_0", "RightBlueDrawer_1", "RightBlueDrawer_2", "RightBlueDrawer_3",
    "RightDrawerGap_0", "RightDrawerGap_1", "RightDrawerGap_2", "RightDrawerGap_3",
    "RightCardboardBoxLower", "RightCardboardBoxUpper",
)
_V2_REPLACED_SHELL_VISUALS = ("BackWall", "LeftWall", "RightWall", "Floor")
AMBIENT_LIGHT_PATH = "/World/Ambient"
KEY_LIGHT_PATH = "/World/Key"
FRONT_FILL_LIGHT_PATH = "/World/FrontFill"
FLOOR_FILL_LIGHT_PATH = "/World/FloorFill"
WINDOW_PORTAL_LIGHT_PATH = "/World/WindowPortal"
CEILING_LIGHT_CENTERS_XY = ((-.75, -.85), (-.75, .85), (.65, -.85), (.65, .85))
CEILING_LIGHT_PATHS = tuple(f"/World/CeilingLight_{i}" for i in range(len(CEILING_LIGHT_CENTERS_XY)))
# Daylight key shining through the right-wall window opening (y=-1.99, x∈[-1.50,1.05],
# z∈[0.38,2.22]) onto the task shelf, ESD table and terrazzo floor. Architectural lights
# (ceiling panels, window portal, key, dome) carry the scene; local fills stay minimal.
_NOMINAL_KEY_ROTATE_XYZ_DEG = (56., -15., 0.)
_NOMINAL_KEY_COLOR = (.99, .99, .98)
_NOMINAL_KEY_ANGLE_DEG = 26.
_NOMINAL_KEY_INTENSITY = 1850.
_NOMINAL_DOME_INTENSITY = 380.
_NOMINAL_CEILING_LIGHT_INTENSITY = 6500.
_NOMINAL_WINDOW_PORTAL_INTENSITY = 3600.
_NOMINAL_FILL_INTENSITY = 2000.
_NOMINAL_FLOOR_FILL_INTENSITY = 500.
LEGACY_WRIST_LINKS = tuple(f"{side}_{link}" for side in SIDES for link in ("camera_stand_link", "camera_link"))


def bottle_placements(bottle_variant: str, include_display_bottles: bool) -> dict[str, tuple[str, tuple[float, float, float]]]:
    """Map rigid-body prim paths to bottle variants and rack coordinates."""
    if bottle_variant not in BOTTLE_SPECS:
        raise ValueError(f"Unknown bottle variant {bottle_variant!r}; choose from {', '.join(BOTTLE_SPECS)}")
    placed = {BOTTLE_PATH: (bottle_variant, BOTTLE_POSITION_M)}
    if include_display_bottles:
        variants = (variant for variant in BOTTLE_SPECS if variant != bottle_variant)
        for variant, position in zip(variants, _DISPLAY_BOTTLE_POSITIONS_M, strict=True):
            placed[f"/World/Bottle_{variant}"] = (variant, position)
    return placed


def _d405_stl():
    """Read the binary vendor STL, returning welded points in meters and faces."""
    data = D405_STL_PATH.read_bytes()
    record = np.dtype([("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("flags", "<u2")])
    count = struct.unpack_from("<I", data, 80)[0]
    if not count or len(data) != 84 + count * record.itemsize:
        raise ValueError(f"Malformed binary STL: {D405_STL_PATH}")
    vertices = np.frombuffer(data, dtype=record, offset=84)["verts"].reshape(-1, 3)
    points, faces = np.unique(vertices, axis=0, return_inverse=True)
    return points * .001, faces.reshape(-1, 3)


def _author_pose(xform, xyz, quat):
    from pxr import Gf, UsdGeom

    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in xyz]))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(quat[0]), Gf.Vec3d(*[float(x) for x in quat[1:]])))


def _look(stage, path, *, color, roughness, metallic, clearcoat: float = 0., opacity: float = 1.):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if clearcoat > 0.:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(max(.08, roughness * .6))
    if opacity < 1.:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _textured_look(stage, path, texture_path: Path, *, roughness: float, metallic: float = 0.,
                   clearcoat: float = 0., wrap: str = "repeat"):
    from pxr import Sdf, UsdShade

    resolved = Path(texture_path).resolve(strict=True)
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if clearcoat > 0.:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(max(.1, roughness * .6))
    uv = UsdShade.Shader.Define(stage, f"{path}/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    uv_out = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, f"{path}/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(resolved)))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
    rgb_out = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb_out)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _override_shelf_finish(stage):
    from pxr import Gf, Sdf, UsdShade

    # Stronger scene opinions only: leave V2 source USD untouched. Tone down
    # shelf paint albedo via a scaled copy of V2 grain so the painted deck
    # lands near 145-175 RGB in f0 task views without overexposing.
    for material, roughness, clearcoat in (("WhiteShelfPainted", .48, .03), ("ClearPriceRail", .34, .12)):
        shader = UsdShade.Shader.Get(stage, f"{ROOM_PATH}/Looks/{material}/PreviewSurface")
        if not shader:
            raise RuntimeError(f"V2 room is missing its shelf surface: {material}")
        shader.GetInput("metallic").Set(0.)
        shader.GetInput("roughness").Set(roughness)
        shader.GetInput("clearcoat").Set(clearcoat)
        shader.GetInput("clearcoatRoughness").Set(roughness)
        if material == "WhiteShelfPainted":
            tex = UsdShade.Shader.Get(stage, f"{ROOM_PATH}/Looks/{material}/DiffuseTex")
            if not tex:
                raise RuntimeError("V2 room is missing WhiteShelfPainted/DiffuseTex")
            tex.GetInput("file").Set(Sdf.AssetPath(str(SHELF_MATTE_TEXTURE_PATH.resolve(strict=True))))
        elif material == "ClearPriceRail":
            shader.GetInput("diffuseColor").Set(Gf.Vec3f(.56, .575, .585))


def _rack_panel(stage, name, points, faces, material):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, f"{ROOM_PATH}/{name}")
    xyz = [Gf.Vec3f(*p) for p in points]
    mesh.CreatePointsAttr(xyz)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(xyz))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                           UsdGeom.Tokens.faceVarying)
    uv = []
    for face in faces:
        corners = np.asarray([points[i] for i in face])
        # Project each side to its two dominant axes for the existing paint grain.
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        plane = np.delete(corners, np.argmax(np.abs(normal)), axis=1)
        uv.extend(Gf.Vec2f(*p) for p in (plane - plane.min(axis=0)) / np.ptp(plane, axis=0))
    st.Set(uv)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh.GetPrim()


def _rack_box(stage, name, lo, hi, material):
    x, y, z = lo
    u, v, w = hi
    return _rack_panel(stage, name,
                       ((x, y, z), (u, y, z), (u, v, z), (x, v, z), (x, y, w), (u, y, w), (u, v, w), (x, v, w)),
                       ((4, 5, 6, 7), (0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
                       material)


def _rack_bracket(stage, name, x_mid, front, rear, underside, material):
    points = tuple((x, y, z) for x in (x_mid - .011, x_mid + .011)
                   for y, z in ((front, underside), (rear, underside - .124), (rear, underside)))
    faces = ((2, 1, 0), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))
    _rack_panel(stage, name, points, faces, material)


def _add_shelf_collider(stage, deck_name, bounds, material):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    collider = UsdGeom.Cube.Define(stage, f"{ROOM_PATH}/Colliders/{deck_name}Col")
    collider.CreateSizeAttr(1.)
    collider.CreateExtentAttr([Gf.Vec3f(-.5), Gf.Vec3f(.5)])
    collider.AddTranslateOp().Set(bounds.GetMidpoint())
    collider.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(bounds.GetSize())
    collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
    collider.MakeInvisible()
    prim = collider.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.002)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _build_five_tier_shelf(stage):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    room = stage.GetPrimAtPath(ROOM_PATH)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

    def room_bounds(name):
        prim = stage.GetPrimAtPath(f"{ROOM_PATH}/{name}")
        bounds = bbox.ComputeRelativeBound(prim, room).ComputeAlignedRange()
        if not prim.IsA(UsdGeom.Mesh) or bounds.IsEmpty() or min(bounds.GetSize()) <= 0.:
            raise RuntimeError(f"Invalid V2 shelf bounds for {name}: {bounds}")
        return bounds

    paint = UsdShade.Material.Get(stage, f"{ROOM_PATH}/Looks/WhiteShelfPainted")
    rail = UsdShade.Material.Get(stage, f"{ROOM_PATH}/Looks/ClearPriceRail")
    physics = UsdShade.Material.Get(stage, SHELF_PHYSICS_MATERIAL_PATH)
    if not physics or not physics.GetPrim().HasAPI(UsdPhysics.MaterialAPI) or not paint or not rail:
        raise RuntimeError("V2 room is missing its shelf paint, price rail or physics material")

    # Room-local +Y points away from the robot. Align both horizontal
    # dimensions of the original lower deck with the unchanged task deck,
    # preserving the lower deck's height, thickness, authored UVs and material.
    task = room_bounds("ShelfTop")
    source_lower = room_bounds("LowerShelfTier")
    deck = UsdGeom.Xformable(stage.GetPrimAtPath(LOWER_SHELF_PATH))
    local_lower = bbox.ComputeUntransformedBound(deck.GetPrim()).ComputeAlignedRange()
    task_mid, task_size = task.GetMidpoint(), task.GetSize()
    local_mid, local_size = local_lower.GetMidpoint(), local_lower.GetSize()
    scale = Gf.Vec3d(task_size[0] / local_size[0], task_size[1] / local_size[1], 1.)
    deck.ClearXformOpOrder()
    deck.AddTranslateOp().Set(Gf.Vec3d(task_mid[0] - local_mid[0] * scale[0], task_mid[1] - local_mid[1] * scale[1],
                                     source_lower.GetMidpoint()[2] - local_mid[2]))
    deck.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(scale)
    stage.GetPrimAtPath(f"{ROOM_PATH}/FoamStripRight").SetActive(False)
    bbox.Clear()
    lower = room_bounds("LowerShelfTier")
    _add_shelf_collider(stage, "LowerShelfTier", lower, physics)

    x_min, front, _ = task.GetMin()
    x_max, rear, _ = task.GetMax()
    origin_z = ROOM_POSITION_M[2]
    decks = {"ShelfTop": task}
    for name, world_bottom, world_top in _RACK_ADDED_DECKS:
        lo, hi = (x_min, front, world_bottom - origin_z), (x_max, rear, world_top - origin_z)
        _rack_box(stage, name, lo, hi, paint)
        bounds = room_bounds(name)
        _add_shelf_collider(stage, name, bounds, physics)
        decks[name] = bounds
    decks["LowerShelfTier"] = lower

    for name, bounds in decks.items():
        if name in ("ShelfTop", "BottomShelfDeck"):
            continue
        x0, _, z0 = bounds.GetMin()
        x1, _, z1 = bounds.GetMax()
        _rack_box(stage, f"{name}PriceRail", (x0, front - .008, z0), (x1, front, z1 + .002), rail)

    # Extend the rack to the source floor, not the robot's z=0 frame. The lower
    # backboard joins the authored backboard without changing its geometry.
    floor_top = room_bounds("Floor").GetMax()[2]
    base = decks["BottomShelfDeck"]
    base_bottom, base_top = base.GetMin()[2], base.GetMax()[2]
    _rack_box(stage, "BottomShelfKickplate", (x_min, front - .008, floor_top), (x_max, front, base_top), paint)
    back_lo = room_bounds("ShelfBackboard").GetMin()
    back_hi = room_bounds("ShelfBackboard").GetMax()
    _rack_box(stage, "LowerShelfBackboard", (back_lo[0], back_lo[1], base_bottom),
              (back_hi[0], back_hi[1], back_lo[2]), paint)

    for side, sign in (("Left", -1), ("Right", 1)):
        post = room_bounds(f"{side}SlottedPost")
        post_lo, post_hi, post_center = post.GetMin(), post.GetMax(), post.GetMidpoint()
        _rack_box(stage, f"{side}ShelfPostExtension", (post_lo[0], post_lo[1], floor_top),
                  (post_hi[0], post_hi[1], post_lo[2]), paint)
        _rack_box(stage, f"{side}ShelfBaseFoot", (post_center[0] - .0275, front, floor_top),
                  (post_center[0] + .0275, post_hi[1], base_top), paint)
        for name, bounds in decks.items():
            if name != "BottomShelfDeck":
                _rack_bracket(stage, f"{name}{side}Bracket", post_center[0] - sign * .020,
                              front + .022, post_center[1], bounds.GetMin()[2], paint)


def _world_mesh(stage, path, points, faces, material, *, uv=None, tile_m: float | None = None):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    xyz = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in points]
    mesh.CreatePointsAttr(xyz)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(xyz))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for face in faces for i in face])
    if uv is not None or tile_m is not None:
        st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying,
        )
        if uv is not None:
            st.Set([Gf.Vec2f(float(u), float(v)) for u, v in uv])
        else:
            coords = []
            for face in faces:
                corners = np.asarray([points[i] for i in face], dtype=float)
                normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
                plane = np.delete(corners, int(np.argmax(np.abs(normal))), axis=1)
                origin = plane.min(axis=0)
                coords.extend(Gf.Vec2f(float(p[0]), float(p[1])) for p in (plane - origin) / tile_m)
            st.Set(coords)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh.GetPrim()


def _world_box(stage, path, lo, hi, material, *, tile_m: float | None = None):
    x, y, z = lo
    u, v, w = hi
    pts = ((x, y, z), (u, y, z), (u, v, z), (x, v, z),
           (x, y, w), (u, y, w), (u, v, w), (x, v, w))
    faces = ((4, 5, 6, 7), (0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return _world_mesh(stage, path, pts, faces, material, tile_m=tile_m)


def _world_annulus(stage, path, center_xy, z0, z1, r_in, r_out, material, *, segments: int = 36):
    cx, cy = center_xy
    angles = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    pts = []
    for r, z in ((r_out, z0), (r_out, z1), (r_in, z1), (r_in, z0)):
        for a in angles:
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
    faces = []
    n = segments
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))                # outer wall
        faces.append((n + i, n + j, 2 * n + j, 2 * n + i))  # top ring
        faces.append((2 * n + i, 2 * n + j, 3 * n + j, 3 * n + i))  # inner wall
        faces.append((3 * n + i, 3 * n + j, j, i))        # bottom ring
    return _world_mesh(stage, path, pts, faces, material)


def _world_revolved(stage, path, center_xy, z_base, profile_rz, material, *, segments: int = 20):
    cx, cy = center_xy
    angles = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    rings = [(r, z_base + z) for r, z in profile_rz]
    pts = [(cx, cy, rings[0][1]), (cx, cy, rings[-1][1])]
    for r, z in rings:
        for a in angles:
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
    faces = []
    n = segments
    # Bottom cap (outward -Z)
    for i in range(n):
        j = (i + 1) % n
        faces.append((0, 2 + j, 2 + i))
    # Side quads
    for k in range(len(rings) - 1):
        b0, b1 = 2 + k * n, 2 + (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((b0 + i, b0 + j, b1 + j, b1 + i))
    # Top cap (outward +Z)
    top = 2 + (len(rings) - 1) * n
    for i in range(n):
        j = (i + 1) % n
        faces.append((1, top + i, top + j))
    return _world_mesh(stage, path, pts, faces, material)


def _build_robot_stand(stage):
    from pxr import UsdGeom

    UsdGeom.Scope.Define(stage, ROBOT_STAND_PATH)
    looks = f"{ROBOT_STAND_PATH}/Looks"
    UsdGeom.Scope.Define(stage, looks)
    dark_anodized = _look(stage, f"{looks}/DarkAnodizedAluminum", color=(.14, .15, .16), roughness=.42, metallic=.35)
    slot_dark = _look(stage, f"{looks}/SlotGroove", color=(.035, .038, .042), roughness=.65, metallic=.25)
    silver_alu = _look(stage, f"{looks}/SilverAluminum", color=(.62, .64, .66), roughness=.38, metallic=.45)
    red_bracket = _look(stage, f"{looks}/RedGusset", color=(.68, .10, .10), roughness=.42, metallic=.20)

    # Top anodized aluminum mounting plate interfacing with base_link at z=0.0.
    _world_box(stage, f"{ROBOT_STAND_PATH}/AdapterPlate", (-.095, -.155, -.012), (.145, .155, 0.), dark_anodized)
    for idx, (bx, by) in enumerate(((-.075, -.135), (.125, -.135), (-.075, .135), (.125, .135))):
        _world_box(stage, f"{ROBOT_STAND_PATH}/PlateBolt_{idx}",
                   (bx - .007, by - .007, -.018), (bx + .007, by + .007, -.012), slot_dark)

    # 80×80 mm dark anodized T-slot vertical pillar centered under base_link.
    px0, px1 = -.017, .063
    py0, py1 = -.040, .040
    pz0, pz1 = -.565, -.012
    _world_box(stage, f"{ROBOT_STAND_PATH}/PillarCore", (px0, py0, pz0), (px1, py1, pz1), dark_anodized)
    # Recessed twin T-slot grooves along all four vertical faces of the 80×80 profile.
    for side, off in (("XM", -.001), ("XP", .001)):
        x = px0 if side == "XM" else px1
        for k, gy in enumerate((-.020, .020)):
            lo = (min(x, x + off), gy - .0045, pz0 + .004)
            hi = (max(x, x + off), gy + .0045, pz1 - .004)
            _world_box(stage, f"{ROBOT_STAND_PATH}/PillarSlot_{side}_{k}", lo, hi, slot_dark)
    for side, off in (("YM", -.001), ("YP", .001)):
        y = py0 if side == "YM" else py1
        for k, gx in enumerate((.003, .043)):
            lo = (gx - .0045, min(y, y + off), pz0 + .004)
            hi = (gx + .0045, max(y, y + off), pz1 - .004)
            _world_box(stage, f"{ROBOT_STAND_PATH}/PillarSlot_{side}_{k}", lo, hi, slot_dark)
    # Red angle gussets under the adapter plate (visible in real stand photos).
    for name, lo, hi in (
        ("TopGussetXM", (px0 - .028, -.018, -.052), (px0, .018, -.012)),
        ("TopGussetXP", (px1, -.018, -.052), (px1 + .028, .018, -.012)),
        ("TopGussetYM", (.005, py0 - .028, -.052), (.041, py0, -.012)),
        ("TopGussetYP", (.005, py1, -.052), (.041, py1 + .028, -.012)),
    ):
        _world_box(stage, f"{ROBOT_STAND_PATH}/{name}", lo, hi, red_bracket)

    # H-shaped brushed silver floor base resting cleanly on floor z=-0.605.
    floor_z = -.605
    _world_box(stage, f"{ROBOT_STAND_PATH}/HFrameCrossbar", (px0, -.300, floor_z), (px1, .300, -.565), silver_alu)
    _world_box(stage, f"{ROBOT_STAND_PATH}/HFrameLeftRail", (-.260, .260, floor_z), (.340, .300, -.565), silver_alu)
    _world_box(stage, f"{ROBOT_STAND_PATH}/HFrameRightRail", (-.260, -.300, floor_z), (.340, -.260, -.565), silver_alu)
    for name, lo, hi in (
        ("BaseGussetYM", (.003, py0 - .038, -.565), (.043, py0, -.520)),
        ("BaseGussetYP", (.003, py1, -.565), (.043, py1 + .038, -.520)),
        ("BaseGussetXM", (px0 - .034, -.020, -.565), (px0, .020, -.525)),
        ("BaseGussetXP", (px1, -.020, -.565), (px1 + .034, .020, -.525)),
    ):
        _world_box(stage, f"{ROBOT_STAND_PATH}/{name}", lo, hi, silver_alu)


def _build_shelf_props(stage):
    from pxr import UsdGeom

    UsdGeom.Scope.Define(stage, DECOR_PATH)
    scope = f"{DECOR_PATH}/ShelfProps"
    UsdGeom.Scope.Define(stage, scope)
    looks = f"{scope}/Looks"
    UsdGeom.Scope.Define(stage, looks)

    # 1) Task tier (ShelfTop z=0.210): 3M black vinyl tape roll to the left (+Y) of the tray.
    tape_scope = f"{scope}/Tape3M"
    UsdGeom.Scope.Define(stage, tape_scope)
    vinyl = _look(stage, f"{looks}/TapeVinyl", color=(.035, .038, .042), roughness=.26, metallic=0., clearcoat=.35)
    core_mat = _look(stage, f"{looks}/TapeCore", color=(.82, .80, .75), roughness=.78, metallic=0.)
    red_3m = _look(stage, f"{looks}/TapeRed3M", color=(.74, .11, .11), roughness=.60, metallic=0.)
    _world_annulus(stage, f"{tape_scope}/VinylWrap", (.525, .165), .210, .229, .0185, .033, vinyl)
    _world_annulus(stage, f"{tape_scope}/CardboardCore", (.525, .165), .210, .229, .016, .0185, core_mat)
    _world_annulus(stage, f"{tape_scope}/RedAccent", (.525, .165), .215, .224, .0156, .016, red_3m)

    # 2) First lower tier (LowerShelfTier z=-0.085): black-gold beef jerky pillow pouch.
    pouch_mat = _textured_look(stage, f"{looks}/BeefJerkyPouch", BEEF_POUCH_TEXTURE_PATH,
                               roughness=.36, clearcoat=.16, wrap="clamp")
    nx, ny = 12, 8
    lx, ly, thickness = .175, .250, .042
    cx, cy, z0 = .585, -.025, -.085
    yaw = math.radians(-16.)
    cyaw, syaw = math.cos(yaw), math.sin(yaw)

    def _pouch_pt(u, v, top: bool):
        x_loc = (u - .5) * lx
        y_loc = (v - .5) * ly
        if top:
            # Smooth pillow profile: thin crimped ends along v, arched center.
            arch = math.sin(math.pi * u) ** .65 * math.sin(math.pi * v) ** .85
            z_loc = .003 + (thickness - .003) * arch
        else:
            z_loc = 0.
        return (cx + cyaw * x_loc - syaw * y_loc, cy + syaw * x_loc + cyaw * y_loc, z0 + z_loc)

    pts, faces, uvs = [], [], []
    # Top surface (nx+1)x(ny+1)
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            pts.append(_pouch_pt(i / nx, v, True))
    # Bottom surface (nx+1)x(ny+1)
    b_off = len(pts)
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            pts.append(_pouch_pt(i / nx, v, False))
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = j * stride + i, j * stride + i + 1, (j + 1) * stride + i + 1, (j + 1) * stride + i
            faces.append((a, b, c, d))
            uvs.extend(((j / ny, 1. - i / nx), (j / ny, 1. - (i + 1) / nx),
                        ((j + 1) / ny, 1. - (i + 1) / nx), ((j + 1) / ny, 1. - i / nx)))
            ba, bb, bc, bd = b_off + a, b_off + b, b_off + c, b_off + d
            faces.append((ba, bd, bc, bb))
            uvs.extend(((0., 0.), (0., .05), (.05, .05), (.05, 0.)))
    # Perimeter seam strips connecting top & bottom edges
    for i in range(nx):
        faces.append((i, b_off + i, b_off + i + 1, i + 1))
        uvs.extend(((0., 0.), (0., .02), (.02, .02), (.02, 0.)))
        t0 = ny * stride + i
        faces.append((t0 + 1, b_off + t0 + 1, b_off + t0, t0))
        uvs.extend(((0., 0.), (0., .02), (.02, .02), (.02, 0.)))
    for j in range(ny):
        t0, t1 = j * stride, (j + 1) * stride
        faces.append((t1, b_off + t1, b_off + t0, t0))
        uvs.extend(((0., 0.), (0., .02), (.02, .02), (.02, 0.)))
        r0, r1 = t0 + nx, t1 + nx
        faces.append((r0, b_off + r0, b_off + r1, r1))
        uvs.extend(((0., 0.), (0., .02), (.02, .02), (.02, 0.)))
    _world_mesh(stage, f"{scope}/BeefJerkyPouch", pts, faces, pouch_mat, uv=uvs)

    # 3) Second lower tier (LowerShelfTier2 z=-0.340): beige puzzle mat + hollow gray bin + white foam.
    mat_look = _look(stage, f"{looks}/BeigePuzzleMat", color=(.82, .77, .68), roughness=.86, metallic=0.)
    bin_look = _look(stage, f"{looks}/GrayBin", color=(.48, .50, .52), roughness=.46, metallic=0.)
    foam_look = _look(stage, f"{looks}/WhiteFoam", color=(.90, .91, .92), roughness=.88, metallic=0.)
    blue_peek = _look(stage, f"{looks}/BinBottleBlue", color=(.14, .44, .88), roughness=.22, metallic=0., clearcoat=.4)

    mat_scope = f"{scope}/BeigePuzzleMat"
    UsdGeom.Scope.Define(stage, mat_scope)
    _world_box(stage, f"{mat_scope}/Body", (.440, -.010, -.340), (.740, .310, -.328), mat_look)
    # Interlocking square-tooth puzzle tabs along the visible front (-X) and right (-Y) edges.
    for k, ty in enumerate((.015, .075, .135, .195, .255)):
        _world_box(stage, f"{mat_scope}/FrontTab_{k}", (.424, ty, -.340), (.440, ty + .034, -.328), mat_look)
    for k, tx in enumerate((.465, .535, .605, .675)):
        _world_box(stage, f"{mat_scope}/SideTab_{k}", (tx, -.026, -.340), (tx + .034, -.010, -.328), mat_look)

    # Hollow tapered open-top gray polypropylene bin sitting on the puzzle mat.
    bin_scope = f"{scope}/GrayStorageBin"
    UsdGeom.Scope.Define(stage, bin_scope)
    bcx, bcy, bz0, bz1 = .575, .145, -.328, -.156
    bx0, by0 = .110, .098   # bottom half-extents (220×196 mm)
    bx1, by1 = .129, .117   # top half-extents (258×234 mm)
    wall = .007
    # Build outer & inner rings + rim lip as one clean closed manifold mesh.
    outer_b = ((bcx - bx0, bcy - by0, bz0), (bcx + bx0, bcy - by0, bz0),
               (bcx + bx0, bcy + by0, bz0), (bcx - bx0, bcy + by0, bz0))
    outer_t = ((bcx - bx1, bcy - by1, bz1), (bcx + bx1, bcy - by1, bz1),
               (bcx + bx1, bcy + by1, bz1), (bcx - bx1, bcy + by1, bz1))
    inner_t = ((bcx - (bx1 - wall), bcy - (by1 - wall), bz1), (bcx + (bx1 - wall), bcy - (by1 - wall), bz1),
               (bcx + (bx1 - wall), bcy + (by1 - wall), bz1), (bcx - (bx1 - wall), bcy + (by1 - wall), bz1))
    inner_b = ((bcx - (bx0 - wall), bcy - (by0 - wall), bz0 + wall), (bcx + (bx0 - wall), bcy - (by0 - wall), bz0 + wall),
               (bcx + (bx0 - wall), bcy + (by0 - wall), bz0 + wall), (bcx - (bx0 - wall), bcy + (by0 - wall), bz0 + wall))
    bin_pts = (*outer_b, *outer_t, *inner_t, *inner_b)
    bin_faces = [(0, 3, 2, 1), (12, 13, 14, 15)]  # bottom outside, floor inside
    for i in range(4):
        j = (i + 1) % 4
        bin_faces.append((i, j, 4 + j, 4 + i))          # outer wall
        bin_faces.append((4 + i, 4 + j, 8 + j, 8 + i))  # top rim
        bin_faces.append((8 + i, 8 + j, 12 + j, 12 + i))  # inner wall
    _world_mesh(stage, f"{bin_scope}/Tub", bin_pts, bin_faces, bin_look)
    # Rolled rim lip & side carry handles
    _world_box(stage, f"{bin_scope}/RimXM", (bcx - bx1 - .008, bcy - by1 - .008, bz1 - .010),
               (bcx - bx1, bcy + by1 + .008, bz1 + .004), bin_look)
    _world_box(stage, f"{bin_scope}/RimXP", (bcx + bx1, bcy - by1 - .008, bz1 - .010),
               (bcx + bx1 + .008, bcy + by1 + .008, bz1 + .004), bin_look)
    _world_box(stage, f"{bin_scope}/RimYM", (bcx - bx1, bcy - by1 - .012, bz1 - .010),
               (bcx + bx1, bcy - by1, bz1 + .004), bin_look)
    _world_box(stage, f"{bin_scope}/RimYP", (bcx - bx1, bcy + by1, bz1 - .010),
               (bcx + bx1, bcy + by1 + .012, bz1 + .004), bin_look)

    # White EPE foam blocks & blue bottle peek nestled completely inside the bin.
    foam_scope = f"{scope}/WhiteFoamBlocks"
    UsdGeom.Scope.Define(stage, foam_scope)
    for k, (lo, hi) in enumerate((
        ((.480, .062, -.318), (.545, .135, -.190)),
        ((.552, .060, -.318), (.618, .128, -.198)),
        ((.624, .065, -.318), (.672, .148, -.186)),
        ((.484, .142, -.318), (.560, .220, -.206)),
        ((.566, .136, -.318), (.632, .212, -.184)),
        ((.636, .156, -.318), (.675, .225, -.202)),
    )):
        _world_box(stage, f"{foam_scope}/Block_{k}", lo, hi, foam_look)
    # Small tucked blue bottle resting inside the front-left of the bin (matching photos).
    _world_box(stage, f"{foam_scope}/TuckedBlueBottle", (.488, .155, -.206), (.565, .214, -.170), blue_peek)

    # 4) Top tier (UpperShelfTier z=0.740): 12 varied-color drink bottles in two staggered rows.
    drinks_scope = f"{scope}/UpperTierDrinks"
    UsdGeom.Scope.Define(stage, drinks_scope)
    # (name, x, y, height, radius, body_rgb, label_rgb, cap_rgb)
    drink_specs = (
        ("MilkTea",     .490,  .362, .172, .027, (.78, .66, .52), (.86, .80, .70), (.72, .64, .56)),
        ("GreenTeaA",   .492,  .272, .218, .031, (.24, .68, .22), (.16, .52, .18), (.18, .62, .20)),
        ("VitaminC",    .490,  .178, .205, .033, (.92, .78, .16), (.94, .92, .84), (.92, .92, .90)),
        ("IcedTea",     .498,  .084, .212, .030, (.72, .42, .14), (.82, .66, .34), (.86, .42, .10)),
        ("Electrolyte", .490, -.010, .208, .031, (.84, .89, .92), (.16, .46, .82), (.92, .93, .94)),
        ("GreenTeaB",   .496, -.104, .216, .030, (.30, .76, .24), (.20, .62, .20), (.24, .70, .22)),
        ("RedWaterA",   .490, -.198, .228, .030, (.85, .89, .92), (.78, .14, .16), (.80, .12, .14)),
        ("RedWaterB",   .492, -.284, .226, .030, (.84, .89, .92), (.18, .54, .82), (.80, .12, .14)),
        ("Sparkling",   .500, -.362, .214, .030, (.76, .74, .80), (.52, .22, .56), (.12, .12, .14)),
        ("OrangeSoda",  .632,  .305, .230, .031, (.90, .48, .10), (.88, .36, .08), (.92, .42, .08)),
        ("BlueSports",  .632,  .120, .218, .032, (.18, .48, .86), (.14, .38, .76), (.12, .38, .82)),
        ("ClearBlue",   .630, -.145, .224, .030, (.80, .88, .94), (.22, .56, .84), (.16, .42, .82)),
    )
    for name, dx, dy, h, r, body_rgb, label_rgb, cap_rgb in drink_specs:
        b_mat = _look(stage, f"{looks}/DrinkBody_{name}", color=body_rgb, roughness=.16, metallic=0., clearcoat=.55)
        l_mat = _look(stage, f"{looks}/DrinkLabel_{name}", color=label_rgb, roughness=.34, metallic=0., clearcoat=.15)
        c_mat = _look(stage, f"{looks}/DrinkCap_{name}", color=cap_rgb, roughness=.42, metallic=0.)
        body_profile = (
            (r * .88, 0.), (r, .012), (r, h * .28), (r * .93, h * .44),
            (r, h * .60), (r * .98, h * .76), (r * .48, h * .89), (r * .42, h * .91),
        )
        label_profile = ((r * 1.012, h * .26), (r * .945, h * .44), (r * 1.012, h * .64))
        cap_profile = ((r * .48, h * .905), (r * .48, h), (r * .44, h))
        _world_revolved(stage, f"{drinks_scope}/{name}_Body", (dx, dy), .740, body_profile, b_mat)
        _world_revolved(stage, f"{drinks_scope}/{name}_Label", (dx, dy), .740, label_profile, l_mat)
        _world_revolved(stage, f"{drinks_scope}/{name}_Cap", (dx, dy), .740, cap_profile, c_mat)


def _build_lab_furniture(stage):
    from pxr import UsdGeom

    # Deactivate old V2 placeholder blocks so the real lab furniture owns the space cleanly.
    for name in _V2_OBSOLETE_FURNITURE:
        prim = stage.GetPrimAtPath(f"{ROOM_PATH}/{name}")
        if prim:
            prim.SetActive(False)

    scope = f"{DECOR_PATH}/LabFurniture"
    UsdGeom.Scope.Define(stage, scope)
    looks = f"{scope}/Looks"
    UsdGeom.Scope.Define(stage, looks)

    frame_white = _look(stage, f"{looks}/WhiteSteelFrame", color=(.80, .81, .82), roughness=.46, metallic=.05)
    peg_mat = _textured_look(stage, f"{looks}/WhitePegboard", PEGBOARD_TEXTURE_PATH, roughness=.50, wrap="repeat")
    dark_steel = _look(stage, f"{looks}/DarkSteel", color=(.09, .095, .105), roughness=.44, metallic=.35)
    charcoal_chassis = _look(stage, f"{looks}/CharcoalChassis", color=(.16, .17, .19), roughness=.58, metallic=.15)
    grille_dark = _look(stage, f"{looks}/TowerGrille", color=(.045, .048, .052), roughness=.65, metallic=.20)
    led_teal = _look(stage, f"{looks}/TowerAccent", color=(.10, .64, .44), roughness=.30, metallic=0.)
    ctrl_white = _look(stage, f"{looks}/ControlSilverWhite", color=(.76, .78, .79), roughness=.36, metallic=.28)
    hazard_yellow = _look(stage, f"{looks}/HazardYellow", color=(.86, .72, .08), roughness=.45, metallic=0.)
    esd_green = _look(stage, f"{looks}/ESDMatGreen", color=(.05, .56, .44), roughness=.44, metallic=0., clearcoat=.12)
    box_kraft = _look(stage, f"{looks}/StorageBoxKraft", color=(.52, .38, .24), roughness=.85, metallic=0.)

    floor_z = -.605

    # 1) White pegboard side frames flanking the rack (+Y workbench wall + +Y/-Y rear bays).
    peg_scope = f"{scope}/WhitePegboardFrames"
    UsdGeom.Scope.Define(stage, peg_scope)
    # Left (+Y) perpendicular pegboard wall behind the robot's left arm (matches photos).
    _world_box(stage, f"{peg_scope}/LeftWallPostFront", (-.28, 1.07, floor_z), (-.24, 1.12, 1.04), frame_white)
    _world_box(stage, f"{peg_scope}/LeftWallPostRear", (.76, 1.07, floor_z), (.80, 1.12, 1.04), frame_white)
    _world_box(stage, f"{peg_scope}/LeftWallTopRail", (-.28, 1.07, 1.00), (.80, 1.12, 1.04), frame_white)
    _world_box(stage, f"{peg_scope}/LeftWallMidRail", (-.28, 1.07, .06), (.80, 1.12, .10), frame_white)
    _world_box(stage, f"{peg_scope}/LeftWallLowerPanel", (-.24, 1.085, floor_z), (.76, 1.115, .06), frame_white)
    _world_box(stage, f"{peg_scope}/LeftWallPegboard", (-.24, 1.085, .10), (.76, 1.11, .70), peg_mat, tile_m=.32)
    _world_box(stage, f"{peg_scope}/LeftWallUpperSheet", (-.24, 1.082, .70), (.76, 1.115, 1.00), frame_white)
    for k, ox in enumerate((.10, .24, .38)):
        _world_box(stage, f"{peg_scope}/LeftOutlet_{k}", (ox, 1.055, .11), (ox + .085, 1.085, .195), frame_white)

    # Rear flanking pegboard bays coplanar with the rack backboard on both +Y and -Y sides.
    for side, y0, y1 in (("LeftBay", .48, 1.07), ("RightBay", -1.22, -.48)):
        _world_box(stage, f"{peg_scope}/{side}_PostInner", (.80, y0, floor_z), (.85, y0 + .04, 1.04), frame_white)
        _world_box(stage, f"{peg_scope}/{side}_PostOuter", (.80, y1 - .04, floor_z), (.85, y1, 1.04), frame_white)
        _world_box(stage, f"{peg_scope}/{side}_TopRail", (.80, y0, 1.00), (.85, y1, 1.04), frame_white)
        _world_box(stage, f"{peg_scope}/{side}_LowerPanel", (.815, y0 + .04, floor_z), (.845, y1 - .04, .06), frame_white)
        _world_box(stage, f"{peg_scope}/{side}_Pegboard", (.815, y0 + .04, .06), (.84, y1 - .04, 1.00), peg_mat, tile_m=.32)
    # Right bay top bench shelf + dark instrument + two floor cardboard boxes (well clear of rack foot).
    _world_box(stage, f"{peg_scope}/RightBayShelf", (.52, -1.22, .716), (.82, -.48, .740), frame_white)
    _world_box(stage, f"{peg_scope}/RightBayInstrument", (.58, -1.04, .740), (.79, -.66, .895), dark_steel)
    _world_box(stage, f"{peg_scope}/RightFloorBoxLower", (.48, -.94, floor_z), (.76, -.56, -.355), box_kraft)
    _world_box(stage, f"{peg_scope}/RightFloorBoxUpper", (.50, -.92, -.355), (.74, -.58, -.175), box_kraft)

    # 2) White-black control box with WiFi antenna on the robot's left (+Y) floor.
    ctrl_scope = f"{scope}/ControlBoxStack"
    UsdGeom.Scope.Define(stage, ctrl_scope)
    _world_box(stage, f"{ctrl_scope}/BlackLowerUnit", (-.12, .54, floor_z), (.32, .94, -.345), charcoal_chassis)
    _world_box(stage, f"{ctrl_scope}/WhiteUpperBox", (-.10, .56, -.345), (.30, .92, -.075), ctrl_white)
    _world_box(stage, f"{ctrl_scope}/TopHazardStripe", (.04, .66, -.075), (.20, .69, -.073), hazard_yellow)
    _world_box(stage, f"{ctrl_scope}/AntennaBase", (.11, .73, -.075), (.16, .78, -.055), dark_steel)
    _world_box(stage, f"{ctrl_scope}/AntennaPaddle", (.128, .748, -.055), (.142, .762, .065), dark_steel)

    # 3) Black workstation tower behind-right (-X, -Y) of the robot, clear of arms & H-frame.
    tower_scope = f"{scope}/BlackWorkstationTower"
    UsdGeom.Scope.Define(stage, tower_scope)
    _world_box(stage, f"{tower_scope}/Chassis", (-.56, -.56, floor_z), (-.14, -.35, -.175), charcoal_chassis)
    _world_box(stage, f"{tower_scope}/FrontGrille", (-.14, -.54, -.565), (-.134, -.37, -.215), grille_dark)
    _world_box(stage, f"{tower_scope}/StatusAccent", (-.134, -.462, -.420), (-.131, -.448, -.355), led_teal)

    # 4) Green ESD workbench table behind the robot (-X), framed without blocking overview_frame.
    esd_scope = f"{scope}/GreenESDTable"
    UsdGeom.Scope.Define(stage, esd_scope)
    _world_box(stage, f"{esd_scope}/TableCore", (-1.18, -.18, .015), (-.48, .90, .045), frame_white)
    _world_box(stage, f"{esd_scope}/ESDMat", (-1.16, -.16, .045), (-.50, .88, .050), esd_green)
    _world_box(stage, f"{esd_scope}/Apron", (-1.14, -.14, -.025), (-.52, .86, .015), dark_steel)
    for k, (lx0, ly0) in enumerate(((-1.14, -.14), (-.57, -.14), (-1.14, .81), (-.57, .81))):
        _world_box(stage, f"{esd_scope}/Leg_{k}", (lx0, ly0, floor_z), (lx0 + .05, ly0 + .05, -.025), frame_white)
    _world_box(stage, f"{esd_scope}/RearTieBar", (-1.14, -.09, -.46), (-1.09, .81, -.42), frame_white)
    _world_box(stage, f"{esd_scope}/FrontTieBar", (-.57, -.09, -.46), (-.52, .81, -.42), frame_white)


def _set_visuals(stage, *, key_rotate_xyz_deg, key_color, key_intensity, dome_intensity):
    from pxr import Gf, UsdLux

    key = UsdLux.DistantLight.Get(stage, KEY_LIGHT_PATH)
    key.GetRotateXYZOp().Set(Gf.Vec3f(*key_rotate_xyz_deg))
    key.GetColorAttr().Set(Gf.Vec3f(*key_color))
    key.GetIntensityAttr().Set(key_intensity)
    UsdLux.DomeLight.Get(stage, AMBIENT_LIGHT_PATH).GetIntensityAttr().Set(dome_intensity)


def build_stage(
    stage,
    usd_path: Path = USD_PATH,
    bottle_variant: str = DEFAULT_BOTTLE_VARIANT,
    *,
    include_display_bottles: bool = True,
) -> dict[str, str]:
    """Author the MVP into an empty stage using only USD, with no Kit dependency."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    bottles = bottle_placements(bottle_variant, include_display_bottles)
    usd_path = Path(usd_path).resolve(strict=True)
    bracket_path = BRACKET_PATH.resolve(strict=True)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    robot = stage.DefinePrim(ROBOT_PATH)
    # Only compose the robot subtree; the source scene's ground, render product,
    # and physics scene are not part of this simulation.
    robot.GetReferences().AddReference(str(usd_path), ROBOT_PATH)
    if stage.GetCompositionErrors():
        raise RuntimeError(f"OpenNero USD composition failed: {stage.GetCompositionErrors()}")
    roots = [p.GetPath() for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1 or not any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())):
        raise RuntimeError(f"{usd_path} must compose one OpenNero articulation with local meshes; found roots {roots}")

    # Keep the fixed-joint topology and top D435. Disable only superseded
    # wrist geometry; a visual-only hide would leave stale D435 contacts.
    for link in LEGACY_WRIST_LINKS:
        path = f"{ROBOT_PATH}/{link}"
        visuals = UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/visuals"))
        collisions = stage.GetPrimAtPath(f"{path}/collisions")
        if not visuals or not collisions:
            raise RuntimeError(f"USD is missing legacy wrist scopes at {path}")
        visuals.MakeInvisible()
        # The collision subtrees include instance proxies. A local opinion on
        # their containing scope prunes them without touching rigid links.
        collisions.SetActive(False)

    from pxr import Sdf, Vt

    housing = _look(stage, D405_HOUSING_MATERIAL_PATH, color=(.20, .23, .26), roughness=.52, metallic=.38)
    pla = _look(stage, D405_BRACKET_MATERIAL_PATH, color=(.88, .89, .90), roughness=.55, metallic=0.)
    points, faces = _d405_stl()
    for side in SIDES:
        gripper = f"{ROBOT_PATH}/{side}_gripper_base"
        mount = UsdGeom.Xform.Define(stage, f"{gripper}/D405Bracket")
        mount.GetPrim().GetReferences().AddReference(str(bracket_path))
        _author_pose(mount, BRACKET_XYZ_M, BRACKET_QUAT_WXYZ)
        UsdShade.MaterialBindingAPI.Apply(mount.GetPrim()).Bind(
            pla, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        )
        mesh = UsdGeom.Mesh.Define(stage, f"{gripper}/D405Body")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
        _author_pose(mesh, D405_BODY_XYZ_M, D405_BODY_QUAT_WXYZ)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(housing)

    # Preserve the existing AgileX xacro-derived geometry, joints and inertia;
    # tune only the four linear drives and the finger collision material.
    for name in FINGER_NAMES:
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{ROBOT_PATH}/joints/{name}"), "linear")
        if not drive:
            raise RuntimeError(f"USD is missing the linear drive for {name}")
        drive.GetStiffnessAttr().Set(GRIPPER_STIFFNESS)
        drive.GetDampingAttr().Set(GRIPPER_DAMPING)
        drive.GetMaxForceAttr().Set(GRIPPER_MAX_FORCE_N)

    rubber = UsdShade.Material.Define(stage, GRIPPER_MATERIAL_PATH)
    rubber_prim = rubber.GetPrim()
    physics_material = UsdPhysics.MaterialAPI.Apply(rubber_prim)
    physics_material.CreateStaticFrictionAttr(GRIPPER_STATIC_FRICTION)
    physics_material.CreateDynamicFrictionAttr(GRIPPER_DYNAMIC_FRICTION)
    physics_material.CreateRestitutionAttr(GRIPPER_RESTITUTION)
    # Author PhysX API names directly so build_stage works in plain OpenUSD.
    rubber_prim.AddAppliedSchema("PhysxMaterialAPI")
    rubber_prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("average")
    for side in SIDES:
        for finger in (1, 2):
            path = f"{ROBOT_PATH}/{side}_gripper_link{finger}/collisions"
            scope = stage.GetPrimAtPath(path)
            if not scope or not scope.SetInstanceable(False):
                raise RuntimeError(f"Cannot edit official finger collider scope: {path}")
            shapes = [p for p in Usd.PrimRange(scope) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if len(shapes) != 1:
                raise RuntimeError(f"Expected one writable finger collider at {path}; got {shapes}")
            shape = shapes[0]
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(
                rubber, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics",
            )
            shape.AddAppliedSchema("PhysxCollisionAPI")
            shape.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(GRIPPER_CONTACT_OFFSET_M)
            shape.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(GRIPPER_REST_OFFSET_M)

    for path, asset, xyz, quat in (
        (ROOM_PATH, SHELF_ROOM_USD, ROOM_POSITION_M, ROOM_QUAT_WXYZ),
        *((path, BOTTLE_SPECS[variant].usd_path, xyz, (1., 0., 0., 0.))
          for path, (variant, xyz) in bottles.items()),
        (TRAY_PATH, TRAY_USD, TRAY_POSITION_M, (1., 0., 0., 0.)),
    ):
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(str(asset.resolve(strict=True)))
        _author_pose(UsdGeom.Xformable(prim), xyz, quat)
    for name in ("DomeLight", "OverheadKeyLight", "FrontFillLight", "SideRimLight"):
        stage.GetPrimAtPath(f"{ROOM_PATH}/{name}").SetActive(False)
    if stage.GetCompositionErrors():
        raise RuntimeError(f"OpenNero workcell composition failed: {stage.GetCompositionErrors()}")

    _build_five_tier_shelf(stage)
    _override_shelf_finish(stage)
    # Replace V2's crude intersecting wall/floor visual slabs with the Blender-authored
    # architectural laboratory shell while preserving V2's FloorCol & 5 shelf colliders.
    shell = stage.DefinePrim(LAB_SHELL_PATH, "Xform")
    shell.GetReferences().AddReference(str(LAB_SHELL_USD.resolve(strict=True)))
    for name in _V2_REPLACED_SHELL_VISUALS:
        prim = stage.GetPrimAtPath(f"{ROOM_PATH}/{name}")
        if prim:
            prim.SetActive(False)
    if stage.GetCompositionErrors():
        raise RuntimeError(f"LabShell USD composition failed: {stage.GetCompositionErrors()}")

    _build_robot_stand(stage)
    _build_shelf_props(stage)
    _build_lab_furniture(stage)
    UsdLux.DomeLight.Define(stage, AMBIENT_LIGHT_PATH)
    key = UsdLux.DistantLight.Define(stage, KEY_LIGHT_PATH)
    key.CreateAngleAttr(_NOMINAL_KEY_ANGLE_DEG)
    key.AddRotateXYZOp()
    _set_visuals(stage, key_rotate_xyz_deg=_NOMINAL_KEY_ROTATE_XYZ_DEG, key_color=_NOMINAL_KEY_COLOR,
                 key_intensity=_NOMINAL_KEY_INTENSITY, dome_intensity=_NOMINAL_DOME_INTENSITY)

    # Architectural ceiling panel lights: 2×2 recessed 0.58×0.58 m emitters at z=2.56 pointing -Z.
    for path, (cx, cy) in zip(CEILING_LIGHT_PATHS, CEILING_LIGHT_CENTERS_XY, strict=True):
        cl = UsdLux.RectLight.Define(stage, path)
        cl.CreateWidthAttr(.58)
        cl.CreateHeightAttr(.58)
        cl.CreateColorAttr(Gf.Vec3f(.97, .985, 1.))
        cl.CreateIntensityAttr(_NOMINAL_CEILING_LIGHT_INTENSITY)
        cl.CreateNormalizeAttr(False)
        cl.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 2.56))  # local -Z points straight down
        cl.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    # Right-wall daylight portal recessed strictly inside the net window opening (y=-2.06 -> +Y).
    portal = UsdLux.RectLight.Define(stage, WINDOW_PORTAL_LIGHT_PATH)
    portal.CreateWidthAttr(2.35)
    portal.CreateHeightAttr(1.66)
    portal.CreateColorAttr(Gf.Vec3f(.94, .975, 1.))
    portal.CreateIntensityAttr(_NOMINAL_WINDOW_PORTAL_INTENSITY)
    portal.CreateNormalizeAttr(False)
    portal_view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-.225, -2.06, 1.30), Gf.Vec3d(-.225, .50, .65), Gf.Vec3d(0., 0., 1.))
    portal.AddTransformOp().Set(portal_view.GetInverse())  # local -Z emits into room (+Y, slightly down)
    portal.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    # A low-profile emitter below the overhang directs diffuse bounce toward
    # the task plane instead of overlighting the front-facing tray stickers.
    fill = UsdLux.RectLight.Define(stage, FRONT_FILL_LIGHT_PATH)
    fill.CreateWidthAttr(1.2)
    fill.CreateHeightAttr(.30)
    fill.CreateColorAttr(Gf.Vec3f(.97, .985, 1.))
    fill.CreateIntensityAttr(_NOMINAL_FILL_INTENSITY)
    fill.CreateNormalizeAttr(False)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.25, -.12, .59), Gf.Vec3d(.63, 0., .22), Gf.Vec3d(0., 0., 1.))
    fill.AddTransformOp().Set(view.GetInverse())  # USD lights emit along local -Z.
    fill.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    # Downward low-zone bounce light for z<0 floor, stand and parked wrist gripper views;
    # positioned in front of the parked wrist and aimed down-back so the wrist-facing side
    # of the hanging gripper and silver H-frame receive clean fill without lighting z=.21.
    floor_fill = UsdLux.RectLight.Define(stage, FLOOR_FILL_LIGHT_PATH)
    floor_fill.CreateWidthAttr(1.0)
    floor_fill.CreateHeightAttr(.75)
    floor_fill.CreateColorAttr(Gf.Vec3f(.98, .99, 1.))
    floor_fill.CreateIntensityAttr(_NOMINAL_FLOOR_FILL_INTENSITY)
    floor_fill.CreateNormalizeAttr(False)
    floor_view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.26, .12, .02), Gf.Vec3d(-.04, .12, -.60), Gf.Vec3d(0., 0., 1.))
    floor_fill.AddTransformOp().Set(floor_view.GetInverse())  # USD lights emit along local -Z.
    floor_fill.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)

    camera_paths = {}
    for name, spec in CAMERAS.items():
        parent = f"{ROBOT_PATH}/{spec.parent_link}"
        if not stage.GetPrimAtPath(parent).HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"USD is missing the rigid RGB camera parent: {parent}")
        camera_path = f"{parent}/rgb_{name}"
        camera = UsdGeom.Camera.Define(stage, camera_path)
        _author_pose(camera, spec.xyz_m, spec.quat_wxyz)
        width, height = spec.resolution
        # Focal length and aperture use the same USD units, so their ratios
        # reproduce the measured RGB pinhole intrinsics, including lens shift.
        # The wrist's inverse Brown-Conrady distortion is not rendered.
        focal = 24.0
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(focal * width / spec.fx)
        camera.CreateVerticalApertureAttr(focal * height / spec.fy)
        camera.CreateHorizontalApertureOffsetAttr(focal * (width / 2 - spec.cx) / spec.fx)
        camera.CreateVerticalApertureOffsetAttr(focal * (spec.cy - height / 2) / spec.fy)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 8.0))
        camera_paths[name] = camera_path
    return camera_paths


class OpenNeroSimEnv:
    """Fixed-step CPU PhysX articulation and on-demand synced RTX RGB frames."""

    def __init__(
        self,
        *,
        headless: bool = True,
        active_gpu: int = 1,
        physics_hz: int = 120,
        control_hz: int = 30,
        bottle_variant: str = DEFAULT_BOTTLE_VARIANT,
        include_display_bottles: bool = True,
    ) -> None:
        if not isinstance(physics_hz, int) or not isinstance(control_hz, int):
            raise ValueError("physics_hz and control_hz must be integers")
        if control_hz <= 0 or physics_hz <= 0 or physics_hz % control_hz:
            raise ValueError("physics_hz must be a positive integer multiple of control_hz")
        if not isinstance(active_gpu, int) or active_gpu < 0:
            raise ValueError("active_gpu must be a non-negative Kit/Vulkan index")
        self._bottle_placements = bottle_placements(bottle_variant, include_display_bottles)
        self._bottle_variant = bottle_variant
        self._include_display_bottles = include_display_bottles
        self._prop_positions = {path: xyz for path, (_, xyz) in self._bottle_placements.items()}
        self._prop_positions[TRAY_PATH] = TRAY_POSITION_M
        self.physics_hz, self.control_hz = physics_hz, control_hz
        self._headless = bool(headless)
        self._substeps = physics_hz // control_hz
        self._cleanup = ExitStack()
        self._app = None
        self._closed = False
        self._frames: dict[str, np.ndarray] | None = None
        self._poses_dirty = False

        try:
            self._launch(headless=headless, active_gpu=active_gpu)
            self.reset(READY_Q16)
        except BaseException as exc:
            if self._app is not None:
                traceback.print_exc()
                self.close(exit_code=self._exit_status(exc))
            raise

    def _launch(self, *, headless: bool, active_gpu: int) -> None:
        # NVIDIA's normal SimulationApp path controls license acceptance. No
        # license state or flags are set by this library.
        from isaacsim import SimulationApp

        self._app = SimulationApp({
            "headless": headless,
            "active_gpu": active_gpu,
            "multi_gpu": False,
            "physics_gpu": 0,
            "width": 848,
            "height": 480,
            "disable_viewport_updates": headless,
            "renderer": "RealTimePathTracing",
            "denoiser": True,
            "anti_aliasing": 0,
            "samples_per_pixel_per_frame": 1,
            "max_bounces": 2,
            # Full extension unload in Kit 6.0.0.1 crashes after RTX capture.
            # Close all scene-owned resources, then use Kit's default fast exit.
            "fast_shutdown": True,
        })

        # Match the source V2 scene's RTX settings for the OmniGlass PET bottle.
        import carb.settings

        settings = carb.settings.get_settings()
        settings.set("/rtx/translucency/enabled", True)
        settings.set("/rtx/translucency/fractionalCutoutOpacity", True)
        settings.set("/rtx/translucency/reflectionCutoff", 0.05)
        settings.set("/rtx/reflections/enabled", True)
        settings.set("/rtx/indirectDiffuse/enabled", True)

        import omni.physx
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self._annotators = {}
        self._sim = SimulationManager
        self._physx = omni.physx.get_physx_interface()
        self._physx_simulation = omni.physx.get_physx_simulation_interface()
        self._timeline = omni.timeline.get_timeline_interface()
        self._stage = omni.usd.get_context().get_stage()
        self._orchestrator = rep.orchestrator
        self._orchestrator.set_capture_on_play(False)
        self._rep = rep
        self.camera_paths = build_stage(self._stage, bottle_variant=self._bottle_variant,
                                        include_display_bottles=self._include_display_bottles)
        self._sim.setup_simulation(dt=1.0 / self.physics_hz, device="cpu")
        self._articulation = Articulation(ROBOT_PATH)
        self._rigid_props = {path: RigidPrim(path) for path in self._prop_positions}
        self._cleanup.callback(self._release_views)
        self._timeline.set_auto_update(False)
        self._cleanup.callback(self._stop_timeline)
        self._timeline.play()
        self._timeline.commit()
        self._sim.initialize_physics()
        if not self._articulation.is_physics_tensor_entity_valid():
            raise RuntimeError(f"Isaac PhysX did not initialize the OpenNero articulation at {ROBOT_PATH}")
        self._map = DofMap(self._articulation.dof_names)
        for name, path in self.camera_paths.items():
            product = rep.create.render_product(path, CAMERAS[name].resolution, name=f"OpenNero_{name}")
            self._cleanup.callback(product.destroy)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu", do_array_copy=False)
            annotator.attach([product.path])
            self._cleanup.callback(annotator.detach, [product.path])
            self._annotators[name] = annotator
        self._cleanup.callback(self._orchestrator.stop)

    def _stop_timeline(self) -> None:
        self._timeline.stop()
        self._timeline.commit()

    def _release_views(self) -> None:
        # Release Python-owned physics subscriptions and the live stage before
        # Kit unloads their native plugins.
        self._annotators.clear()
        self._rigid_props.clear()
        self._articulation = self._stage = self._physx = self._physx_simulation = self._timeline = None
        self._app.update()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("OpenNeroSimEnv is closed")

    @property
    def stage(self):
        self._require_open()
        return self._stage

    @property
    def dof_names(self) -> tuple[str, ...]:
        return self._map.names

    def get_dof_positions(self) -> np.ndarray:
        """Measured articulation positions in native PhysX order, rad/meters."""
        self._require_open()
        return self._articulation.get_dof_positions().numpy()[0].astype(np.float64)

    def get_dof_limits(self) -> np.ndarray:
        """Live PhysX limits in native order, not the Python mapping constants."""
        self._require_open()
        lower, upper = self._articulation.get_dof_limits()
        return np.stack((lower.numpy()[0], upper.numpy()[0]), axis=-1)

    def get_state_16d(self) -> np.ndarray:
        return self._map.from_dofs(self.get_dof_positions())

    def _sync_poses(self) -> None:
        if self._poses_dirty:
            self._sim.get_physics_simulation_view().update_articulations_kinematic()
            self._physx.update_transformations(False, True)
            self._poses_dirty = False

    def reset(self, q16: Sequence[float]) -> np.ndarray:
        """Teleport to legal q16, restore all prop poses and zero velocities."""
        from pxr import Gf, UsdGeom

        self._require_open()
        dofs = self._map.to_dofs(q16).astype(np.float32)
        self._articulation.set_dof_positions(dofs)
        self._articulation.set_dof_position_targets(dofs)
        self._articulation.set_dof_velocities(np.zeros_like(dofs))
        for path, position in self._prop_positions.items():
            body = self._rigid_props[path]
            body.set_world_poses(positions=[position], orientations=[[1.0, 0.0, 0.0, 0.0]])
            body.set_velocities(linear_velocities=[[0.0] * 3], angular_velocities=[[0.0] * 3])
        self._poses_dirty = True
        self._sync_poses()
        # PhysX writes the latest articulated poses here, but standalone rigid
        # props can retain the preceding simulation tick's USD transforms. Publish
        # the same teleports to the renderer now, without advancing physics.
        for path, position in self._prop_positions.items():
            xform = UsdGeom.Xformable(self._stage.GetPrimAtPath(path))
            xform.GetTranslateOp().Set(Gf.Vec3d(*position))
            xform.GetOrientOp().Set(Gf.Quatd(1., Gf.Vec3d(0.)))
        # Consume the resulting USD edits so they cannot overwrite a subsequent
        # tensor update when the next simulation tick finally processes changes.
        self._physx_simulation.flush_changes()
        self._frames = None
        return self.get_state_16d()

    def randomize_bottle_physics(self, rng: np.random.Generator | None = None) -> dict:
        """Randomize the active bottle only; call at an episode reset boundary."""
        from pxr import Gf, UsdPhysics

        self._require_open()
        mass, com = sample_bottle_mass_and_com(self._bottle_variant, rng if rng is not None else np.random.default_rng())
        props = UsdPhysics.MassAPI(self._stage.GetPrimAtPath(BOTTLE_PATH))
        props.GetMassAttr().Set(mass)
        props.GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
        bottle = self._rigid_props[BOTTLE_PATH]
        if bottle.is_physics_tensor_entity_valid():
            bottle.set_masses([mass])
            bottle.set_coms(positions=[com])
        return {"variant": self._bottle_variant, "mass_kg": mass, "center_of_mass_m": com}

    def randomize_visuals(self, rng: np.random.Generator) -> dict:
        """Opt in to repeatable lab-light variation with the supplied generator."""
        self._require_open()
        pitch, side, roll = _NOMINAL_KEY_ROTATE_XYZ_DEG
        warm_to_cool = float(rng.uniform(0., 1.))
        sampled = {
            "key_rotate_xyz_deg": (pitch + float(rng.uniform(-10., 10.)),
                                   side + float(rng.uniform(-12., 12.)), roll),
            "key_color": (.90 + .10 * warm_to_cool, float(rng.uniform(.94, 1.)), 1. - .12 * warm_to_cool),
            "key_intensity": _NOMINAL_KEY_INTENSITY * float(rng.uniform(.75, 1.25)),
            "dome_intensity": _NOMINAL_DOME_INTENSITY * float(rng.uniform(.75, 1.25)),
        }
        _set_visuals(self._stage, **sampled)
        self._frames = None
        return sampled

    def step(self, target_q16: Sequence[float]) -> np.ndarray:
        """Apply a clipped absolute position target and step one control period."""
        self._require_open()
        self._articulation.set_dof_position_targets(self._map.to_dofs(target_q16).astype(np.float32))
        self._sim.step(steps=self._substeps)
        self._poses_dirty = True
        self._frames = None
        if not self._headless:
            self._sync_poses()
            self.update_ui()
        return self.get_state_16d()

    def is_running(self) -> bool:
        """Whether the Isaac Sim application is still open."""
        return not self._closed and bool(self._app and self._app.is_running())

    def update_ui(self) -> None:
        """Pump the Isaac Sim viewport and input without stepping the physics loop."""
        self._require_open()
        self._app.update()

    def get_camera_rgb(self) -> dict[str, np.ndarray]:
        """Return independent contiguous RGB uint8 H×W×3 arrays for this state."""
        self._require_open()
        if self._frames is None:
            self._sync_poses()
            self._orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)
            frames = {}
            for name, annotator in self._annotators.items():
                data = np.asarray(annotator.get_data())
                w, h = CAMERAS[name].resolution
                if data.dtype != np.uint8 or data.ndim != 3 or data.shape[:2] != (h, w) or data.shape[2] not in (3, 4):
                    raise RuntimeError(f"{name}: expected RGB(A) uint8 {(h, w)} frame, got {data.shape} {data.dtype}")
                frames[name] = data[:, :, :3].copy(order="C")
            self._frames = frames
        return {name: image.copy() for name, image in self._frames.items()}

    def render_inspection_rgb(self, views, resolution: tuple[int, int]) -> dict[str, np.ndarray]:
        """Capture temporary USD cameras, leaving the three policy streams unchanged."""
        self._require_open()
        from pxr import Gf, UsdGeom

        captures = {}
        with ExitStack() as cleanup:
            for name, (eye, target, up, focal_mm) in views.items():
                path = f"/World/Inspection_{name}"
                if self._stage.GetPrimAtPath(path):
                    raise ValueError(f"Inspection camera already exists: {path}")
                camera = UsdGeom.Camera.Define(self._stage, path)
                cleanup.callback(self._stage.RemovePrim, path)
                view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
                camera.AddTransformOp().Set(view.GetInverse())
                camera.CreateFocalLengthAttr(focal_mm)
                camera.CreateHorizontalApertureAttr(36.0)
                camera.CreateVerticalApertureAttr(36.0 * resolution[1] / resolution[0])
                camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 12.0))
                product = self._rep.create.render_product(path, resolution, name=f"Inspection_{name}")
                cleanup.callback(product.destroy)
                annotator = self._rep.AnnotatorRegistry.get_annotator("rgb", device="cpu", do_array_copy=False)
                annotator.attach([product.path])
                cleanup.callback(annotator.detach, [product.path])
                captures[name] = annotator
            self._sync_poses()
            self._orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0, wait_for_render=True)
            return {name: np.asarray(a.get_data())[:, :, :3].copy(order="C") for name, a in captures.items()}

    @staticmethod
    def _exit_status(exc: BaseException) -> int:
        if isinstance(exc, KeyboardInterrupt):
            return 130
        if isinstance(exc, SystemExit):
            if isinstance(exc.code, int):
                return exc.code
            return 0 if exc.code is None else 1
        return 1

    def close(self, *, exit_code: int = 0) -> None:
        """Detach owned render/physics resources and close the standalone process."""
        if self._closed:
            return
        self._closed = True
        self._frames = None
        try:
            self._cleanup.close()
        except BaseException:
            traceback.print_exc()
            if self._app is not None:
                self._app.close(wait_for_replicator=False, exit_code=exit_code or 1)
            raise
        if self._app is not None:
            self._app.close(wait_for_replicator=False, exit_code=exit_code)

    def __enter__(self) -> OpenNeroSimEnv:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            traceback.print_exception(exc_type, exc, tb)
        self.close(exit_code=0 if exc is None else self._exit_status(exc))
