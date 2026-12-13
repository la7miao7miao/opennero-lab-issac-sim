"""Generate three meter-scale PET bottle USDs using the bundled textures.

Run with an OpenUSD Python: python -m opennero_sim.build_bottles. Silhouette and artwork
are approximate fits to reference phone orbits, not CAD or caliper measurements.
caliper measurements. Ganten art is rectified from frame 5 (0.155 s); Nongfu
front/rear from frames 78 and 410 (2.628/13.853 s), with estimated side stock.
Mizone uses the original pi05 V2 textures.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from opennero_sim.asset_spec import ROOT

ASSET_DIR = ROOT / "assets/scene/bottles"
PRIM = "/BlueBottle"
# Ganten die cut from the rectified phone frame: (u, PNG v_top, PNG v_bottom).
GANTEN_DIE_CUT = (
    (0., .044, .952), (.054, .009, .994), (.104, .002, .998), (.154, .003, .998),
    (.203, .005, .994), (.253, .008, .991), (.302, .015, .988), (.352, .020, .977),
    (.401, .027, .967), (.451, .036, .956), (.5, .044, .941), (.549, .053, .927),
    (.599, .065, .910), (.649, .075, .889), (.698, .090, .869), (.748, .105, .845),
    (.797, .122, .821), (.847, .141, .792), (.896, .163, .760), (.946, .192, .722),
    (1., .238, .646),
)


@dataclass(frozen=True)
class BottleDesign:
    filename: str
    profile: tuple[tuple[float, float], ...]  # (z, radius), bottom to neck
    cap: tuple[float, float, float]  # (bottom z, top z, radius)
    tint: tuple[float, float, float]
    cap_color: tuple[float, float, float]
    label: tuple[str, float, float, float]  # filename, low z, high z, arc in radians
    sections: tuple[tuple[float, float, float], ...]  # (top z, lower radius, upper radius)
    mass: float
    com_z: float
    friction: tuple[float, float]
    water_z: float
    heel: tuple[float, int]  # underside push-up height, number of shallow reinforcing lobes
    grip_flute: bool = False


DESIGNS = (
    BottleDesign(
        "mizone_600ml.usd",
        ((0., .0297), (.00645, .03165), (.014, .0323), (.0301, .0320), (.0516, .0315),
         (.07525, .03105), (.0989, .0311), (.11395, .03215), (.129, .0328), (.14405, .0324),
         (.16125, .03075), (.172, .02845), (.18275, .0229), (.1892, .0174), (.1935, .01675)),
        (.1882, .215, .0204), (.54, .75, .98), (.03, .28, .70),
        ("mizone_label_360.png", .049, .128, math.tau),
        ((.014, .02925, .0318), (.116, .03055, .03055), (.144, .03185, .0318),
         (.172, .0320, .0278), (.1882, .0277, .0169), (.215, .01925, .01925)),
        .320, .068, (.52, .45), .105, (.007, 5),
    ),
    BottleDesign(
        "nongfu_550ml.usd",
        ((0., .02625), (.0069, .0287), (.0138, .0302), (.0207, .03005), (.0271, .0296),
         (.0292, .02898), (.0966, .02916), (.1058, .02898), (.1127, .02928),
         (.1265, .0305), (.1449, .0305), (.161, .0290), (.1725, .0261), (.184, .0216),
         (.1955, .01585), (.2001, .01418), (.2108, .0140)),
        (.2093, .230, .0164), (.97, .99, 1.), (.66, .033, .052),
        ("nongfu_label.png", .0276, .10235, math.tau),
        ((.014, .0257, .0295), (.107, .02855, .02855), (.146, .0287, .0301),
         (.173, .0301, .02515), (.202, .0252, .0122), (.230, .0134, .0150)),
        .300, .072, (.50, .44), .107, (.008, 5),
    ),
    BottleDesign(
        "ganten_570ml.usd",
        # Projected Wcap/Wbody is .507–.545 throughout the phone orbit.
        ((0., .0269), (.0015, .02755), (.0035, .0287), (.007, .02935), (.0093, .02985),
         (.015, .0299), (.0557, .0299), (.0789, .02975), (.1044, .0296),
         (.123, .02975), (.181, .0299), (.1942, .0299), (.1984, .02945), (.2009, .0284),
         (.2044, .0212), (.2069, .01495), (.2079, .01440), (.2086, .01465),
         (.2094, .01465), (.2101, .0140), (.2130, .0140)),
        (.2105, .232, .01565), (.97, .99, 1.), (.96, .96, .955),
        ("ganten_label.png", .11252, .188384, 1.01),
        ((.010, .0265, .02940), (.0812, .0293, .0293), (.1276, .0284, .0284),
         (.1942, .0293, .02945), (.2105, .0285, .01065), (.232, .0137, .01415)),
        .220, .058, (.42, .36), .068, (.006, 4), grip_flute=True,
    ),
)


def _lerp(x0, x1, t):
    return x0 + (x1 - x0) * t


def _ganten_die_cut(u):
    for (u0, top0, bottom0), (u1, top1, bottom1) in zip(GANTEN_DIE_CUT, GANTEN_DIE_CUT[1:]):
        if u <= u1:
            f = (u - u0) / (u1 - u0)
            return _lerp(top0, top1, f), _lerp(bottom0, bottom1, f)
    return GANTEN_DIE_CUT[-1][1:]


def _preview_material(stage, name, color, roughness, texture=None, opacity=1.0, *, wrap_s="repeat"):
    material = UsdShade.Material.Define(stage, f"{PRIM}/Looks/{name}")
    surface = UsdShade.Shader.Define(stage, f"{material.GetPath()}/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    diffuse = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(Gf.Vec3f(*color))
    if texture is not None:
        uv = UsdShade.Shader.Define(stage, f"{material.GetPath()}/ST")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        uv_output = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, f"{material.GetPath()}/DiffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./textures/{texture}"))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap_s)
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_output)
        diffuse.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    output = surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(output)
    return material


def _glass_material(stage, name, tint, *, ior, roughness, opacity):
    material = _preview_material(stage, name, tint, roughness, opacity=opacity)
    preview = UsdShade.Shader.Get(stage, f"{material.GetPath()}/PreviewSurface")
    preview.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)
    mdl = UsdShade.Shader.Define(stage, f"{material.GetPath()}/OmniGlassShader")
    mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    mdl.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    mdl.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    mdl.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    mdl.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
    mdl.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    mdl.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mdl.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(.001)
    # OmniGlass uses glass_color for thin-wall transmission tint;
    # depth is its volume parameter, not a literal shell thickness.
    material.CreateSurfaceOutput("mdl").ConnectToSource(mdl.CreateOutput("out", Sdf.ValueTypeNames.Token))
    return material


def _profile_at(profile, z):
    for (lo, rlo), (hi, rhi) in zip(profile, profile[1:]):
        if z <= hi:
            return rlo + (rhi - rlo) * (z - lo) / (hi - lo)
    return profile[-1][1]


def _smoothstep(lo, hi, z):
    t = min(1., max(0., (z - lo) / (hi - lo)))
    return t * t * (3. - 2. * t)


def _ganten_factor(z, theta):
    # Upper body is nearly round; the mildly flattened heel fades before the shoulder.
    neck = _smoothstep(.1942, .2069, z)
    heel = 1. - _smoothstep(.0, .014, z)
    power = 2. + (1. - neck) * (.16 + .12 * heel)
    return (abs(math.cos(theta)) ** power + abs(math.sin(theta)) ** power) ** (-1. / power)


def _radius(design, z, theta):
    radius = _profile_at(design.profile, z)
    if not design.grip_flute:
        return radius
    radius *= _ganten_factor(z, theta)
    # Short curved lens marks centered near the projected width dip in g179.
    # Local depth and two opposed flutes are modeling priors, not video measures.
    axis = (z - .1044) / .0232
    twist = .40 * axis + .17 * axis * axis
    angle = (theta - twist) % math.pi - math.pi / 2.
    z_weight = max(0., 1. - axis * axis) ** 2 * (1. + .24 * axis)
    theta_weight = max(0., 1. - (angle / .77) ** 2) ** 2
    return radius - .0020 * z_weight * theta_weight


def _lathe(stage, name, profile, material, *, arc=math.tau, shape=None, segments=96, cap_ends=False):
    """Sweep a meridian in outward winding; each zero-radius ring is one pole."""
    mesh = UsdGeom.Mesh.Define(stage, f"{PRIM}/Visuals/{name}")
    closed_loop = arc == math.tau
    stride = segments if closed_loop else segments + 1
    # u=.5 lies on -X, with u increasing screen-right from the -X camera.
    angles = [math.pi - arc / 2 + arc * j / segments for j in range(stride)]
    points, rows = [], []
    for i, (z, radius) in enumerate(profile):
        row = []
        for angle in angles if radius else angles[:1]:
            pz, pr = (z, radius) if shape is None else shape(i, z, radius, angle)
            row.append(len(points))
            points.append(Gf.Vec3f(pr * math.cos(angle), pr * math.sin(angle), pz))
        rows.append(row)

    def index(i, j):
        row = rows[i]
        return row[j % len(row)]

    normals = []
    for i, row in enumerate(rows):
        if len(row) == 1:
            normals.append(Gf.Vec3f(0., 0., 1. if i else -1.))
            continue
        for j in range(stride):
            left = j - 1 if closed_loop else max(0, j - 1)
            right = j + 1 if closed_loop else min(stride - 1, j + 1)
            azimuth = points[index(i, right)] - points[index(i, left)]
            p = points[index(i, j)]
            # Average unit tangents so a short bevel is not swamped by its long neighbour.
            prev = points[index(max(0, i - 1), j)]
            after = points[index(min(len(rows) - 1, i + 1), j)]
            meridian = (p - prev).GetNormalized() + (after - p).GetNormalized()
            normals.append(Gf.Cross(azimuth.GetNormalized(), meridian).GetNormalized())

    faces, counts, uv = [], [], []
    zs = [z for z, _ in profile]
    z_min, z_max = min(zs), max(zs)
    texture_v = [min(1., max(0., (p[2] - z_min) / (z_max - z_min))) for p in points]
    for i in range(len(rows) - 1):
        for j in range(segments):
            k = (j + 1) % stride
            u0, u1 = j / segments, (j + 1) / segments
            lower = ((index(i, j), u0), (index(i, k), u1)) if len(rows[i]) > 1 else ((rows[i][0], (u0 + u1) / 2),)
            upper = ((index(i + 1, k), u1), (index(i + 1, j), u0)) if len(rows[i + 1]) > 1 else ((rows[i + 1][0], (u0 + u1) / 2),)
            counts.append(len(lower) + len(upper))
            for corners in (lower, upper):
                for vertex, u in corners:
                    faces.append(vertex)
                    uv.append(Gf.Vec2f(u, texture_v[vertex]))
    if cap_ends:
        # Preserve the cap's original planar UV stamp and its crisp end faces.
        normals = [normals[index] for index in faces]
        for ring, reverse, normal_z in ((0, True, -1.), (-1, False, 1.)):
            js = range(stride - 1, -1, -1) if reverse else range(stride)
            faces.extend(rows[ring][j] for j in js)
            counts.append(stride)
            normals.extend([Gf.Vec3f(0., 0., normal_z)] * stride)
            uv.extend(Gf.Vec2f(.5 + .5 * math.cos(angles[j]),
                               .5 + .5 * math.sin(angles[j])) for j in js)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying if cap_ends else UsdGeom.Tokens.vertex)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(uv)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _pet_body(stage, design, material):
    r0 = design.profile[0][1]
    push_up, lobes = design.heel
    # Concave underside terminating at a contact annulus exactly at z=0.
    heel = [(push_up * h, r0 * r) for r, h in
            ((0., 1.), (.18, 1.), (.39, .90), (.60, .59), (.76, .23), (.85, .04), (.92, 0.))]
    top = design.profile[-1][0]
    rings = math.ceil(top / .002)  # resolve the short grip and heel transitions
    profile_z = sorted({z for z, _ in design.profile} | {i * top / rings for i in range(1, rings)})
    profile = heel + [(z, _profile_at(design.profile, z)) for z in profile_z] + [(top, 0.)]

    def shape(i, z, r, angle):
        if i < len(heel):
            # Reinforcing lobes stay recessed from the contact annulus.
            rib = math.sin(math.pi * r / (.92 * r0)) ** 2 * math.sin(lobes * angle / 2) ** 2
            return z + .16 * push_up * rib, r * _ganten_factor(0., angle) if design.grip_flute else r
        return z, _radius(design, z, angle) if r else 0.

    return _lathe(stage, "BodyPET", profile, material, shape=shape)


def _water_meniscus(stage, design, material):
    # One air/water interface, raised at the wall and nearly flat in the center.
    # The outer inset avoids coincident PET hits; no duplicate underside disk.
    profile = [(design.water_z + dz, r) for r, dz in
               ((1., 0.), (.992, -.00048), (.978, -.00085), (.952, -.00113),
                (.905, -.00130), (.82, -.00136), (.58, -.00139), (.30, -.00140), (0., -.00140))]

    def shape(_i, z, fraction, angle):
        return z, fraction * (_radius(design, z, angle) - .00055)

    return _lathe(stage, "WaterMeniscus", profile, material, shape=shape)


def _label_mesh(stage, design, material):
    _, lo, hi, arc = design.label
    profile = [(lo + (hi - lo) * i / 48, 1.) for i in range(49)]

    def shape(_i, z, _r, angle):
        if design.grip_flute:
            # Trim opaque stock in geometry, then project V in absolute height
            # so the red sideways wordmark and navy art do not stretch at the cut.
            u = (angle - (math.pi - arc / 2.)) / arc
            top, bottom = _ganten_die_cut(u)
            z = _lerp(lo, hi, 1. - _lerp(bottom, top, (z - lo) / (hi - lo)))
        return z, _radius(design, z, angle) + .00035

    return _lathe(stage, "LabelSleeve", profile, material, arc=arc, shape=shape,
                  segments=64 if design.grip_flute else 96)


def _cap_profile(design):
    lo, hi, r = design.cap
    if design.filename.startswith("mizone"):
        return ((lo, r - .0008), (lo + .0015, r), (hi - .0015, r), (hi, r - .0008)), ()
    # A light-catching retaining band below a narrow break and knurled crown.
    return ((lo, r - .0013), (lo + .00065, r - .00025), (lo + .00255, r - .00025),
            (lo + .0031, r - .00125), (lo + .0038, r - .00125), (lo + .0044, r - .00025),
            (lo + .0051, r), (hi - .0017, r), (hi - .00075, r - .00024), (hi, r - .001)), (6, 7)


def _cap_mesh(stage, design, material):
    profile, ribbed_rows = _cap_profile(design)
    if not ribbed_rows:
        # Preserve the original Mizone texture and its planar top stamp.
        return _lathe(stage, "Cap", profile, material, cap_ends=True)

    def shape(i, z, radius, angle):
        groove = .00060 * (.5 + .5 * math.cos(48 * angle))
        return z, radius - (groove if i in ribbed_rows else 0.)

    return _lathe(stage, "Cap", profile, material, shape=shape, segments=192, cap_ends=True)


def _collider_section(stage, design, path, section, lo, hi, bottom, top):
    # Two 32-point rings per convex hull. The grip slice's conservative y=±26.2 mm
    # planes prevent a convex hull from spanning the visible diagonal flutes.
    clip_y = .0262 if design.grip_flute and section == 2 else math.inf
    points = []
    n = 32
    for z, scale in ((lo, bottom), (hi, top)):
        for i in range(n):
            theta = math.tau * i / n
            x, y = math.cos(theta), math.sin(theta)
            r = scale * _ganten_factor(z, theta) if design.grip_flute else scale
            if abs(y) > 1e-9:
                r = min(r, clip_y / abs(y))
            points.append(Gf.Vec3f(r * x, r * y, z))
    rings = [i for j in range(n) for i in (j, (j + 1) % n, n + (j + 1) % n, n + j)]
    faces = rings + list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * n + [n, n])
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return mesh


def _build(design: BottleDesign, path: Path) -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, PRIM).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(design.mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., design.com_z))
    for scope in ("Looks", "Visuals", "Colliders"):
        UsdGeom.Scope.Define(stage, f"{PRIM}/{scope}")

    pet = _glass_material(stage, "BluePET_OmniGlass", design.tint, ior=1.57, roughness=.015, opacity=.14)
    water = _glass_material(stage, "WaterMeniscus", (.985, .995, 1.), ior=1.333, roughness=.010, opacity=.10)
    cap_texture = "bottle_cap_knurl.png" if design.filename.startswith("mizone") else None
    cap = _preview_material(stage, "Cap", design.cap_color, .38, cap_texture)
    label_texture, _, _, label_arc = design.label
    label = _preview_material(stage, "Label", (.78, .78, .78), .27 if design.grip_flute else .32,
                              label_texture, wrap_s="repeat" if label_arc == math.tau else "clamp")
    _pet_body(stage, design, pet)
    _label_mesh(stage, design, label)
    _cap_mesh(stage, design, cap)
    _water_meniscus(stage, design, water)

    material = UsdShade.Material.Define(stage, f"{PRIM}/Looks/BottlePhysicsMat")
    pmat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    pmat.CreateStaticFrictionAttr(design.friction[0])
    pmat.CreateDynamicFrictionAttr(design.friction[1])
    pmat.CreateRestitutionAttr(.02)
    material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("average")

    z0 = 0.
    for i, (z1, r_bottom, r_top) in enumerate(design.sections):
        collider_path = f"{PRIM}/Colliders/Col_{i}"
        collider = _collider_section(stage, design, collider_path, i, z0, z1, r_bottom, r_top)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.002)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        z0 = z1

    if not stage.GetRootLayer().Export(str(path)):
        raise RuntimeError(f"Cannot export {path}")


def main() -> None:
    for texture in ("bottle_cap_knurl.png", *(design.label[0] for design in DESIGNS)):
        path = ASSET_DIR / "textures" / texture
        if not path.is_file():
            raise FileNotFoundError(path)
    for design in DESIGNS:
        path = ASSET_DIR / design.filename
        _build(design, path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
