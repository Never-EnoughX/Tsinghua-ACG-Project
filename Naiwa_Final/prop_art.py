"""Sculpted driftwood and rubber shaders for the dock prop in the film."""

from math import pi

import bpy
import numpy as np
from ribbon import BAND_CENTER, BAND_NORMAL, BAND_WIDTH


def _rgb(hex_color):
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(
        v / 12.92 if v < 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels
    ) + (1,)


def _ramp(nodes, colors):
    node = nodes.new("ShaderNodeValToRGB")
    ramp = node.color_ramp
    ramp.interpolation = "EASE"
    for i, (position, color) in enumerate(colors):
        stop = ramp.elements[i] if i < 2 else ramp.elements.new(position)
        stop.position = position
        stop.color = _rgb(color)
    return node


def _noise(nodes, links, coords, scale, detail, warp=0.0):
    node = nodes.new("ShaderNodeTexNoise")
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Distortion"].default_value = warp
    links.new(coords, node.inputs["Vector"])
    return node.outputs["Fac"]


def _scaled(nodes, links, coords, vector):
    node = nodes.new("ShaderNodeVectorMath")
    node.operation = "MULTIPLY"
    node.inputs[1].default_value = vector
    links.new(coords, node.inputs[0])
    return node.outputs["Vector"]


def _mix(nodes, links, a, b, factor):
    node = nodes.new("ShaderNodeMixRGB")
    node.inputs[0].default_value = factor
    links.new(a, node.inputs[1])
    links.new(b, node.inputs[2])
    return node.outputs[0]


def _surface(name, base, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.diffuse_color = _rgb(base)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = _rgb(base)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
    return material, bsdf, material.node_tree.nodes, material.node_tree.links


def _wood():
    material, shader, nodes, links = _surface(
        "Weathered river willow • longitudinal grain", "885936", 0.57
    )
    field = nodes.new("ShaderNodeAttribute")
    field.attribute_name = "Grain coordinates"
    coords = field.outputs["Vector"]
    grain = _noise(
        nodes, links, _scaled(nodes, links, coords, (67, 76, 4.2)), 1.75, 3.0, 0.29
    )
    pores = _noise(
        nodes, links, _scaled(nodes, links, coords, (170, 175, 16)), 1.7, 2.6, 0.10
    )
    warp = _noise(
        nodes, links, _scaled(nodes, links, coords, (6.8, 7.6, 2.1)), 2.3, 2.0
    )
    grain_and_pores = _mix(nodes, links, grain, pores, 0.22)
    color_value = _mix(nodes, links, grain_and_pores, warp, 0.23)
    palette = _ramp(
        nodes,
        [
            (0.12, "4B3527"),
            (0.37, "7B5840"),
            (0.52, "967051"),
            (0.65, "AD835D"),
            (0.84, "CBA981"),
        ],
    )
    links.new(color_value, palette.inputs["Fac"])
    # An old knot and the worn wash at the foot remain visible at portrait scale.
    finish = nodes.new("ShaderNodeAttribute")
    finish.attribute_name = "Natural patina"
    patina = nodes.new("ShaderNodeMixRGB")
    patina.blend_type = "MULTIPLY"
    patina.inputs[2].default_value = _rgb("927652")
    links.new(finish.outputs["Fac"], patina.inputs[0])
    links.new(palette.outputs["Color"], patina.inputs[1])
    links.new(patina.outputs[0], shader.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.0032
    bump.inputs["Strength"].default_value = 0.15
    links.new(grain_and_pores, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 0.43
    rough.inputs["To Max"].default_value = 0.69
    links.new(pores, rough.inputs["Value"])
    links.new(rough.outputs["Result"], shader.inputs["Roughness"])
    return material


def rubber_material():
    """Satin graphite rubber with a restrained cast-surface microtexture."""
    name = "Graphite rubber • satin"
    if existing := bpy.data.materials.get(name):
        return existing
    material, shader, nodes, links = _surface(name, "323632", 0.41)
    shader.inputs["Specular IOR Level"].default_value = 0.25
    shader.inputs["Coat Weight"].default_value = 0.025
    shader.inputs["Coat Roughness"].default_value = 0.46
    tex = nodes.new("ShaderNodeTexCoord")
    coarse = _noise(nodes, links, tex.outputs["Generated"], 4.8, 2.1)
    speck = _noise(nodes, links, tex.outputs["Generated"], 175, 1.7)
    palette = _ramp(nodes, [(0.18, "2E322F"), (0.82, "3A3C38")])
    links.new(coarse, palette.inputs["Fac"])
    links.new(palette.outputs["Color"], shader.inputs["Base Color"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 0.45
    rough.inputs["To Max"].default_value = 0.53
    links.new(speck, rough.inputs["Value"])
    links.new(rough.outputs["Result"], shader.inputs["Roughness"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.0003
    bump.inputs["Strength"].default_value = 0.06
    links.new(speck, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


# Artist's centerlines in the dock's frame, with section width and depth.
_STEM = (
    (-0.105, 0.064, 0.227, 0.094, 0.084),
    (-0.113, 0.063, 0.300, 0.108, 0.088),
    (-0.097, 0.045, 0.353, 0.101, 0.084),
    (-0.082, 0.028, 0.404, 0.085, 0.077),
    (-0.065, 0.011, 0.465, 0.081, 0.069),
    (-0.036, -0.008, 0.519, 0.086, 0.077),
    (-0.020, -0.021, 0.569, 0.111, 0.097),
    (-0.015, 0.006, 0.608, 0.068, 0.060),
)
_NEAR = (
    (-0.023, -0.016, 0.515, 0.086, 0.081),
    (-0.027, -0.056, 0.575, 0.104, 0.084),
    (-0.043, -0.140, 0.631, 0.095, 0.075),
    (-0.050, -0.258, 0.685, 0.085, 0.065),
    (-0.043, -0.341, 0.708, 0.077, 0.059),
    (-0.018, -0.415, 0.746, 0.075, 0.059),
    (-0.007, -0.494, 0.806, 0.098, 0.065),
    (0.000, -0.528, 0.845, 0.126, 0.068),
    (0.000, -0.528, 0.878, 0.115, 0.061),
)
_FAR = (
    (-0.017, -0.013, 0.516, 0.083, 0.080),
    (-0.012, 0.037, 0.573, 0.105, 0.087),
    (0.006, 0.123, 0.636, 0.095, 0.078),
    (0.024, 0.245, 0.695, 0.082, 0.070),
    (0.022, 0.362, 0.715, 0.073, 0.062),
    (0.015, 0.442, 0.748, 0.083, 0.066),
    (0.004, 0.499, 0.802, 0.097, 0.067),
    (0.000, 0.526, 0.845, 0.123, 0.068),
    (0.000, 0.526, 0.878, 0.115, 0.060),
)


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3.0 - 2.0 * t)


def _grade_crowns(points):
    """Sweep a portrait's fork-end profiles into the animated surface's frame."""
    points = points.copy()
    x, y, z = points.T.copy()
    proximity = _ease((np.abs(y) - 0.275) / 0.190)
    angle = proximity * np.arctan2(BAND_NORMAL[0], BAND_NORMAL[2])
    dz = z - BAND_CENTER[2]
    points[:, 0] = x * np.cos(angle) + dz * np.sin(angle)
    points[:, 2] = BAND_CENTER[2] - x * np.sin(angle) + dz * np.cos(angle)
    # The fork sweeps below the silhouette instead of occupying the volume in
    # which the moving sheet folds. The tip outlines stay in the band frame.
    across = np.clip(np.abs(y) / 0.52, 0.0, 1.0)
    arc = np.sin(np.pi * across) ** 0.85
    neck = (1.0 - _ease((np.abs(y) - 0.025) / 0.23)) * _ease((z - 0.34) / 0.20)
    points[:, 0] += 0.245 * arc + 0.13 * neck
    points[:, 2] -= 0.175 * arc
    inner = np.clip(0.52 - np.abs(y), 0.0, 0.115)
    points -= (1.06 * inner * _ease((np.abs(y) - 0.34) / 0.115))[:, None] * BAND_NORMAL
    return points


def _patina(points):
    x, y, z = points.T
    # Growth rings around a pruned twig, located on the visible left cheek.
    ellipse_y = (y - 0.022 - (z - 0.436) * 0.23) / 0.029
    ellipse_z = (z - 0.436) / 0.042
    radius = np.sqrt(ellipse_y**2 + ellipse_z**2)
    radius += 0.047 * np.sin(4.0 * np.arctan2(ellipse_z, ellipse_y) + 0.7)
    face = _ease((-0.073 - x) / 0.040)
    rings = (
        0.48 * np.exp(-(((radius - 0.76) / 0.115) ** 2))
        + 0.63 * np.exp(-(((radius - 0.43) / 0.10) ** 2))
        + 0.60 * np.exp(-((radius / 0.19) ** 2))
    )
    collar = 0.40 * np.exp(-(((z - 0.328 - 0.065 * y) / 0.0065) ** 2))
    return np.asarray(np.minimum(1.0, face * rings + collar), dtype=np.float32)


def _end_trim(parent, side):
    """Create the small, radiused silhouette at either end of the film prop."""
    # Cross-sections are expressed in the same art frame as the cached surface.
    profile = (
        (0.519, 0.000, 0.1348),
        (0.531, -0.001, 0.1344),
        (0.542, -0.006, 0.1330),
        (0.551, -0.014, 0.1301),
        (0.556, -0.024, 0.1254),
        (0.557, -0.031, 0.1190),
    )
    verts, faces = [], []
    across = 17
    for i, (extent, height, half_width) in enumerate(profile):
        for fraction in np.linspace(-1, 1, across):
            rounded = 0.0033 * abs(fraction) ** 6 * (i / (len(profile) - 1))
            vertex = BAND_WIDTH * fraction * half_width + BAND_NORMAL * height
            verts.append(vertex + [0, side * (extent - rounded), BAND_CENTER[2]])
        if i > 0:
            for j in range(across - 1):
                a = (i - 1) * across + j
                face = (a, a + 1, a + 1 + across, a + across)
                faces.append(face if side > 0 else tuple(reversed(face)))
    data = bpy.data.meshes.new("Rounded graphite end")
    data.from_pydata(verts, [], faces)
    data.update()
    lip = bpy.data.objects.new("Graphite edge • outer crown", data)
    bpy.context.collection.objects.link(lip)
    lip.parent = parent
    data.materials.append(rubber_material())
    for face in data.polygons:
        face.use_smooth = True
    thickness = lip.modifiers.new("Rounded edge depth", "SOLIDIFY")
    thickness.thickness = 0.011
    thickness.offset = -1
    bevel = lip.modifiers.new("Molded edge highlight", "BEVEL")
    bevel.width = 0.0027
    bevel.segments = 3


def _path(knots):
    """Cubic interpolation of a sculpting stroke."""
    knots = np.asarray(knots)
    output = []
    for i in range(len(knots) - 1):
        a, b, c, d = knots[[max(0, i - 1), i, i + 1, min(i + 2, len(knots) - 1)]]
        for t in np.arange(0, 1, 0.125):
            output.append(
                0.5
                * (
                    (2 * b)
                    + (-a + c) * t
                    + (2 * a - 5 * b + 4 * c - d) * t * t
                    + (-a + 3 * b - 3 * c + d) * t * t * t
                )
            )
    return np.vstack((output, knots[-1]))


def _frames(path):
    tangent = np.gradient(path[:, :3], axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    u = np.tile([1.0, 0.0, 0.0], (len(path), 1))
    u -= tangent * tangent[:, :1]
    u /= np.linalg.norm(u, axis=1)[:, None]
    return u, np.cross(tangent, u)


def build_prop():
    """Create a single organically blended carved branch in the film scene."""
    paths = [_path(p) for p in (_STEM, _NEAR, _FAR)]
    verts, faces = [], []
    around = 40
    angle = np.arange(around) * 2 * pi / around
    for index, path in enumerate(paths):
        offset = len(verts)
        u, v = _frames(path)
        for i, (x, y, z, a, b) in enumerate(path):
            phase = i / len(path)
            profile = (
                1
                + 0.039 * np.sin(3 * angle + phase * 2.8 + index)
                + 0.022 * np.cos(5 * angle - phase * 1.6)
            )
            if index == 0:
                profile += 0.037 * np.cos(2 * angle + phase * 2.0) - 0.016 * np.cos(
                    4 * angle - phase
                )
            region = path[i, :3] + profile[:, None] * (
                a * np.cos(angle)[:, None] * u[i] + b * np.sin(angle)[:, None] * v[i]
            )
            # Shape the visible crown where the animated band passes over it.
            inset = np.clip(0.52 - np.abs(region[:, 1]), 0.0, 0.09)
            crown = BAND_CENTER[2] - 0.012 - 0.90 * inset
            region[:, 2] = np.minimum(region[:, 2], crown)
            verts.extend(_grade_crowns(region))
            if i:
                lower = offset + (i - 1) * around
                for j in range(around):
                    k = (j + 1) % around
                    faces.append(
                        (lower + j, lower + k, lower + k + around, lower + j + around)
                    )
        base = offset + (len(path) - 1) * around
        faces.append(tuple(offset + j for j in reversed(range(around))))
        faces.append(tuple(base + j for j in range(around)))
    mesh = bpy.data.meshes.new("Willow fork silhouette")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Willow fork • sculpted prop", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mesh.remesh_voxel_size = 0.006
    mesh.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new("Rounded branch junction", "SMOOTH")
    smooth.factor, smooth.iterations = 0.75, 9
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    mesh = obj.data
    for face in mesh.polygons:
        face.use_smooth = True
    pts = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", pts)
    pts = pts.reshape(-1, 3)
    coords = np.zeros_like(pts)
    total_weight = np.zeros(len(pts))
    for raw_path in paths:
        path = raw_path.copy()
        path[:, :3] = _grade_crowns(path[:, :3])
        u, v = _frames(path)
        axial = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1))
        ]
        for start in range(0, len(pts), 1024):
            take = slice(start, min(start + 1024, len(pts)))
            delta = pts[take, None, :] - path[None, :, :3]
            d2 = np.einsum("ijk,ijk->ij", delta, delta)
            near = np.argmin(d2, axis=1)
            offsets = delta[np.arange(len(near)), near]
            w = 1.0 / (d2[np.arange(len(near)), near] + 0.0014) ** 3
            local = np.column_stack(
                (
                    (offsets * u[near]).sum(axis=1),
                    (offsets * v[near]).sum(axis=1),
                    axial[near],
                )
            )
            coords[take] += w[:, None] * local
            total_weight[take] += w
    fiber = mesh.attributes.new("Grain coordinates", "FLOAT_VECTOR", "POINT")
    fiber.data.foreach_set(
        "vector",
        np.ascontiguousarray(coords / total_weight[:, None], dtype=np.float32).ravel(),
    )
    wear = mesh.attributes.new("Natural patina", "FLOAT", "POINT")
    wear.data.foreach_set("value", _patina(pts))
    mesh.materials.append(_wood())
    obj.location = (BAND_CENTER[0], BAND_CENTER[1], 0.0)
    for side in (-1, 1):
        _end_trim(obj, side)
    return obj
