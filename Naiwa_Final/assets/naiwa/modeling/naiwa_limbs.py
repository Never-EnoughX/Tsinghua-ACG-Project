"""Naiwa arms, hands, legs, and thin feet fitted to the three-view sheet.

Coordinates use a 100 px/world-unit scale. The front is -Y and v=374 is
the floor. Cross section rows below are measured on the supplied sheet.
"""

from math import ceil, cos, exp, pi, sin

import bpy


# Source row v, front-view half-body center X, side-view center Y, X/Y radii.
ARM_PROFILE = (
    (119, .332, -.045, .068, .102),
    (128, .392, -.052, .112, .155),
    (138, .463, -.065, .134, .180),
    (145, .530, -.075, .143, .191),
    (155, .605, -.075, .151, .204),
    (165, .665, -.067, .151, .212),
    (178, .748, -.056, .146, .215),
    (189, .782, -.072, .145, .191),
    (201, .803, -.092, .145, .178),
    (213, .809, -.134, .139, .160),
    (225, .817, -.184, .119, .151),
    (235, .824, -.227, .104, .140),
    (245, .824, -.275, .093, .115),
    (252, .819, -.301, .089, .092),
    (258, .812, -.315, .082, .078),
    (263, .805, -.319, .077, .073),
    (267, .795, -.321, .067, .062),
    (270, .785, -.317, .048, .045),
    (272, .775, -.312, .023, .024),
)

LEG_PROFILE = (
    (253, .355, -.082, .205, .185),
    (266, .358, -.106, .196, .201),
    (281, .368, -.110, .177, .211),
    (292, .379, -.099, .166, .194),
    (304, .395, -.076, .148, .171),
    (316, .411, -.047, .126, .146),
    (327, .425, -.017, .106, .113),
    (339, .437, .009, .080, .086),
    (349, .453, .020, .057, .066),
    (355, .456, .020, .058, .065),
    (361, .456, .014, .067, .079),
    (365, .458, .003, .062, .070),
)

# A small curved thumb reaches toward the belly. The palm itself tapers
# directly out of the wrist instead of forming a separate rounded cuff.
THUMB_PROFILE = (
    (250, .796, -.325, .031, .030),
    (255, .746, -.352, .040, .034),
    (259, .715, -.366, .036, .032),
    (263, .704, -.367, .027, .027),
    (267, .713, -.361, .023, .024),
    (269, .732, -.355, .012, .013),
)

# Heel near the leg axis with two barely separated toe lobes. The toes
# are directed both forward and outwards, as seen in the front and back.
FOOT_OUTLINE = (
    (.371, .075), (.420, .109), (.466, .083), (.493, .035),
    (.518, -.058), (.556, -.143), (.619, -.235), (.728, -.313),
    (.792, -.397), (.822, -.446), (.803, -.477), (.769, -.484),
    (.727, -.472), (.697, -.483), (.681, -.507), (.636, -.522),
    (.597, -.514), (.570, -.495), (.552, -.460), (.527, -.445),
    (.493, -.375), (.448, -.276), (.414, -.191), (.380, -.107),
    (.360, -.026),
)


def _smoothstep(amount):
    amount = max(0.0, min(1.0, amount))
    return amount * amount * (3.0 - 2.0 * amount)


def _profile_value(profile, index, amount, column):
    """Piecewise cubic interpolation with derivative limited at extrema."""
    a, b = profile[index:index + 2]
    previous = profile[max(0, index - 1)]
    following = profile[min(len(profile) - 1, index + 2)]
    width = b[0] - a[0]
    slope = (b[column] - a[column]) / width
    if abs(slope) < 1e-12:
        return a[column]
    derivative_a = (b[column] - previous[column]) / (b[0] - previous[0])
    derivative_b = (following[column] - a[column]) / (following[0] - a[0])
    derivative_a = slope * min(3.0, max(0.0, derivative_a / slope))
    derivative_b = slope * min(3.0, max(0.0, derivative_b / slope))
    t = amount
    return (
        (2 * t**3 - 3 * t**2 + 1) * a[column]
        + (t**3 - 2 * t**2 + t) * width * derivative_a
        + (-2 * t**3 + 3 * t**2) * b[column]
        + (t**3 - t**2) * width * derivative_b
    )


def _profile_rings(profile, spacing):
    rows = []
    for index, (upper, lower) in enumerate(zip(profile, profile[1:])):
        width = lower[0] - upper[0]
        subdivisions = ceil(width / spacing)
        for step in range(subdivisions):
            amount = step / subdivisions
            rows.append(
                (upper[0] + amount * width,)
                + tuple(_profile_value(profile, index, amount, column) for column in range(1, 5))
            )
    rows.append(profile[-1])
    return rows


def _principled(material):
    if material.use_nodes:
        return next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    return None


def _gradient(skin, end, name, steps=8):
    """Discrete material bands carry the color transition through OBJ/MTL."""
    skin_node = _principled(skin)
    end_node = _principled(end)
    start_color = tuple(skin_node.inputs["Base Color"].default_value) if skin_node else tuple(skin.diffuse_color)
    end_color = tuple(end_node.inputs["Base Color"].default_value) if end_node else tuple(end.diffuse_color)
    start_roughness = skin_node.inputs["Roughness"].default_value if skin_node else skin.roughness
    end_roughness = end_node.inputs["Roughness"].default_value if end_node else end.roughness
    result = [skin]
    for i in range(1, steps):
        amount = i / steps
        material_name = f"Naiwa_{name}_transition_{i:02d}"
        material = bpy.data.materials.get(material_name) or bpy.data.materials.new(material_name)
        color = tuple((1.0 - amount) * a + amount * b for a, b in zip(start_color, end_color))
        roughness = (1.0 - amount) * start_roughness + amount * end_roughness
        material.diffuse_color = color
        material.roughness = roughness
        material.use_nodes = True
        shader = _principled(material)
        shader.inputs["Base Color"].default_value = color
        shader.inputs["Roughness"].default_value = roughness
        result.append(material)
    result.append(end)
    return result


def _ring_faces(sides, ring_count, sign):
    faces = []
    for ring in range(ring_count - 1):
        row, next_row = ring * sides, (ring + 1) * sides
        for index in range(sides):
            following = (index + 1) % sides
            faces.append((row + index, next_row + index, next_row + following, row + following))
    faces.append(tuple(range(sides)))
    last_row = (ring_count - 1) * sides
    faces.append(tuple(reversed(range(last_row, last_row + sides))))
    return [tuple(reversed(face)) for face in faces] if sign < 0 else faces


def _mesh_object(name, vertices, faces, materials, face_materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for material in materials:
        mesh.materials.append(material)
    for polygon, material_index in zip(mesh.polygons, face_materials):
        polygon.material_index = material_index
        polygon.use_smooth = True
    return obj


def _tube(name, profile, sign, materials, fade=None, sides=48, spacing=2.5):
    rows = _profile_rings(profile, spacing)
    vertices = []
    for row, x, y, radius_x, radius_y in rows:
        z = (374.0 - row) / 100.0
        for sector in range(sides):
            angle = 2.0 * pi * sector / sides
            vertices.append((
                sign * (x + radius_x * cos(angle)),
                y + radius_y * sin(angle),
                z,
            ))
    faces = _ring_faces(sides, len(rows), sign)
    face_materials = []
    for upper, lower in zip(rows, rows[1:]):
        amount = _smoothstep(((upper[0] + lower[0]) / 2.0 - fade[0]) / (fade[1] - fade[0])) if fade else 0.0
        face_materials.extend([round(amount * (len(materials) - 1))] * sides)
    face_materials.extend((0, len(materials) - 1))
    return _mesh_object(name, vertices, faces, materials, face_materials)


def _closed_curve(points, steps=4):
    """Cyclic Catmull--Rom curve, sampled with counterclockwise winding."""
    points = tuple(reversed(points))
    result = []
    for i, b in enumerate(points):
        a, c, d = points[i - 1], points[(i + 1) % len(points)], points[(i + 2) % len(points)]
        for j in range(steps):
            t = j / steps
            result.append(tuple(
                0.5 * (
                    2 * b[k] + (-a[k] + c[k]) * t
                    + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t**2
                    + (-a[k] + 3 * b[k] - 3 * c[k] + d[k]) * t**3
                )
                for k in range(2)
            ))
    return result


def _foot(name, sign, material):
    outline = _closed_curve(FOOT_OUTLINE)
    center = (.463, -.129)
    # Top to sole. The localized heel rise buries the ankle join.
    layers = (
        (.15, .084, .038),
        (.36, .075, .055),
        (.61, .064, .075),
        (.82, .054, .060),
        (.95, .045, .036),
        (1.0, .032, .014),
        (.99, .019, .004),
        (.93, .009, 0.0),
        (.77, .004, 0.0),
    )
    vertices = []
    for scale, height, heel_rise in layers:
        for u, v in outline:
            x = center[0] + scale * (u - center[0])
            y = center[1] + scale * (v - center[1])
            heel = exp(-((x - .445) / .10)**2 - ((y - .025) / .15)**2)
            vertices.append((sign * x, y, height + heel_rise * heel))
    faces = _ring_faces(len(outline), len(layers), sign)
    obj = _mesh_object(name, vertices, faces, [material], [0] * len(faces))
    obj.data.polygons[-1].use_smooth = False
    return obj


def build_limbs(materials):
    """Build mirrored limbs and return the linked Blender objects."""
    arm_materials = _gradient(materials["Skin"], materials["Hand"], "wrist")
    leg_materials = _gradient(materials["Skin"], materials["Foot"], "ankle")
    objects = []
    for side, sign in (("L", -1), ("R", 1)):
        objects.extend((
            _tube(f"Naiwa_arm_{side}", ARM_PROFILE, sign, arm_materials, fade=(235, 260)),
            _tube(f"Naiwa_thumb_{side}", THUMB_PROFILE, sign, [materials["Hand"]], sides=28, spacing=1.5),
            _tube(f"Naiwa_leg_{side}", LEG_PROFILE, sign, leg_materials, fade=(338, 361)),
            _foot(f"Naiwa_foot_{side}", sign, materials["Foot"]),
        ))
    return objects
