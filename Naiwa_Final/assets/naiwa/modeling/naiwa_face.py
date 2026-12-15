"""The raised eyes and closed smile traced from Naiwa's orthographic front."""

from math import cos, hypot, pi, sin

import bpy


_IMAGE_CENTER_U = 114.5
_IMAGE_GROUND_V = 374.0
_PIXELS_PER_UNIT = 100.0
_CAP_SIDES = 64


def _x(u):
    return (u - _IMAGE_CENTER_U) / _PIXELS_PER_UNIT


def _z(v):
    return (_IMAGE_GROUND_V - v) / _PIXELS_PER_UNIT


def _linear(srgb):
    value = srgb / 255.0
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _material(overrides, key, name, rgb):
    material = overrides.get(key)
    if material is not None:
        return material

    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    color = (*map(_linear, rgb), 1.0)
    material.diffuse_color = color
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = 0.58
    shader.inputs["Specular IOR Level"].default_value = 0.24
    return material


def _mesh_object(name, vertices, faces, materials, slot_ids, front_face_count):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for material in materials:
        mesh.materials.append(material)
    for polygon, slot in zip(mesh.polygons, slot_ids):
        polygon.material_index = slot
        polygon.use_smooth = polygon.index < front_face_count

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _cap(name, front_y, center, radii, surface, rings, materials, offset=(0.0, 0.0),
         eye_side=0):
    """Close a shallow elliptical cap with a skirt that sits inside the skin."""
    center_x, center_z = center
    radius_x, radius_z = radii
    offset_x, offset_z = offset

    def point(radius, angle):
        pupil_shift = min(1.0, max(0.0, (0.80 - radius) / 0.32))
        x = center_x + radius_x * radius * cos(angle) + offset_x * pupil_shift
        z = center_z + radius_z * radius * sin(angle) + offset_z * pupil_shift
        return (x, surface(x, z, radius), z)

    verts = [point(0.0, 0.0)]
    faces = []
    slots = []
    for ring, (radius, slot) in enumerate(rings):
        start = len(verts)
        verts.extend(point(radius, 2 * pi * i / _CAP_SIDES) for i in range(_CAP_SIDES))
        for i in range(_CAP_SIDES):
            j = (i + 1) % _CAP_SIDES
            if ring == 0:
                faces.append((0, start + i, start + j))
            else:
                inner = start - _CAP_SIDES
                faces.append((inner + i, start + i, start + j, inner + j))
            slots.append(slot)

    front_face_count = len(faces)
    rim = len(verts) - _CAP_SIDES
    skirt = len(verts)
    for i in range(_CAP_SIDES):
        x, y, z = verts[rim + i]
        # The outer half of a tilted eye returns into the head slightly
        # inboard. A straight rear wall here reads as a second iris in profile.
        inset = 0.9 * max(0.0, eye_side * (x - center_x))
        rear_x = x - eye_side * inset
        rear_y = max(y + 0.004, front_y(rear_x, z) + 0.006)
        verts.append((rear_x, rear_y, z))
        j = (i + 1) % _CAP_SIDES
        faces.append((rim + i, skirt + i, skirt + j, rim + j))
        slots.append(rings[-1][1])

    faces.append(tuple(range(skirt + _CAP_SIDES - 1, skirt - 1, -1)))
    slots.append(rings[-1][1])
    return _mesh_object(name, verts, faces, materials, slots, front_face_count)


def _eye_surface(front_y, center_x, center_z, side):
    def surface(x, z, radius):
        # Preserve the traced front ellipse. The other projection is guided
        # by the side view rather than warped by the head's cross-section.
        # The pupil sits at side u≈312; the green ring centers near u≈309.
        t = max(0.0, (radius - 0.50) / 0.50)
        ring_blend = t * t * (3.0 - 2.0 * t)
        depth_slope = 0.66 + 0.09 * ring_blend
        vertical_slope = 0.025 + 0.14 * ring_blend
        y = (
            -0.357
            + side * (x - center_x) * depth_slope
            + (z - center_z) * vertical_slope
            - (0.035 + 0.002 * (1.0 - radius * radius)) * (1.0 - ring_blend)
        )
        # Leave clearance for the smoothed skin while preserving the
        # regular pupil wherever the reference plane already clears it.
        clearance = 0.006 + 0.003 * (1.0 - ring_blend)
        return min(y, front_y(x, z) - clearance)

    return surface


def _smile(front_y, material, lip_height):
    """A sub-pixel tapered ribbon whose front follows the face and low lip."""
    vertices = []
    faces = []
    steps = 48
    for segment in range(steps + 1):
        t = 2 * segment / steps - 1.0
        x = _x(114.5 + 13.1 * t)
        z = _z(98.25 - 1.45 * t * t)
        half_height = 0.00012 + 0.0049 * (1.0 - t * t) ** 1.35
        for side in (-1, 1):
            edge_z = z + side * half_height
            skin_y = front_y(x, edge_z)
            y = skin_y - lip_height(x, edge_z) - 0.0018
            vertices.append((x, y, edge_z))
            vertices.append((x, skin_y + 0.0020, edge_z))

    for segment in range(steps):
        a = segment * 4
        faces.append((a, a + 4, a + 6, a + 2))
    for segment in range(steps):
        a = segment * 4
        faces.extend((
            (a + 3, a + 7, a + 5, a + 1),
            (a + 2, a + 6, a + 7, a + 3),
            (a, a + 1, a + 5, a + 4),
        ))
    end = 4 * steps
    faces.extend(((0, 2, 3, 1), (end, end + 1, end + 3, end + 2)))
    return _mesh_object("Naiwa_Mouth_Closed", vertices, faces, (material,), [0] * len(faces), steps)


def build_face(front_y, materials):
    """Build face features on an existing skin surface facing negative Y.

    The optional material keys eye_pupil, eye_iris_inner, eye_iris, eye_rim,
    mouth and body accept Blender materials. Use the torso material for body
    to include the almost flat lower lip with a continuous skin color.
    """
    pupil = _material(materials, "eye_pupil", "Naiwa_Eye_Pupil", (10, 17, 7))
    iris_inner = _material(materials, "eye_iris_inner", "Naiwa_Eye_Iris_Inner", (109, 137, 76))
    iris = _material(materials, "eye_iris", "Naiwa_Eye_Iris", (151, 176, 98))
    rim = _material(materials, "eye_rim", "Naiwa_Eye_Rim", (137, 157, 79))
    mouth = _material(materials, "mouth", "Naiwa_Mouth", (106, 73, 17))
    eyes = []
    eye_rings = ((0.24, 0), (0.37, 0), (0.50, 0), (0.57, 1), (0.68, 1),
                 (0.79, 2), (0.91, 2), (0.96, 3), (1.00, 3))
    for label, side, u, v, pupil_u in (
        ("L", -1, 95.4, 79.9, -0.26),
        ("R", 1, 133.6, 80.0, 0.27),
    ):
        center_x, center_z = _x(u), _z(v)
        eyes.append(_cap(
            f"Naiwa_Eye_{label}", front_y, (center_x, center_z), (0.073, 0.081),
            _eye_surface(front_y, center_x, center_z, side),
            eye_rings, (pupil, iris_inner, iris, rim),
            (pupil_u / _PIXELS_PER_UNIT, -0.008), eye_side=side,
        ))

    body = materials.get("body")
    lip_x, lip_z = _x(114.5), _z(99.0)
    lip_rx, lip_rz = 0.142, 0.021

    def lip_profile(radius):
        return 0.0007 + 0.0055 * (1.0 - radius * radius) ** 2

    def lip_height(x, z):
        if body is None:
            return 0.0
        radius = hypot((x - lip_x) / lip_rx, (z - lip_z) / lip_rz)
        return lip_profile(radius) if radius < 1.0 else 0.0

    features = list(eyes)
    if body is not None:
        features.append(_cap(
            "Naiwa_Lip_Low_Relief", front_y, (lip_x, lip_z), (lip_rx, lip_rz),
            lambda x, z, r: front_y(x, z) - lip_profile(r),
            ((0.22, 0), (0.5, 0), (0.72, 0), (0.9, 0), (1.0, 0)), (body,),
        ))
    features.append(_smile(front_y, mouth, lip_height))
    return features
