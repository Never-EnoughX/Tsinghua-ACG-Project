import math
import sys
from bisect import bisect_right
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from naiwa_face import build_face
from naiwa_limbs import build_limbs


# The poster is 560 x 410. Rows share one height across all three views.
# Each row contains the body limits in front (excluding hanging arms),
# and then the rear and front limits in the left side view.
PROFILE = [
    (58.8, 114.5, 114.5, 286.5, 286.5),
    (60, 102, 125.8, 276, 298),
    (65, 94, 135, 266, 307),
    (72, 88, 141, 259, 312),
    (80, 85, 144, 254, 313.4),
    (88, 83, 146, 249, 317.8),
    (96, 81, 147.5, 245, 320.5),
    (105, 79, 150, 241, 318),
    (110, 77, 151.5, 239, 315),
    (120, 72, 157, 235, 311),
    (130, 64, 165, 231, 311.5),
    (140, 53.5, 175, 229, 313.5),
    (150, 50, 178, 226, 317.5),
    (160, 52, 177, 225, 320.5),
    (170, 51.8, 177.5, 224, 327),
    (180, 48, 181, 223, 332.5),
    (190, 45, 183, 222, 337.5),
    (200, 43.8, 184.2, 221.5, 340.5),
    (215, 43.3, 184.5, 221.5, 343),
    (225, 44, 184, 222, 343.6),
    (235, 46.5, 182.6, 224, 342.5),
    (245, 49.7, 179.5, 226.5, 339),
    (255, 53.7, 175.4, 230.3, 333.7),
    (265, 58, 171, 237, 326.3),
    (275, 62.8, 166.1, 248, 315.5),
    (280, 65.5, 163.4, 258, 307),
    (283, 73.5, 155.5, 263, 299.2),
    (285.4, 90.5, 138.5, 272, 291.8),
    (286.5, 114.5, 114.5, 281, 281),
]

PATCH = [
    (150, 113.5, 113.5),
    (151, 102, 125),
    (155, 90, 138),
    (160, 79, 147),
    (170, 66, 163),
    (180, 58, 171),
    (190, 52, 176),
    (200, 48, 180),
    (210, 47, 181.0),
    (215, 47, 181),
    (220, 49, 179),
    (230, 58, 171),
    (235, 68, 161),
    (240, 84, 145),
    (242, 102, 128),
    (243, 115, 115),
]


class Profile:
    def __init__(self, rows):
        self.rows = rows
        self.positions = [row[0] for row in rows]
        self.slopes = [self._slope(i) for i in range(len(rows))]

    def _slope(self, i):
        rows = self.rows
        left, right = max(0, i - 1), min(i + 1, len(rows) - 1)
        width = rows[right][0] - rows[left][0]
        return [(b - a) / width for a, b in zip(rows[left][1:], rows[right][1:])]

    def __call__(self, position):
        i = max(0, min(len(self.rows) - 2, bisect_right(self.positions, position) - 1))
        width = self.positions[i + 1] - self.positions[i]
        t = max(0.0, min(1.0, (position - self.positions[i]) / width))
        s = t * t * (3 - 2 * t)
        return tuple(
            (1 - s) * a + s * b + width * t * (1 - t) * ((1 - t) * m - t * n)
            for a, b, m, n in zip(self.rows[i][1:], self.rows[i + 1][1:], self.slopes[i], self.slopes[i + 1])
        )


body_profile = Profile(PROFILE)
patch_profile = Profile(PATCH)


def patch_limits(row):
    for cap, neighbor in ((PATCH[0], PATCH[1]), (PATCH[-1], PATCH[-2])):
        a, center, _ = cap
        b, left, right = neighbor
        t = (row - a) / (b - a)
        if 0 <= t < 1:
            return center + (left - center) * math.sqrt(t), center + (right - center) * math.sqrt(t)
    return patch_profile(row)


def cross_section(row):
    left, right, back, front = body_profile(row)
    return (left + right) / 2, (right - left) / 2, (back + front) / 2, (front - back) / 2


def y_front(x, z):
    cx, rx, cy, ry = cross_section(374 - z * 100)
    q = max(-1.0, min(1.0, (100 * x + 114.5 - cx) / max(rx, 1e-6)))
    return (273 - cy - ry * math.sqrt(1 - q * q)) / 100


def skin(angle, row):
    cx, rx, cy, ry = cross_section(row)
    u = cx + rx * math.sin(angle)
    v = cy + ry * math.cos(angle)
    return Vector(((u - 114.5) / 100, (273 - v) / 100, (374 - row) / 100))


def skin_normal(angle, row):
    da = skin(angle + 0.001, row) - skin(angle - 0.001, row)
    dz = skin(angle, row - 0.001) - skin(angle, row + 0.001)
    return da.cross(dz).normalized()


class Part:
    def __init__(self, name):
        self.name = name
        self.vertices = []
        self.faces = []
        self.normals = []

    def point(self, angle, row, normal=None):
        index = len(self.vertices)
        self.vertices.append(skin(angle, row))
        self.normals.append(normal if normal is not None else skin_normal(angle, row))
        return index

    def connect(self, lower, upper):
        if len(lower) == 1:
            self.faces.extend((lower[0], b, a) for a, b in zip(upper, upper[1:]))
        elif len(upper) == 1:
            self.faces.extend((a, b, upper[0]) for a, b in zip(lower, lower[1:]))
        else:
            self.faces.extend((a, b, d, c) for a, b, c, d in zip(lower, lower[1:], upper, upper[1:]))

    def object(self, material):
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.update()
        for polygon in mesh.polygons:
            polygon.use_smooth = True
        mesh.normals_split_custom_set_from_vertices(self.normals)
        mesh.materials.append(material)
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj


def build_body(materials):
    body, belly = Part("Body"), Part("Belly")
    top, bottom = PROFILE[0][0], PROFILE[-1][0]
    p_top, p_bottom = PATCH[0][0], PATCH[-1][0]
    rows = {top, bottom, p_top, p_bottom}
    for start, end, count in ((top, p_top, 64), (p_top, p_bottom, 72), (p_bottom, bottom, 44)):
        rows.update(start + (end - start) * (1 - math.cos(math.pi * i / count)) / 2 for i in range(1, count))
    last_body = last_belly = None
    count = 108
    for row in sorted(rows, reverse=True):
        if row in (top, bottom):
            current = [body.point(0.0, row, (0.0, 0.0, 1.0 if row == top else -1.0))]
        else:
            cx, rx, _, _ = cross_section(row)
            in_patch = p_top <= row <= p_bottom
            left, right = (0.0, 0.0)
            if in_patch:
                u1, u2 = patch_limits(row)
                left = math.asin(max(-0.995, min(0.995, (u1 - cx) / rx)))
                right = math.asin(max(-0.995, min(0.995, (u2 - cx) / rx)))
            current = [
                body.point(right + (math.tau + left - right) * j / count, row)
                for j in range(count + (left != right))
            ]
            if left == right:
                current.append(current[0])
            if in_patch:
                if left != right:
                    patch = [belly.point(left + (right - left) * j / 64, row) for j in range(65)]
                else:
                    patch = [belly.point(left, row)]
                if last_belly:
                    belly.connect(last_belly, patch)
                last_belly = patch
        if last_body:
            body.connect(last_body, current)
        last_body = current
    return [body.object(materials["Skin"]), belly.object(materials["Cream"])]


def material(name, color, roughness):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    return m


def weld_skin(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    shell = objects[0]
    bpy.context.view_layer.objects.active = shell
    bpy.ops.object.join()
    bm = bmesh.new()
    bm.from_mesh(shell.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.00002)
    bm.to_mesh(shell.data)
    bm.free()

    shell.data.remesh_voxel_size = 0.0095
    shell.data.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    smooth = shell.modifiers.new("Smooth joins", "SMOOTH")
    smooth.factor = 1.0
    smooth.iterations = 13
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    joins = shell.vertex_groups.new(name="Shoulder and hip transitions")
    for vertex in shell.data.vertices:
        x, _, z = vertex.co
        shoulder = math.exp(-((z - 2.17) / 0.32) ** 2 - ((abs(x) - 0.55) / 0.24) ** 2)
        hip = math.exp(-((z - 0.94) / 0.17) ** 2 - ((abs(x) - 0.38) / 0.25) ** 2)
        weight = max(shoulder, hip)
        if weight >= 0.04:
            joins.add([vertex.index], weight, "REPLACE")
    blend = shell.modifiers.new("Feather shoulder and hip joins", "SMOOTH")
    blend.factor = 0.85
    blend.iterations = 66
    blend.vertex_group = joins.name
    bpy.ops.object.modifier_apply(modifier=blend.name)
    simplify = shell.modifiers.new("Reduce grid density", "DECIMATE")
    simplify.ratio = 0.66
    bpy.ops.object.modifier_apply(modifier=simplify.name)
    return shell


def patch_field(point):
    x, y, z = point
    row = 374 - z * 100
    lo, hi = patch_limits(row)
    cx, _, cy, _ = cross_section(row)
    lo = (lo - 114.5) / 100
    hi = (hi - 114.5) / 100
    front = (273 - cy) / 100 + 0.006
    return min(x - lo, hi - x, front - y, (row - PATCH[0][0]) / 100, (PATCH[-1][0] - row) / 100)


def split_skin(shell, colors):
    mesh = shell.data
    points = [v.co.copy() for v in mesh.vertices]
    normals = [v.normal.copy() for v in mesh.vertices]
    field = [patch_field(p) for p in points]
    border = {}

    def intersection(a, b):
        key = min(a, b), max(a, b)
        if key not in border:
            t = field[a] / (field[a] - field[b])
            border[key] = len(points)
            points.append(points[a].lerp(points[b], t))
            normals.append(normals[a].lerp(normals[b], t).normalized())
        return border[key]

    def face_clip(ids, inside):
        face = []
        for a, b in zip(ids, ids[1:] + ids[:1]):
            keep_a = (field[a] >= 0) == inside
            keep_b = (field[b] >= 0) == inside
            if keep_a:
                face.append(a)
            if keep_a != keep_b:
                face.append(intersection(a, b))
        return face

    faces = {False: [], True: []}
    for polygon in mesh.polygons:
        ids = list(polygon.vertices)
        signs = [field[i] >= 0.0 for i in ids]
        if all(signs) or not any(signs):
            faces[signs[0]].append(ids)
        else:
            for inside in faces:
                face = face_clip(ids, inside)
                if len(face) >= 3:
                    faces[inside].append(face)

    shapes = []
    for inside, name in ((False, "Body"), (True, "Belly")):
        result = Part(name)
        index = {}
        for face in faces[inside]:
            for vertex in face:
                if vertex not in index:
                    index[vertex] = len(result.vertices)
                    result.vertices.append(points[vertex])
                    result.normals.append(normals[vertex])
            result.faces.append([index[i] for i in face])
        shapes.append(result.object(colors["Cream" if inside else "Skin"]))
    bpy.data.objects.remove(shell, do_unlink=True)
    shapes[0].name = "Body"
    shapes[0].data.name = "Body"
    return shapes


def skin_gradients(objects, palette):
    front = Profile([
        (58, .80, .69, .153), (69, .80, .66, .144), (83, .77, .56, .119),
        (92, .73, .46, .092), (105, .61, .321, .070), (114, .63, .35, .073),
        (128, .67, .425, .077), (147, .74, .517, .105), (180, .77, .514, .101),
        (213, .74, .45, .092), (238, .68, .38, .079), (256, .62, .336, .068),
        (276, .55, .276, .055), (296, .63, .368, .076), (324, .65, .375, .080),
        (346, .57, .319, .073), (355, .47, .294, .097), (366, .218, .156, .090),
        (374, .124, .086, .048),
    ])
    rear = Profile([
        (58, .79, .68, .158), (75, .79, .665, .142), (105, .79, .610, .124),
        (130, .77, .59, .109), (156, .75, .543, .095), (192, .74, .499, .087),
        (220, .72, .461, .085), (245, .70, .400, .071), (259, .67, .348, .068),
        (276, .56, .276, .055), (296, .74, .495, .112), (325, .68, .39, .090),
        (346, .61, .366, .099), (355, .46, .297, .103), (366, .214, .157, .089),
        (374, .135, .093, .049),
    ])
    hand = Profile([
        (58, .80, .66, .145), (128, .78, .59, .115), (155, .77, .55, .105),
        (205, .744, .501, .087), (236, .721, .454, .083), (245, .494, .302, .077),
        (254, .177, .138, .080), (262, .087, .067, .043), (272, .069, .050, .031),
        (374, .069, .050, .031),
    ])
    cream = Profile([
        (150, .685, .611, .459), (167, .686, .612, .467), (182, .690, .612, .476),
        (207, .626, .531, .382), (221, .583, .479, .333), (235, .533, .424, .285),
        (243, .515, .403, .269),
    ])
    width, height = 128, 512
    maps = bpy.data.images.new("Naiwa_Albedo", width=width, height=height, alpha=False)

    def srgb(value):
        return 12.92 * value if value < 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055

    pixels = []
    for j in range(height):
        row = 374 - 316 * (j + 0.5) / height
        f, r, h, c = front(row), rear(row), hand(row), cream(row)
        for x in range(width):
            u = (x + 0.5) / width
            q = max(0.0, min(1.0, (u - 0.365) / 0.39))
            gold = tuple(a + (b - a) * q for a, b in zip(r, f))
            hand_fade = max(0.0, min(1.0, (u - 0.10) / 0.24))
            blend = tuple(a + (b - a) * hand_fade for a, b in zip(h, gold))
            rgb = c if u > 0.84 else blend
            pixels.extend([*(srgb(value) for value in rgb), 1.0])
    maps.pixels.foreach_set(pixels)
    maps.filepath_raw = str(ROOT / "Naiwa_Albedo.png")
    maps.file_format = "PNG"
    maps.save()

    for material_name in ("Skin", "Cream"):
        skin_material = palette[material_name]
        texture = skin_material.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = maps
        texture.extension = "EXTEND"
        bsdf = skin_material.node_tree.nodes.get("Principled BSDF")
        skin_material.node_tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
    for obj in objects:
        uv = obj.data.uv_layers.new(name="ColorUV")
        for loop in obj.data.loops:
            x, y, z = obj.data.vertices[loop.vertex_index].co
            row = 374 - 100 * z
            cx, rx, cy, ry = cross_section(row)
            angle = max(-1.0, min(1.0, (273 - y * 100 - cy) / max(ry, 0.01)))
            u = 0.560 + 0.195 * angle
            if obj.name == "Belly":
                u = 0.93
            elif 100 < row < 276:
                x_ratio = max(0.0, min(1.0, (abs(x) - (rx / 100 + 0.02)) / 0.14))
                outside_hand = abs(x) >= 0.648 and -0.50 < y < -0.225 and 235 <= row <= 276
                if outside_hand:
                    x_ratio = 1.0
                u += (0.10 - u) * x_ratio * x_ratio * (3 - 2 * x_ratio)
            uv.uv[loop.index].vector = (u, z / 3.16)


def aim(obj, location):
    obj.rotation_euler = (Vector(location) - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_light(name, position, target, strength, size):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = strength
    light.shape = "DISK"
    light.size = size
    obj = bpy.data.objects.new(name, light)
    bpy.context.collection.objects.link(obj)
    obj.location = position
    aim(obj, target)


def studio(samples):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Diffuse studio")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    environment = nodes.get("Background")
    environment.inputs["Color"].default_value = (0.7, 0.7, 0.7, 1.0)
    environment.inputs["Strength"].default_value = 0.53
    white = nodes.new("ShaderNodeBackground")
    white.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    white.inputs["Strength"].default_value = 1.6
    path = nodes.new("ShaderNodeLightPath")
    background = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Camera Ray"], background.inputs[0])
    links.new(environment.outputs[0], background.inputs[1])
    links.new(white.outputs[0], background.inputs[2])
    links.new(background.outputs[0], nodes.get("World Output").inputs[0])
    scene.world = world
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.005))
    ground = bpy.context.object
    ground.name = "Preview Floor"
    ground.visible_camera = False
    ground.data.materials.append(material("Studio ground", (0.83, 0.83, 0.83), 0.9))
    add_light("Key", (-3.6, -4.4, 7.3), (0, 0, 1.6), 560, 5.0)
    add_light("Fill", (4.2, -2.1, 4.2), (0, 0, 1.6), 215, 4.2)
    add_light("Rim", (2.0, 4.4, 6.6), (0, 0, 1.5), 400, 4.1)
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 3.58
    camera.data.clip_end = 260
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.render.resolution_x = 350
    scene.render.resolution_y = 505
    scene.render.resolution_percentage = 100
    return scene, camera


def render_view(scene, camera, name, direction, center):
    camera.location = Vector(center) + 6.0 * Vector(direction).normalized()
    aim(camera, center)
    bpy.ops.render.render()
    bpy.data.images["Render Result"].save_render(str(ROOT / f"{name}.png"), scene=scene)


def verify_export(path, geometry):
    for obj in geometry:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y",
                          use_split_objects=True, use_split_groups=False)
    body, belly = (bpy.data.objects.get(name) for name in ("Body", "Belly"))
    if any(obj is None or obj.type != "MESH" or not obj.data.polygons for obj in (body, belly)):
        raise RuntimeError("Independent body and belly meshes did not survive OBJ import")
    for obj in (body, belly):
        material = obj.data.materials[0]
        images = [node.image for node in material.node_tree.nodes if node.type == "TEX_IMAGE"]
        if len(images) != 1 or not images[0] or min(images[0].size) <= 0:
            raise RuntimeError(f"Missing diffuse texture for {obj.name}")
    print(f"OBJ verified: Belly {len(belly.data.vertices)} vertices, {len(belly.data.polygons)} faces", flush=True)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    bpy.ops.wm.read_factory_settings(use_empty=True)
    palette = {
        "Skin": material("Skin_Golden", (0.83, 0.581, 0.116), 0.62),
        "Cream": material("Belly_Cream", (0.78, 0.682, 0.500), 0.68),
        "Hand": material("Hand_Olive_Gray", (0.104, 0.078, 0.056), 0.61),
        "Foot": material("Foot_Taupe", (0.296, 0.225, 0.149), 0.62),
    }
    shell = weld_skin(build_body(palette) + build_limbs(palette))
    geometry = split_skin(shell, palette)
    skin_gradients(geometry, palette)
    geometry.extend(build_face(y_front, palette))

    bpy.ops.object.select_all(action="DESELECT")
    for obj in geometry:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = geometry[0]
    bpy.ops.wm.obj_export(
        filepath=str(ROOT / "Naiwa.obj"), export_selected_objects=True,
        export_materials=True, export_uv=True,
        export_normals=True, forward_axis="NEGATIVE_Z", up_axis="Y", path_mode="RELATIVE",
    )
    obj_path = ROOT / "Naiwa.obj"
    text = obj_path.read_text(encoding="utf-8")
    obj_path.write_text("".join(line + ("g " + line[2:] if line.startswith("o ") else "")
                                for line in text.splitlines(keepends=True)), encoding="utf-8", newline="\n")
    verify_export(obj_path, geometry)

    if "--no-render" in args:
        return
    scene, camera = studio(12 if "--draft" in args else 32)
    render_view(scene, camera, "Front", (0, -1, 0), (0, -0.09, 1.575))
    render_view(scene, camera, "Side", (-1, -0.030, 0.105), (0, -0.09, 1.575))
    render_view(scene, camera, "Back", (0, 1, 0), (0, -0.09, 1.575))
    bpy.data.objects["Preview Floor"].visible_camera = True
    scene.render.resolution_x = 580
    scene.render.resolution_y = 680
    render_view(scene, camera, "Naiwa_Preview", (0.60, -1, 0.09), (0, -0.10, 1.56))


if __name__ == "__main__":
    main()
