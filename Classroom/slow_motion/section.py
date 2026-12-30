"""Blender Cycles view through the first contact, in the floating body frame."""

import bpy
import math
import sys
from pathlib import Path
import numpy as np
from mathutils import Vector

opts = sys.argv[sys.argv.index("--") + 1 :]
root = Path(opts[0]).resolve()
device = opts[1]
start, end = map(int, opts[2:4])
scene_root = Path(__file__).resolve().parents[2] / "Naiwa_Final/variants/lotus_buoyant"
n = np.load(root / "impact.npz")
scan = np.load(scene_root / "cache/scan_closed.npz")
X, Y, H, D = n["X"], n["Y"], n["H"], n["grid"]
ix, iy = n["point"]
datum = np.array([X[ix], Y[iy]])
z0 = H[ix, iy]
poses = n["p"]
mats = n["R"]
idx0 = n["idx"][0]
if start < idx0 or end > n["idx"][-1] + 1 or start >= end:
    raise ValueError("Substeps must be within the mechanical replay")
verts = scan["vertices"].astype(float) * n["radius"]
faces = scan["faces"]
scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.outliner.orphans_purge(do_recursive=True)
scene.render.engine = "CYCLES"
scene.render.use_persistent_data = True
scene.cycles.device = "CPU"
if device == "gpu":
    cp = bpy.context.preferences.addons["cycles"].preferences
    cp.compute_device_type = "OPTIX"
    cp.refresh_devices()
    for gpu in cp.devices:
        gpu.use = gpu.type == "OPTIX"
    if not any(gpu.use for gpu in cp.devices):
        raise RuntimeError("No OptiX device found. Use --device cpu.")
    scene.cycles.device = "GPU"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX" if scene.cycles.device == "GPU" else "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 3
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 1
scene.cycles.use_adaptive_sampling = False
scene.cycles.seed = 37
scene.cycles.use_animated_seed = False
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.resolution_x = 960
scene.render.resolution_y = scene.render.resolution_x * 3 // 4
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.compression = 16
scene.render.film_transparent = False
scene.world.use_nodes = True
wd = scene.world.node_tree
bg = wd.nodes.get("Background")
bg.inputs["Color"].default_value = (0.43, 0.59, 0.78, 1)
bg.inputs["Strength"].default_value = 0.27


def attach(o):
    bpy.context.collection.objects.link(o)
    return o


def lamp(name, loc, energy, size, color, target=(0, 0, 0.75)):
    light = bpy.data.lights.new(name, type="AREA")
    light.shape = "DISK"
    light.energy = energy
    light.size = size
    light.color = color
    a = attach(bpy.data.objects.new(name, light))
    a.location = loc
    a.rotation_euler = (Vector(target) - a.location).to_track_quat("-Z", "Y").to_euler()


lamp("Sunlit edges", (-0.86, -0.62, 2.00), 42, 0.58, (1, 0.91, 0.76))
lamp("Sky light", (0.98, -0.45, 1.53), 12, 0.91, (0.63, 0.85, 1))
lamp("Rim light", (0.3, 1.15, 1.7), 56, 0.64, (0.93, 1, 1))


def mat(name, col, rough=0.6, emit=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    p = nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    if emit:
        em = nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1)
        em.inputs["Strength"].default_value = emit
        m.node_tree.links.new(em.outputs[0], nodes.get("Material Output").inputs[0])
    return m


rabbitmat = mat("Glazed porcelain", (0.81, 0.87, 0.93), 0.35)
cream = mat("Response of the belly", (0.97, 0.70, 0.24), 0.58)
m = cream.node_tree
col = m.nodes.new("ShaderNodeVertexColor")
col.layer_name = "strain"
m.links.new(col.outputs["Color"], m.nodes.get("Principled BSDF").inputs["Base Color"])
depth = mat("Cross section", (0.22, 0.052, 0.012), 0.72)
mm = depth.node_tree
q = mm.nodes.new("ShaderNodeVertexColor")
q.layer_name = "strain"
mm.links.new(q.outputs["Color"], mm.nodes.get("Principled BSDF").inputs["Base Color"])
mm.links.new(
    q.outputs["Color"], mm.nodes.get("Principled BSDF").inputs["Emission Color"]
)
mm.nodes.get("Principled BSDF").inputs["Emission Strength"].default_value = 0.43
linecolor = mat("Reference profile", (0.001, 0.008, 0.014), 0.5, 0.7)
gold = mat("Tissue marker", (1, 0.70, 0.06), 0.4, 1.2)
border = mat("Measured contour", (0.021, 0.055, 0.060), 0.4, 0.79)


def mesh(name, v, f, material, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    obj = attach(bpy.data.objects.new(name, me))
    obj.data.materials.append(material)
    return obj


def fill_col(o, cc):
    data = o.data.color_attributes.get("strain")
    if not data:
        data = o.data.color_attributes.new(
            name="strain", type="FLOAT_COLOR", domain="POINT"
        )
    data.data.foreach_set(
        "color",
        np.c_[cc.reshape(-1, 3), np.ones(cc.size // 3)].astype(np.float32).ravel(),
    )
    o.data.update()


def move(o, v):
    o.data.vertices.foreach_set("co", np.ascontiguousarray(v, dtype=np.float32).ravel())
    o.data.update()


bun = mesh("Bunny 1", verts, faces, rabbitmat)


def gridf(nx, ny):
    a = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]).ravel()
    return np.stack((a, a + ny, a + ny + 1, a + 1), 1)


def shade_back():
    m = mat("Lagoon sky", (0.05, 0.16, 0.20), emit=1.0)
    nt = m.node_tree
    nodes = nt.nodes
    c = nodes.new("ShaderNodeVertexColor")
    c.layer_name = "strain"
    nt.links.new(c.outputs[0], nodes.get("Emission").inputs[0])
    bg = mesh(
        "Studio",
        np.array([[-4.0, 2, -2], [4, 2, -2], [4, 2, 3], [-4, 2, 3]]),
        np.array([[0, 1, 2, 3]]),
        m,
    )
    bg.visible_shadow = False
    bg.visible_diffuse = False
    bg.visible_glossy = False
    move(bg, np.array([[-3, 2, 0.07], [3, 2, 0.07], [3, 2, 1.17], [-3, 2, 1.17]]))
    fill_col(
        bg,
        np.array(
            [
                [0.012, 0.039, 0.041],
                [0.011, 0.083, 0.095],
                [0.119, 0.336, 0.38],
                [0.07, 0.25, 0.3],
            ]
        ),
    )
    return bg


bg = shade_back()
cdata = bpy.data.cameras.new("Orthographic section")
cam = attach(bpy.data.objects.new("Camera", cdata))
scene.camera = cam
cdata.type = "ORTHO"
elev = math.radians(6.0)
cdata.ortho_scale = 1.055
cx = 0.066
cz = 0.735
aim = Vector((cx, 0, cz))
cam.location = aim + Vector((0, -math.cos(elev), math.sin(elev))) * 3.1
cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()


def profile(name, paths, rad, material):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.bevel_depth = rad
    c.bevel_resolution = 3
    c.resolution_u = 1
    c.use_fill_caps = True
    for p in paths:
        sp = c.splines.new("POLY")
        sp.points.add(len(p) - 1)
        sp.points.foreach_set(
            "co", np.c_[p, np.ones(len(p))].astype(np.float32).ravel()
        )
    ob = attach(bpy.data.objects.new(name, c))
    ob.data.materials.append(material)
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    return ob


def pin(name, material, r):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=r)
    o = bpy.context.object
    o.name = name
    o.data.materials.append(material)
    o.visible_shadow = False
    o.visible_diffuse = False
    o.visible_glossy = False
    return o


def elevate(x, z, offset):
    # Shift guides along an orthographic viewing ray, preserving the measured height.
    return np.stack((x, np.full_like(x, -offset), z + offset * math.tan(elev)), axis=-1)


def section(angle, start, end, stem):
    # Bilinearly sample the moving skin in a plane through the tracked node.
    a = math.radians(angle)
    R = np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]
    )
    groups = []
    S = 201
    T = 69
    L = 33
    xx = np.linspace(-0.80, 0.80, S)
    yy = np.linspace(0, 0.55, T)
    u, v = np.meshgrid(xx, yy, indexing="ij")
    bases = np.stack((u, v), -1) @ R[:2, :2].T + datum
    z = (bases - [X[0], Y[0]]) / np.array([np.mean(np.diff(X)), np.mean(np.diff(Y))])
    i, j = np.floor(z).astype(int).transpose(2, 0, 1)
    i = np.clip(i, 0, len(X) - 2)
    j = np.clip(j, 0, len(Y) - 2)
    t = np.clip(z[..., 0] - i, 0, 1)
    h = np.clip(z[..., 1] - j, 0, 1)

    def sample(A):
        return (1 - t) * ((1 - h) * A[i, j] + h * A[i, j + 1]) + t * (
            (1 - h) * A[i + 1, j] + h * A[i + 1, j + 1]
        )

    surface = sample(H)
    # Numerical height chart is valid up to the body silhouette; beyond it there is no surface.
    valid = (
        (surface > 0.27)
        & (bases[..., 0] < 0.74)
        & (bases[..., 0] > -0.74)
        & (bases[..., 1] < 0.82)
    )
    F = gridf(S, T)
    F = F[np.all(valid.ravel()[F], axis=1)]
    patch = mesh("Elastic skin", np.stack((u, v, surface), -1).reshape(-1, 3), F, cream)
    groups.append(patch)
    face = mesh("Section", np.zeros((S * L, 3)), gridf(S, L)[:, ::-1], depth)
    groups.append(face)
    face.visible_shadow = False
    face.visible_diffuse = False
    face.visible_glossy = False
    ids = np.where(valid[:, 0])[0]
    xs = xx[ids]
    zs = surface[ids, 0]
    ww = []
    for left in np.arange(-0.727, 0.742, 0.031):
        if left + 0.018 > xs[-1] or left < xs[0]:
            continue
        xm = np.linspace(left, left + 0.018, 5)
        ww.append(elevate(xm, np.interp(xm, xs, zs), 0.714))
    guide = profile("Rest profile", ww, 0.00255, linecolor)
    groups.append(guide)
    edge = profile("Cut edge", [elevate(xs, zs, 0.68)], 0.0028, border)
    groups.append(edge)
    marker = pin("Tracking ring", linecolor, 0.0148)
    inner = pin("Reference point", gold, 0.0105)
    groups.extend([marker, inner])
    ticks = profile(
        "Local displacement",
        [elevate(np.array([0.0, 0.0]), np.array([z0, z0 - 0.01]), 0.724)],
        0.0035,
        linecolor,
    )
    track = profile(
        "Measurement",
        [elevate(np.array([0.0, 0.0]), np.array([z0, z0 - 0.01]), 0.74)],
        0.00195,
        gold,
    )
    groups.extend([ticks, track])

    for sub in range(start, end):
        k = sub - idx0
        verts_now = (verts @ mats[k] + poses[k] - np.r_[datum, 0]) @ R
        move(bun, verts_now)
        disp = sample(D[k])
        now = surface + disp
        move(patch, np.stack((u, v, now), -1).reshape(-1, 3))
        delta = np.clip((-disp - 0.014) / 0.103, 0, 1)
        amount = delta**1.14
        tissue = np.array([1.0, 0.824, 0.433])
        compression = np.array([1.0, 0.061, 0.026])
        fill_col(
            patch, (1 - amount[..., None]) * tissue + amount[..., None] * compression
        )
        height = now[:, 0].copy()
        height[~valid[:, 0]] = 0.17
        layers = np.linspace(0, 0.51, L)
        zz = height[:, None] - layers[None, :]
        coords = np.stack(
            (
                np.broadcast_to(xx[:, None], zz.shape),
                np.full_like(zz, -0.652),
                zz + 0.652 * math.tan(elev),
            ),
            -1,
        )
        move(face, coords)
        # Displacement drives both the color and the true section profile.
        t1 = np.clip(np.exp(-layers * 8)[None, :, None], 0, 1)
        red = (amount[:, 0] ** 1.25)[:, None, None]
        fill_col(
            face,
            (
                np.array([1.0, 0.56, 0.112]) * (1.0 - red)
                + np.array([1.0, 0.055, 0.019]) * red
            )
            * t1
            + np.array([0.34, 0.132, 0.019]) * (1 - t1),
        )
        pts = elevate(xs, height[ids], 0.68)
        edge.data.splines[0].points.foreach_set(
            "co", np.c_[pts, np.ones(len(pts))].astype(np.float32).ravel()
        )
        edge.data.update_tag()
        for ob, off in [(ticks, 0.724), (track, 0.74)]:
            ruler = elevate(np.zeros(2), np.array([z0, height[S // 2]]), off)
            ob.data.splines[0].points.foreach_set(
                "co", np.c_[ruler, np.ones(2)].astype(np.float32).ravel()
            )
            ob.data.update_tag()
        for ob, off in [(marker, 0.762), (inner, 0.782)]:
            ob.location = (0, -off, height[S // 2] + off * math.tan(elev))
        scene.render.filepath = str(root / (stem + f"{sub:04d}.png"))
        bpy.ops.render.render(write_still=True)

        print("Rendered mechanical step", sub, flush=True)
    for ob in groups:
        bpy.data.objects.remove(ob, do_unlink=True)


section(14, start, end, "shot_")
