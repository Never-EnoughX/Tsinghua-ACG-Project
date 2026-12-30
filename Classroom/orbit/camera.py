"""Recover the frame-zero scene, generate 181 calibrated views and render 13 lighting keys."""

import hashlib
import json
from pathlib import Path
import math
import sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
args = sys.argv[sys.argv.index("--") + 1 :]
out = Path(args[0]).resolve()
cpu = args[1] == "cpu"
width, samples = 1152, 7
here = Path(__file__).resolve().parent
L = here.parents[1] / "Naiwa_Final/variants/lotus_buoyant"
out.mkdir(exist_ok=True, parents=True)
save = out / "keys"
save.mkdir(exist_ok=True)
water = here / "entry_surface.npz"
release = L / "showcase/pressure_results"
manifest = json.loads(
    (release / "results/showcase_inputs/entry.json").read_text(encoding="utf8")
)
if (
    hashlib.sha256(water.read_bytes()).hexdigest()
    != manifest["frame_0000.png"]["water_sha256"]
):
    raise ValueError("The surface does not belong to frame zero of the pressure run.")
# Blender starts outside the repository. Load the same scene modules as the main film.
sys.path.insert(0, str(L))
from rendering import render_lotus as r  # noqa: E402
from rendering.render_lotus import base  # noqa: E402
from rendering.showcase_camera import camera_pose  # noqa: E402

C = L / "showcase/pressure_results/cache/entry_water"
samp0 = np.load(C / "body_coupled.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
r.configure(s, width, samples, cpu)
mats = r.optics(s, True)
r.illuminate(s, base, width)
s.render.resolution_y = width * 9 // 16
s.cycles.adaptive_min_samples = min(4, samples)
s.cycles.adaptive_threshold = 0.054
s.cycles.denoiser = "OPENIMAGEDENOISE"
s.cycles.denoising_use_gpu = False
s.cycles.denoising_prefilter = "ACCURATE"
s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
s.cycles.volume_bounces = 1
s.cycles.use_animated_seed = False
s.cycles.use_adaptive_sampling = True
s.cycles.use_light_tree = True
s.cycles.sample_clamp_indirect = 2.5
s.cycles.sample_clamp_direct = 8

s.cycles.max_bounces = 12
s.cycles.transmission_bounces = 12
s.cycles.glossy_bounces = 5
s.cycles.seed = 618
s.render.image_settings.color_depth = "8"
s.render.image_settings.compression = 17
s.render.film_transparent = False
s.render.use_persistent_data = True
s.render.threads = 10 if cpu else 6
frog = base.actor()
frog.location = samp0["position"][0]
frog.rotation_quaternion = samp0["quaternion"][0]
leaf = np.load(C / "lotus.npz")
plant = r.Plant(
    base, leaf["leaf_vertices"][0], leaf["leaf_triangles"], leaf["leaf_stem"][0]
)
g = np.load(C / "water_gauges.npz")
with np.load(water) as surf:
    r.optical_water(r.vessel, surf, (g["x"], g["y"]), g["height"][0], mats, r.BOTTOM)
bpy.context.view_layer.update()
M = frog.matrix_world.copy()


def W(x, y, z):
    return M @ Vector((x, y, z))


camera = base.camera("End orbit • one continuous take", *camera_pose())
s.camera = camera
camera.data.sensor_fit = "HORIZONTAL"
camera.data.sensor_width = 36.0


# The subject stays at frame zero. Refine eye highlights and the close-up surface.
def panel(name, x, y, z, e, w, h, sw):
    base.area(name, W(x, y, z), W(0, 1.35, 0.36), e, w, h, sw)
    o = bpy.data.objects[name]
    o.visible_glossy = True
    return o


main = panel("Eye light", -0.89, 2.2, 2.35, 48, 0.56, 0.56, "FFF9ED")
main.data.shape = "DISK"
fill = panel("Eye fill", 1.1, 1.2, 2.2, 20, 0.41, 0.81, "DDF9FF")
fill.visible_glossy = False
top = panel("Edge of crown", -0.65, 3.1, -0.85, 108, 1.65, 0.42, "FFFDE3")
for ma in bpy.data.materials:
    if ma.name.startswith("Naiwa_Eye"):
        for bs in ma.node_tree.nodes:
            if bs.type == "BSDF_PRINCIPLED":
                bs.inputs["Coat Weight"].default_value = 0.34
                bs.inputs["Coat Roughness"].default_value = 0.092
for obj in frog.children:
    if "Eye" in obj.name:
        mod = obj.modifiers.new("Smooth optical surface", "SUBSURF")
        mod.levels = mod.render_levels = 2


# Eye catchlights are two real, off-axis sources because the pupils point apart.
def catch(tag, x, y, z):
    card = panel(tag, x, y, z, 0.21, 0.052, 0.052, "FFFEF9")
    card.data.shape = "DISK"
    return card


cardL = catch("Catch L", -1.715, 1.148, 0.972)
cardR = catch("Catch R", 1.685, 1.148, 1.032)
for o in frog.children:
    if o.name in ["Naiwa_Mouth_Closed"]:
        mod = o.modifiers.new("Close-up surface continuity", "SUBSURF")
        mod.levels = mod.render_levels = 1
for ma in bpy.data.materials:
    if "Pupil" in ma.name:
        for b in ma.node_tree.nodes:
            if b.type == "BSDF_PRINCIPLED":
                b.inputs["Coat Roughness"].default_value = 0.047
                b.inputs["Coat Weight"].default_value = 0.41
# Derive the full projection of the first stance from the original square camera.
# The film extended a 2880px image horizontally to 3840 and cropped y=84..2243.
eye0, target, _ = camera_pose()
S0 = Vector(eye0)
q = (Vector(target) - S0).to_track_quat("-Z", "Y").to_matrix()
basis = M.to_3x3().normalized()
R0 = basis.transposed() @ q
yaw0 = math.atan2(R0[1][0], R0[0][0])
tilt0 = math.atan2(R0[2][1], R0[2][2])
bank0 = -math.asin(R0[2][0])
anchor = W(0, 1.348, 0.398)
lens0 = manifest["frame_0000.png"]["lens"] * 0.75
shift0 = (1440 - 84 - 1080) / 3840
d0 = (S0 - anchor).dot(q.col[2])
u0 = 0.5 - (S0 - anchor).dot(q.col[0]) * lens0 / 36 / d0
v0 = 0.5 + 16 / 9 * (shift0 + (S0 - anchor).dot(q.col[1]) * lens0 / 36 / d0)
print(
    "Projection:",
    [math.degrees(m) for m in [yaw0, tilt0, bank0]],
    "eyes",
    u0,
    v0,
    "depth",
    d0,
    flush=True,
)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def travel(t):
    # Cosine speed ramps at each end, cruise through the middle.
    a = 0.19
    if t < a:
        return 0.5 * (t - a / math.pi * math.sin(math.pi * t / a)) / (1 - a)
    if t > 1 - a:
        return 1 - travel(1 - t)
    return (t - a * 0.5) / (1 - a)


def pose(frame):
    t = frame / 180.0
    p = travel(t)
    h = mix(yaw0, 0.0, p)
    c = mix(tilt0, -math.radians(10.7), ease((p - 0.20) / 0.80))
    b = bank0 * (1 - ease(p / 0.70))
    R = (
        basis
        @ Matrix.Rotation(h, 3, "Z")
        @ Matrix.Rotation(b, 3, "Y")
        @ Matrix.Rotation(c, 3, "X")
    )
    f = mix(lens0, 95.0, ease((p - 0.38) / 0.62))
    sh = shift0 * (1 - ease(p / 0.58))
    u = mix(u0, 0.50, ease((p - 0.27) / 0.71))
    v = (
        mix(v0, 0.546, ease((p - 0.61) / 0.365))
        + 0.057 * ease(p / 0.145) * (1 - ease((p - 0.145) / 0.21))
        - 0.083 * math.exp(-(((p - 0.60) / 0.145) ** 2))
    )
    spacing = mix(36 * d0 / lens0, 2.06, ease(p))
    d = spacing * f / 36
    E = (
        anchor
        + d * R.col[2]
        + (0.5 - u) * spacing * R.col[0]
        + ((v - 0.5) * 9 / 16 - sh) * spacing * R.col[1]
    )
    if frame == 0 and (E - S0).length >= 0.0003:
        raise ValueError("Initial camera is misaligned")
    camera.matrix_world = R.to_4x4()
    camera.location = E
    camera.data.lens = f
    camera.data.shift_y = sh
    camera.data.dof.use_dof = True
    camera.data.dof.focus_distance = d
    camera.data.dof.aperture_fstop = 1 / (0.004 + 0.59 * ease((p - 0.15) / 0.79))
    camera.data.dof.aperture_blades = 9
    s.view_settings.exposure = mix(-0.69, -0.715, ease(p))
    w = ease(p / 0.82)
    for o, power in ((main, 48), (fill, 20), (top, 108), (cardL, 0.21), (cardR, 0.21)):
        o.data.energy = power * w
    return dict(
        index=frame,
        eye=list(E),
        right=list(R.col[0]),
        up=list(R.col[1]),
        back=list(R.col[2]),
        focal=f,
        shift=sh,
        focus=d,
        aperture=camera.data.dof.aperture_fstop,
        pivot=list(anchor),
        uv=[u, v],
    )


# The first seven object IDs have specific visibility roles in the raster pass.
# Keep those slots stable even if a newer Blender changes its iteration order.
def camera_meshes():
    meshes = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and not o.hide_render and o.visible_camera
    ]
    primary = [
        "Bonded clear vessel, underside and four glass feet",
        "Continuous studio surround outside the clear glass",
        "Belly",
        "Body",
        "Naiwa_Eye_L",
        "Naiwa_Eye_R",
        "Naiwa_Mouth_Closed",
    ]
    by_name = {o.name: o for o in meshes}
    return [by_name[name] for name in primary] + [
        o for o in meshes if o.name not in primary
    ]


s.render.resolution_percentage = 100
deps = bpy.context.evaluated_depsgraph_get()
lines = []
with open(out / "geo.dat", "wb") as file:
    for o in camera_meshes():
        obj = o.evaluated_get(deps)
        me = obj.to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        va = v.reshape(-1, 3)
        q = np.array(obj.matrix_world, dtype=np.float32)
        vv = (va @ q[:3, :3].T + q[:3, 3]).astype(np.float32)
        f = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", f)
        lines.append([o.name, len(vv), len(f) // 3])
        np.array([len(vv), len(f) // 3], dtype=np.int32).tofile(file)
        vv.tofile(file)
        f.tofile(file)
        obj.to_mesh_clear()
(out / "objects.json").write_text(
    json.dumps(lines, ensure_ascii=False), encoding="utf8"
)
MATS = []
track = []
for i in range(181):
    pa = pose(i)
    track.append(pa)
    E = np.asarray(pa["eye"])
    X = np.asarray(pa["right"])
    Y = np.asarray(pa["up"])
    Z = -np.asarray(pa["back"])
    fx = pa["focal"] / 36.0
    u = 0.5
    v = 0.5 + pa["shift"] * 16 / 9
    rows = [fx * X + u * Z, -fx * 16 / 9 * Y + v * Z, Z]
    MATS.append([[*r, -E.dot(r)] for r in rows])
np.asarray(MATS, dtype="f").tofile(out / "mat.dat")
print("captured camera matrices", len(MATS), "meshes", len(lines))

(out / "track.json").write_text(json.dumps(track, indent=1), encoding="utf8")
# Optional explicit pose list for previewing an individual camera.
if len(args) > 2:
    frames = [] if args[2] == "export" else [int(x) for x in args[2:]]
else:
    frames = range(0, 181, 15)
for frame in frames:
    if frame not in range(0, 181, 15):
        raise ValueError("Expected a lighting key in 0, 15, ..., 180.")
    dest = save / f"a{frame:03d}.png"
    s.cycles.samples = 24 if frame == 180 else (12 if frame == 0 else samples)
    s.cycles.adaptive_min_samples = 16 if frame == 180 else (9 if frame == 0 else 4)
    pose(frame)
    s.render.filepath = str(dest)
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
