"""Bind the detailed Stanford scans to the rendered Naiwa skin in Blender.

The simulation uses contact proxies. This pass preserves its poses and computes
only the world Z translation of each display mesh necessary to clear the
deformed high-resolution skin after its secondary display rotation. Execute
with Blender's Python, e.g. blender -b -P skin_binding.py -- --cache results/scene.npz.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from mathutils.bvhtree import BVHTree


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def mesh_pitch(cache):
    time = cache["time"]
    positions = cache["bunny_pos"]
    v = np.gradient(positions, time, axis=0)
    angle = np.zeros(positions.shape[1])
    speed = np.zeros_like(angle)
    pitch = np.zeros(positions.shape[:2])
    strip = cache["ribbon_pos"][0]
    edge = strip[np.isclose(strip[:, 1], strip[:, 1].min())]
    across = edge[np.argmax(edge[:, 0])] - edge[np.argmin(edge[:, 0])]
    normal = np.cross(across, [0.0, 1.0, 0.0])
    normal *= 1 if normal[2] >= 0 else -1
    support_angle = 0.56 * np.arctan2(normal[0], normal[2])
    supported = cache["bunny_supported"]
    impulse = cache["belly_impulse"]
    for f in range(len(time)):
        dt = 0.0 if f == 0 else time[f] - time[f - 1]
        target = (
            np.clip(0.056 * v[f, :, 0] + 0.018 * v[f, :, 2], -0.18, 0.24) + supported[f] * support_angle
        )
        if f == 0:
            angle[supported[f]] = target[supported[f]]
        speed += (43 * (target - angle) - 8.4 * speed) * dt - 0.31 * impulse[f]
        angle += dt * speed
        pitch[f] = angle
    return pitch


def scan_vertices(path, radius):
    with path.open(encoding="ascii") as f:
        count = None
        for line in f:
            if line.startswith("element vertex "):
                count = int(line.split()[2])
            if line.strip() == "end_header":
                break
        data = np.loadtxt(f, usecols=(0, 1, 2), max_rows=count)
    p = np.column_stack((data[:, 0], -data[:, 2], data[:, 1]))
    p[:, 2] -= p[:, 2].min()
    h = p[:, 2].max()
    sole = p[p[:, 2] < 0.07 * h, :2].mean(axis=0)
    d = p[(p[:, 2] > 0.55 * h) & (p[:, 2] < 0.72 * h), :2].mean(axis=0) - p[
        (p[:, 2] > 0.18 * h) & (p[:, 2] < 0.39 * h), :2
    ].mean(axis=0)
    yaw = -np.pi / 2 - np.arctan2(d[1], d[0])
    p[:, :2] = (p[:, :2] - sole) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    p *= 2.8 * radius / h
    p[:, 2] -= radius
    return p


def load_skin(path):
    parts = {}
    offset = total = 0
    name = None
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.startswith("o "):
                name = line.strip()[2:]
                offset = total
                if name in ("Belly", "Body"):
                    parts[name] = ([], [])
            elif line.startswith("v "):
                total += 1
                if name in parts:
                    x, h, z = map(float, line.split()[1:])
                    parts[name][0].append((x, h - 1.585, z))
            elif line.startswith("f ") and name in parts:
                parts[name][1].append(tuple(int(t.split("/")[0]) - offset - 1 for t in line.split()[1:]))
    return parts


def compute_lifts(cache):
    from build_film import transfer_map
    from rigid import rotation
    from float_body import weights_for

    skin = load_skin(ROOT / "assets/naiwa/Naiwa.obj")
    rest = np.asarray(skin["Belly"][0])
    faces = skin["Belly"][1]
    body_positions, body_faces = skin["Body"]
    body_rest = np.asarray(body_positions)
    body = BVHTree.FromPolygons(body_positions, body_faces)
    body_top = body_rest[:, 2].max()
    del skin
    index, weight = transfer_map(rest, cache["belly_rest"], cache["belly_faces"])
    poses = cache["bunny_pos"]
    depth = cache["torso_z"]
    deformation = cache.get("belly_relative_delta", cache["belly_delta"])
    hull = cache.get("body_node_delta")
    if hull is not None:
        belly_weights = weights_for(rest[:, :2])
        body_weights = weights_for(body_rest[:, :2])
    solved = cache.get("bunny_quat")
    pitches = mesh_pitch(cache) if solved is None else None
    radius = cache["bunny_radius"]
    lift = np.zeros(poses.shape[:2], dtype="f")
    meshes = []
    for j, r in enumerate(radius):
        p = scan_vertices(ROOT / "assets/bunny/bunny.ply", r)
        if solved is None:
            yaw = np.deg2rad((0, -14, 14, -6, 8)[j % 5])
            sn, cs = np.sin(yaw), np.cos(yaw)
            p[:, :2] = p[:, :2] @ np.array([[cs, sn], [-sn, cs]])
        meshes.append(p)
    for frame in range(len(poses)):
        # The distant queue and the arc are outside the soft surface footprint.
        close = np.flatnonzero(
            (abs(poses[frame, :, 0]) < 1.1)
            & (abs(poses[frame, :, 1]) < 1.73)
            & (poses[frame, :, 2] - depth[frame] < 1.1)
            & (poses[frame, :, 2] - depth[frame] > 0.0)
        )
        if not len(close):
            continue
        xyz = rest + (deformation[frame][index] * weight[:, :, None]).sum(axis=1)
        if hull is not None:
            xyz[:, 2] += belly_weights @ hull[frame]
            torso = body_rest.copy()
            torso[:, 2] += body_weights @ hull[frame]
            body = BVHTree.FromPolygons(torso.tolist(), body_faces)
            body_top = torso[:, 2].max()
        tree = BVHTree.FromPolygons(xyz.tolist(), faces)
        top = max(xyz[:, 2].max(), body_top)
        for j in close:
            p = meshes[j].copy()
            if solved is not None:
                p = p @ rotation(solved[frame, j]).T
            else:
                a = pitches[frame, j]
                sn, cs = np.sin(a), np.cos(a)
                p[:, [0, 2]] = p[:, [0, 2]] @ np.array([[cs, -sn], [sn, cs]])
            p += poses[frame, j] - [0.0, 0.0, depth[frame]]
            near = p[p[:, 2] < top + 0.001]
            correction = 0.0
            # Changing display tilt and deformed-face XY coordinates make this
            # a per-frame test. Keep every candidate scan vertex, including
            # the toe tips outside the mechanical contact stencil.
            for x, y, z in near:
                hit, _, _, _ = tree.ray_cast((x, y, 2.0), (0, 0, -1))
                if hit is None:
                    hit, _, _, _ = body.ray_cast((x, y, 2.0), (0, 0, -1))
                if hit is not None:
                    correction = max(correction, hit[2] - z + 0.0005)
            lift[frame, j] = correction
    return lift


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_binding(cache_path, output):
    with np.load(cache_path, allow_pickle=False) as z:
        data = {
            k: z[k]
            for k in (
                "time",
                "bunny_pos",
                "bunny_radius",
                "torso_z",
                "belly_delta",
                "ribbon_pos",
                "bunny_supported",
                "belly_impulse",
                "belly_faces",
                "belly_rest",
            )
        }
        for key in ("bunny_quat", "body_node_delta", "belly_relative_delta"):
            if key in z:
                data[key] = z[key]
    lift = compute_lifts(data)
    np.savez_compressed(output, lift=lift, time=data["time"], cache_sha256=file_hash(cache_path))
    print(
        "Verified all candidate scan vertices. Maximum render-skin lift by bunny:",
        lift.max(axis=0),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "results/scene.npz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    save_binding(args.cache, args.output or args.cache.with_name("skin_binding.npz"))
