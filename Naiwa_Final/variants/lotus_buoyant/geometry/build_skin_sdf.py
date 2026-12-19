"""Bake signed distances from the original Naiwa surface with Blender's BVH.

Run blender -b --factory-startup --python-exit-code 1 --python geometry/build_skin_sdf.py.
The integer SDF indices run in X,Y,Z order. Negative distances mean solid.
"""

import hashlib
import json
from pathlib import Path
import time

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


HERE = Path(__file__).resolve().parents[1]


def read_skin(path):
    vertices, faces = [], []
    with path.open(encoding="utf8") as file:
        for line in file:
            if line.startswith("v "):
                x, h, z = map(float, line.split()[1:4])
                vertices.append((x, h - 1.585, z))
            elif line.startswith("f "):
                faces.append(tuple(int(t.split("/")[0]) - 1 for t in line.split()[1:]))
    return np.asarray(vertices), faces


def vertex_areas(vertices, faces):
    tri = np.asarray(
        [(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]
    )
    p = vertices[tri]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    weight = np.bincount(
        tri.ravel(), weights=np.repeat(area / 3, 3), minlength=len(vertices)
    )
    return weight


def bake(dx=0.024):
    out = HERE / "cache/geometry"
    out.mkdir(parents=True, exist_ok=True)
    source = HERE.parents[1] / "assets/naiwa/Naiwa.obj"
    vertices, faces = read_skin(source)
    trees = BVHTree.FromPolygons(
        vertices.tolist(), faces, all_triangles=False, epsilon=0.0
    )
    low = np.floor(vertices.min(axis=0) / dx - 6) * dx
    high = np.ceil(vertices.max(axis=0) / dx + 6) * dx
    shape = np.rint((high - low) / dx).astype(int) + 1
    # Slightly decorrelate ray lines from OBJ pole/seam coordinates. Stored
    # origin includes the offset, so every later trilinear lookup aligns.
    low += dx * np.array([0.017, 0.009, 0.014])
    axes = [a + np.arange(n) * dx for a, n in zip(low, shape)]
    sd = np.empty(shape, np.float32)
    z = axes[2]
    odd = 0
    n_hits = 0
    repaired = 0
    vz = Vector((0, 0, 1))
    started = time.perf_counter()
    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            hits = []
            weights = []
            start = z[0] - dx
            while start <= z[-1] and len(hits) < 80:
                point, normal, index, distance = trees.ray_cast(
                    (x, y, start), vz, z[-1] + dx - start
                )
                if index is None:
                    break
                zh = float(point.z)
                if abs(normal.z) > 1.0e-6:
                    hits.append(zh)
                    weights.append(1 if normal.z < 0 else -1)
                start = zh + max(1.0e-5, dx * 0.0008)
            n_hits += len(hits)
            if hits:
                winding = np.r_[0, np.cumsum(weights)]
                inside = winding[np.searchsorted(hits, z)] != 0
                if winding[-1] != 0:
                    # A grazing/open polygon can unbalance a column. Classify
                    # that rare column using parity on a transverse ray per node.
                    odd += 1
                    inside = np.zeros(len(z), bool)
                    for k, zk in enumerate(z):
                        begin = low[0] - dx
                        direction = Vector((1, 0, 0))
                        count = 0
                        while begin < x:
                            hit, n, idx, _ = trees.ray_cast(
                                (begin, y, zk), direction, x - begin
                            )
                            if idx is None:
                                break
                            if abs(n.x) > 1.0e-6:
                                count += 1 if n.x < 0 else -1
                            begin = hit.x + max(1.0e-5, dx * 0.0008)
                        inside[k] = count != 0
                    repaired += 1
            else:
                inside = np.zeros(len(z), bool)
            distances = np.array([trees.find_nearest((x, y, zk))[3] for zk in z])
            sd[i, j] = np.where(inside, -distances, distances)
        if i % 20 == 0:
            print(
                "SDF X row",
                i,
                "/",
                len(axes[0]),
                "seconds",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    part = out / "skin_sdf.partial"
    with part.open("wb") as f:
        np.savez_compressed(f, sdf=sd, origin=low, spacing=np.asarray(dx))
    part.replace(out / "skin_sdf.npz")
    areas = vertex_areas(vertices, faces)
    np.savez_compressed(
        out / "skin_surface.npz",
        points=vertices.astype(np.float32),
        area=areas.astype(np.float32),
    )
    meta = {
        "source": str(source.name),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "shape": shape.tolist(),
        "spacing": dx,
        "vertices": len(vertices),
        "polygons": len(faces),
        "surface_area": float(areas.sum()),
        "volume_grid": float(np.count_nonzero(sd < 0) * dx**3),
        "low_y_leg_voxels": int(np.count_nonzero(sd[:, axes[1] < -0.70, :] < 0)),
        "surface_ray_intersections": n_hits,
        "columns_with_secondary_x_winding": repaired,
        "method": "Exact nearest distance to original surface via triangle BVH; oriented ray crossings for sign with a transverse check on ambiguous columns; trilinear query grid in belly-up local XYZ.",
    }
    (out / "geometry.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    bake()
