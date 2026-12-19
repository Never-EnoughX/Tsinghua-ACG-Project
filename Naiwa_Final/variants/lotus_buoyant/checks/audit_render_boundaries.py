"""Check displayed liquid against the original OBJ independently of the simulation SDF.

Run in Blender's background Python. The main liquid mesh, droplet extents,
walls, floor and corners are measured in the coordinates used by the renderer.
"""
from pathlib import Path

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


HERE = Path(__file__).resolve().parents[1]
DIRECTIONS = [Vector(v).normalized() for v in ((.91,.32,.19),(-.22,.96,.35),(.18,-.28,.98))]
REGIONS = ('legs_feet','head','side_limbs','torso_belly')


def read_obj(path):
    points, faces = [], []
    for line in path.read_text(encoding='utf8').splitlines():
        if line.startswith('v '):
            x, y, z = (float(n) for n in line.split()[1:4])
            points.append((x, y-1.585, z))
        elif line.startswith('f '):
            faces.append(tuple(int(n.split('/')[0])-1 for n in line.split()[1:]))
    return np.asarray(points), BVHTree.FromPolygons(points, faces, epsilon=0.)


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(w*y+x*z)],
                     [2*(w*z+x*y), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def inside_actual(bvh, point):
    # Each ray sums oriented intersections. Overlapping modeled components
    # are solid even when they contain an even number of intersections.
    votes = 0
    for d in DIRECTIONS:
        start = Vector(point)
        winding = 0
        for _ in range(40):
            p, normal, face, _ = bvh.ray_cast(start, d, 8.)
            if face is None:
                break
            cos = normal.dot(d)
            if abs(cos) > 1e-5:
                winding += 1 if cos > 0 else -1
            start = p + d*0.000015
        votes += winding != 0
    return votes >= 2


def region_index(v):
    return np.select((v[:,1] < -.68, v[:,1] > .72, np.abs(v[:,0]) > .58), (0,1,2), default=3)


def check_near_skin(bvh, pts, store, budget, tol, sample_time, kind):
    regions = region_index(pts)
    for i, name in enumerate(REGIONS):
        local = pts[regions == i]
        if len(local) > budget:
            local = local[np.linspace(0,len(local)-1,budget,dtype=int)]
        counters = store[name]
        counters['probes'] += len(local)
        for p in local:
            v = Vector(p)
            surface, normal, _, dist = bvh.find_nearest(v)
            if dist < .015:
                counters['within_0.015_of_skin'] += 1
            # The exact nearest rendered triangle gives depth; three oblique
            # oriented rays confirm the sign for possible interior points.
            if dist <= .00005 or (v-surface).dot(normal) >= 0 or not inside_actual(bvh, p):
                continue
            if dist > counters['max_confirmed_depth']:
                counters['max_confirmed_depth'] = float(dist)
                counters['deepest_probe'] = dict(time=float(sample_time),kind=kind,local_position=p.tolist())
            counters['inside_beyond_tolerance'] += dist > tol


def droplet_probes(centers, axes, long, short):
    # Exact extrema of the ellipsoid in the six world-axis directions and
    # the two elongated tips, which may be oblique to all three axes.
    points = [centers]
    for direction in np.eye(3):
        projected = (axes @ direction)[:, None]
        numerator = short[:, None]**2*direction + (long**2-short**2)[:, None]*projected*axes
        offsets = numerator / np.sqrt(short[:, None]**2 + (long**2-short**2)[:, None]*projected**2)
        points.extend((centers+offsets, centers-offsets))
    points.extend((centers+long[:, None]*axes, centers-long[:, None]*axes))
    return np.concatenate(points)
