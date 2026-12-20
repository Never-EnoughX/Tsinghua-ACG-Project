"""Use Blender BVHs to check the passage past the leaf at every water step.

The leaf starts at its gravity equilibrium. This replay is deliberately limited
to the first second, before any measured water impulse on the plant. The full
sequence is checked separately by check_plant_geometry at camera sample times.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from mathutils.bvhtree import BVHTree

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
from checks.check_body_crossings import frog_mesh
from checks.check_plant_geometry import stem_mesh
from dynamics.body_deep import TankBody, matrix
from dynamics.pressure_body import advance_body, GlassContact


def check(entry):
    with np.load(entry / 'plant_exchange.npz') as exchange, np.load(entry / 'lotus.npz') as leaf:
        blade = leaf['leaf_vertices'][:25]
        stem = leaf['leaf_stem'][:25]
        if (np.any(exchange['hits'][:192]) or np.any(exchange['body_impulse'][:192])
                or np.max(np.abs(blade - blade[0])) > 1.e-8 or np.max(np.abs(stem - stem[0])) > 1.e-8):
            raise ValueError('The plant moved during the first second. A full nodal replay is required.')
        nodes, faces = stem_mesh(stem[0], leaf['leaf_stem_radius'])
        vertices = np.vstack((blade[0], nodes))
        triangles = np.vstack((leaf['leaf_triangles'], faces + len(blade[0]))).tolist()
    with np.load(entry / 'frog_pressure.npz') as ledger:
        impulses = np.vstack((ledger['initial'], ledger['measured'][:191]))
    body = TankBody()
    with np.load(HERE / 'cache/geometry/skin_surface.npz') as hull:
        body.glass = GlassContact(hull['points'])
    with np.load(entry / 'body_coupled.npz') as poses:
        pos, quat = poses['position'], poses['quaternion']
        body.quaternion = quat[0].copy()
        body.velocity = poses['velocity'][0].copy()
        body.center_of_mass = pos[0] + matrix(quat[0]) @ body.local_com
    mesh, indices, *_ = frog_mesh()
    tree = BVHTree.FromPolygons(mesh.tolist(), indices.tolist(), all_triangles=True)
    intersections = []
    error = 0.
    for k in range(193):
        if k:
            advance_body(body, 1/192, impulses[k-1])
        p, q = body.pose()
        if k % 8 == 0:
            error = max(error, np.max(np.abs(p - pos[k//8])), np.max(np.abs(q - quat[k//8])))
        plant = BVHTree.FromPolygons(((vertices-p) @ matrix(q)).tolist(), triangles, all_triangles=True)
        pairs = tree.overlap(plant)
        if pairs:
            intersections.append(dict(step=k, time_s=k/192, pairs=len(pairs)))
    sources = {name: hashlib.sha256((entry / name).read_bytes()).hexdigest()
               for name in ('body_coupled.npz', 'lotus.npz', 'plant_exchange.npz', 'frog_pressure.npz')}
    return dict(passed=bool(not intersections and error < 1.e-7), rate_hz=192, states=193,
                interval_seconds=[0., 1.], max_abs_pose_component_error=float(error),
                intersections=intersections, source_sha256=sources)


if __name__ == '__main__':
    result = check(HERE / 'cache/entry_water')
    target = HERE / 'results/entry_clearance.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    print(result)
    if not result['passed']:
        raise ValueError('Frog/plant intersection or non-reproducible entry')
