"""Validate tri/corner/UV identity before sending any physical vertex to Blender."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json

import numpy as np
from dynamics.lotus_geometry import topology


def inspect(archive,reference):
    rest,faces,r,a=topology()
    physical=archive['faces'] if 'faces' in archive else archive['leaf_triangles']
    if not np.array_equal(physical,faces) or not np.array_equal(physical,reference['leaf_triangles']):
        raise ValueError('Lotus triangle, order or winding differs from the material topology')
    same={'leaf_material_r':r,'leaf_material_theta':a,'leaf_rest_vertices':rest}
    for key,value in same.items():
        if key in archive and (archive[key].shape!=value.shape or not np.allclose(archive[key],value,rtol=0,atol=2.e-6)):
            raise ValueError(f'{key} has been reindexed relative to the optical atlas')
    if not (np.allclose(reference['r'],r,rtol=0,atol=1e-7) and
            np.allclose(reference['theta'],a,rtol=0,atol=1e-6) and np.allclose(reference['leaf_rest'],rest,rtol=0,atol=2e-6)):
        raise ValueError('Leaf rest geometry, UV map and the reference topology do not agree')
    v=archive['vertices'] if 'vertices' in archive else archive['leaf_vertices']
    if v.ndim!=3 or v.shape[1:]!=rest.shape or not np.isfinite(v).all():raise ValueError('Incomplete dynamic leaf')
    # These aggregate checks prevent a reordered same-size position buffer
    # from forming spikes despite a superficially correct face-index buffer.
    ref=reference['leaf_vertices']
    t0=ref[faces];norm0=np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0])
    min_area=np.inf;max_edge=0.;samples=[]
    edge_ref=np.linalg.norm(t0[:,1]-t0[:,0],axis=1)
    for i in range(len(v)):
        tri=v[i,faces];edges=tri[:,1]-tri[:,0]
        ar=np.linalg.norm(np.cross(edges,tri[:,2]-tri[:,0]),axis=1)/np.linalg.norm(norm0,axis=1)
        edge_stretch=np.linalg.norm(edges,axis=1)/edge_ref
        min_area=min(min_area,float(ar.min()));max_edge=max(max_edge,float(edge_stretch.max()))
        if i in (0,10,20,29,len(v)-1):samples.append(dict(frame=i,min_area_ratio=float(ar.min()),max_edge_ratio=float(edge_stretch.max())))
    if min_area<.12 or max_edge>3.25:raise ValueError(f'Invalid leaf elements: min area ratio {min_area}, max edge stretch {max_edge}')
    digest=hashlib.sha256(np.ascontiguousarray(faces,'<i4').tobytes()+np.ascontiguousarray(np.c_[r,a],'<f8').tobytes()).hexdigest()
    return dict(vertices=len(rest),faces=len(faces),frames=len(v),face_and_uv_sha256=digest,minimum_area_ratio=min_area,
                maximum_first_edge_ratio=max_edge,samples=samples)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();here=Path(__file__).resolve().parents[1]
    with np.load(a.source) as z, np.load(here/'cache/lotus_reference.npz') as reference:result=inspect(z,reference)
    if a.output:a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
