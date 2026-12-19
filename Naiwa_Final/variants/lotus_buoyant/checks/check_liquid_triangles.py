"""Inspect water vertices, edge midpoints and face centroids near the moving OBJ."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import json
import numpy as np
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from geometry.refine_entry_contact import scan,load_topology,rotation,sha


def audit(section,start,end,out):
    entry=section=='entry'
    folder=HERE/('cache/entry_water' if entry else 'cache/water')
    pose=folder/'body_coupled.npz' if entry else HERE/'cache/contact.npz'
    hashes=HERE/'results/optical_hashes.json'
    expected=json.loads(hashes.read_text(encoding='utf8'))[folder.name]
    with np.load(pose) as z:
        pos,q=z['position'],z['quaternion']
        if not entry:delta=z['belly_delta']
    rest,ids,faces=load_topology()
    if end is None:end=len(q)-1
    if not 0<=start<=end<len(q):raise ValueError('Invalid frame range')
    vertices=rest.copy()
    counted=Counter()
    rows={}
    for i in range(start,end+1):
        if not entry:vertices[ids]=rest[ids]+delta[i]
        if i==start or not entry:
            tree=BVHTree.FromPolygons(vertices.tolist(),faces,epsilon=0.)
            lo,hi=vertices.min(0)-.002,vertices.max(0)+.002
        mesh=folder/f'F{i:04d}.npz'
        if sha(mesh)!=expected[mesh.name]:raise ValueError(f'Invalid source {mesh}')
        with np.load(mesh) as z:v,f=z['vertices'],z['faces']
        local=(v-pos[i])@rotation(q[i])
        peak,candidates=scan(tree,local,f,lo,hi,counted)
        fail=[(d,kind,p.tolist(),indices.tolist()) for d,kind,p,indices,_,_ in candidates if d>.006]
        rows[i]=dict(depth_m=peak,over=fail)
        if i%20==0 or fail:print(section,i,peak,len(fail),counted,flush=True)
    passed=not any(r['over'] for r in rows.values())
    result=dict(section=section,passed=passed,first=start,last=end,source_sha256=sha(pose),
                maximum_depth_m=max(r['depth_m'] for r in rows.values()),limit_m=.006,tested=dict(counted),
                frame_sha256={name:expected[name] for name in (f'F{i:04d}.npz' for i in rows)},
                samples=rows,scope='All surface vertices, unique edge midpoints and triangle centroids in the current OBJ bounds. Nearest oriented triangle and three-ray sign consensus. Distances below 0.05 mm ignored.')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    if not passed:raise ValueError(f'Failed near-body checks, see {out}')
    print('Checked',section,start,end,counted,result['maximum_depth_m'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--section',choices=['entry','rabbit'],required=True)
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--last',type=int)
    ap.add_argument('--out',type=Path)
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    audit(a.section,a.first,a.last,a.out or HERE/f'results/{a.section}_liquid_triangles.json')
