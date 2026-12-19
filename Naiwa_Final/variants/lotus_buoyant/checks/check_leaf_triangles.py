"""Test exact closed toy triangles against all moving lotus blade triangles at recorded frames (Blender)."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse,hashlib,json,sys
import numpy as np
from mathutils.bvhtree import BVHTree
HERE=Path(__file__).resolve().parents[1]
from dynamics.bunny_contact import matrix


def check(track,plant,out):
    with np.load(track) as toy,np.load(plant) as leaf,np.load(HERE/'cache/scan_closed.npz') as scan:
        xyz=toy['bunny_pos'];quat=toy['bunny_quat'];r=toy['bunny_radius'];visible=toy['bunny_visible']
        v=leaf['vertices'];tri=leaf['faces'];points=scan['vertices'];shell=scan['faces'];clock=toy['time']
        if not (len(xyz)==len(quat)==len(visible)==len(clock)==len(v)) or not np.allclose(clock,leaf['time'],atol=1e-7,rtol=0):
            raise ValueError("Leaf and rabbit timestamps do not match")
    tree=BVHTree.FromPolygons(points.tolist(),shell.tolist(),all_triangles=True)
    lo=points[shell].reshape(-1,3).min(0)
    hi=points[shell].reshape(-1,3).max(0)
    result=[];probes=0
    for i,blade in enumerate(v):
        low=blade.min(0);high=blade.max(0)
        for j in np.flatnonzero(visible[i]):
            if np.any(xyz[i,j]<low-.45) or np.any(xyz[i,j]>high+.45):continue
            p=(blade-xyz[i,j])@matrix(quat[i,j])/r[j]
            t=p[tri]
            keep=np.flatnonzero(np.all(t.min(1)<=hi,axis=1)&np.all(t.max(1)>=lo,axis=1))
            if not len(keep):continue
            ids,f=np.unique(tri[keep],return_inverse=True)
            other=BVHTree.FromPolygons(p[ids].tolist(),f.reshape(-1,3).tolist(),all_triangles=True)
            pairs=tree.overlap(other);probes+=1
            if pairs:
                crossed=keep[[index for _,index in pairs]]
                norms=np.cross(t[crossed,1]-t[crossed,0],t[crossed,2]-t[crossed,0])
                axis=np.mean(norms/np.linalg.norm(norms,axis=1)[:,None],axis=0)
                axis/=np.linalg.norm(axis)
                def separated(shift):
                    q=p-axis*(shift/r[j]);qt=q[tri]
                    retain=np.flatnonzero(np.all(qt.min(1)<=hi,axis=1)&np.all(qt.max(1)>=lo,axis=1))
                    if not len(retain):return True
                    verts,polys=np.unique(tri[retain],return_inverse=True)
                    test=BVHTree.FromPolygons(q[verts].tolist(),polys.reshape(-1,3).tolist(),all_triangles=True)
                    return not tree.overlap(test)
                a=0.;b=.00001
                while b<.04 and not separated(b):b*=2
                if not separated(b):b=None
                else:
                    for _ in range(10):
                        mid=(a+b)/2
                        if separated(mid):b=mid
                        else:a=mid
                result.append(dict(frame=i,time_s=float(clock[i]),bunny=int(j+1),pairs=len(pairs),
                                   separating_translation_upper_bound_m=b))
    data=dict(source_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),leaf_sha256=hashlib.sha256(plant.read_bytes()).hexdigest(),
              exact_bvh_queries=probes,recorded_frames=len(clock),intersections=result,passed=not result,
              sample_rate_hz=float(1/np.median(np.diff(clock))),
              method='Closed Stanford triangles against moving physical leaf triangles. Triangle BVH after conservative bounding boxes.')
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(data,indent=2),encoding='utf8')
    print(probes,'query poses;',len(result),'intersections;',result[:3])
    if result:
        raise ValueError(f'Rabbit and physical blade triangles crossed. See {out}.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--leaf',type=Path,default=HERE/'cache/lotus.npz');p.add_argument('--output',type=Path,default=HERE/'results/leaf_triangles.json')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []);check(a.source,a.leaf,a.output)
