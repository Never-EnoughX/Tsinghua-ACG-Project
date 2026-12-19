"""Restrict reconstructed water to the outside of the entry OBJ in material coordinates.

Blender background Python. This step changes neither the marker trajectories nor
the body pose. Inspect all near-body water vertices, unique edge midpoints and
triangle centroids. Move only a small smooth neighbourhood of a proven intrusion.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import json
import tempfile

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

HERE=Path(__file__).resolve().parents[1]
from geometry.refine_water_contact import inside_actual,load_topology,outside_nearby,rotation
from film.lotus_frame_inputs import sha

LIMIT=.0059


def probes(v,tri,lo,hi):
    def nearby(p):
        return np.all((p>=lo)&(p<=hi),axis=1)
    ids=np.flatnonzero(nearby(v))
    yield 'vertices', v[ids],ids[:,None]
    xyz=v[tri]
    # Include triangles straddling the box even if all corners are outside.
    hit=np.all((xyz.max(1)>=lo)&(xyz.min(1)<=hi),axis=1)
    f=tri[hit].astype(np.int64)
    if not len(f):return
    c=xyz[hit].mean(1)
    mask=nearby(c)
    yield 'centroids',c[mask],f[mask]
    end=np.roll(f,1,axis=1)
    edges=np.unique(np.minimum(f,end)*len(v)+np.maximum(f,end))
    a,b=divmod(edges,len(v))
    m=.5*(v[a]+v[b])
    mask=nearby(m)
    yield 'edge_midpoints',m[mask],np.column_stack((a[mask],b[mask]))


def scan(tree,v,f,lo,hi,counts):
    deepest=0.
    violations=[]
    for kind,points,index in probes(v,f,lo,hi):
        counts[kind]+=len(points)
        for j,x in enumerate(points):
            p=Vector(x)
            hit,n,_,d=tree.find_nearest(p)
            if d<=max(.00005,min(LIMIT,deepest)) or (p-hit).dot(n)>=0 or not inside_actual(tree,p):
                continue
            deepest=max(deepest,float(d))
            if d>LIMIT:violations.append((float(d),kind,x,index[j],hit,n))
    return deepest,violations


def orientation(v,new,f,moved):
    changed=f[moved[f].any(axis=1)]
    def normals(a):
        t=a[changed].astype(float)
        return np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    before,after=normals(v),normals(new)
    area2=(before*before).sum(1)
    good=area2>1e-26
    if not good.any():return 0.
    return float(((before[good]*after[good]).sum(1)/area2[good]).min())


def refine(v,f,tree,r,pos,lo,hi,shared):
    original=v.copy()
    local=(v-pos)@r
    stats=Counter()
    total=Counter()
    min_ratio=1.
    for step in range(25):
        counts=Counter()
        deepest,fail=scan(tree,local,f,lo,hi,counts)
        if not step:
            total=counts
            peak=deepest
        if not fail:break
        d,kind,x,ids,hit,n=max(fail,key=lambda t:t[0])
        stats[kind]+=1
        # Compact C1 falloff. On a short face or edge all participating points
        # move nearly together. Widen the footprint if a sliver would flip.
        offset=np.asarray(outside_nearby(tree,Vector(x),hit,n))-x
        base=max(.018,np.linalg.norm(offset)*3.,np.linalg.norm(local[ids]-x,axis=1).max()*2.5)
        norm2=((local-x)**2).sum(1)
        # A clipped sliver may be too thin for a full translation even with
        # a wide footprint. Backtrack the step and remeasure the depth after
        # rounding to the actual mesh dtype. Never accept a reversed normal.
        attempts=((scale,fraction) for fraction in (1.,.5,.25,.125,.0625,.03125)
                  for scale in (1.,1.5,2.,3.))
        for scale,fraction in attempts:
            w=np.maximum(1.-norm2/(base*scale)**2,0.)**2
            w/=w[ids].mean()
            proposal=(v+w[:,None]*((fraction*offset)@r.T)).astype(v.dtype)
            moved=(original!=proposal).any(1)
            if moved[shared].any():raise ValueError('Contact correction reached glass')
            ratio=orientation(original,proposal,f,moved)
            if ratio>.1:
                min_ratio=min(min_ratio,ratio)
                v=proposal
                local=(v-pos)@r
                break
        else:raise ValueError(f'No orientation-preserving displacement at {x}')
    else:raise ValueError('Surface iterations did not converge')
    shift=np.linalg.norm(v.astype(float)-original,axis=1)
    return v,dict(tested=dict(total),projections=dict(stats),moved=int((shift>0).sum()),
                  max_shift_m=float(shift.max()),min_area_projection=min_ratio,
                  initial_peak_m=peak,final_peak_m=deepest)


def main(folder,output,report,first,last):
    rest,_,faces=load_topology()
    tree=BVHTree.FromPolygons(rest.tolist(),faces,epsilon=0.)
    lo,hi=rest.min(0)-.002,rest.max(0)+.002
    pose=folder/'body_coupled.npz'
    with np.load(pose) as z:pos,q=z['position'],z['quaternion']
    if not (len(pos)==len(q)==145 and 0<=first<=last<len(pos)):raise ValueError('Invalid physical range')
    output.mkdir(exist_ok=True,parents=True)
    changes={}
    counts=Counter()
    peak=before=0.
    for i in range(first,last+1):
        file=folder/f'F{i:04d}.npz'
        with np.load(file) as z:
            link=z['wall_top_index']
            try:
                v,row=refine(z['vertices'],z['faces'],tree,rotation(q[i]),pos[i],lo,hi,link[link>=0])
            except ValueError as exc:
                raise ValueError(f'{file.name} contact correction failed: {exc}') from exc
            if row['moved']:
                if i in (0,144):raise ValueError('Rebuild the shared endpoint independently')
                data=dict(z)
                data['vertices']=v
        counts.update(row['tested'])
        peak=max(peak,row['final_peak_m'])
        before=max(before,row['initial_peak_m'])
        if row['moved']:
            record=dict(**row,old_sha256=sha(file))
            target=output/file.name
            with tempfile.NamedTemporaryFile(dir=output,suffix='.incoming',delete=False) as f:
                tmp=Path(f.name)
                np.savez_compressed(f,**data)
            try:
                if sha(file)!=record['old_sha256']:raise RuntimeError('Concurrent optical writer')
                tmp.replace(target)
            finally:tmp.unlink(missing_ok=True)
            record['new_sha256']=sha(target)
            changes[file.name]=record
            print('refined',i,row,flush=True)
        if i%8==0:print('checked',i,counts,'peak',peak,flush=True)
    result=dict(first=first,last=last,passed=peak<=LIMIT,limit_m=LIMIT,pose_sha256=sha(pose),
                tested=dict(counts),before_peak_m=before,after_peak_m=peak,changes=changes,
                scope='Full entry OBJ bounds. Nearest triangle normal and oriented three-ray sign. Water vertices, edge midpoints and face centroids before and after local surface projection. No rigid pose, particle, topology or glass contact edits.')
    report.parent.mkdir(exist_ok=True,parents=True)
    report.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('verified',counts,'before',before,'after',peak,list(changes),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=HERE/'cache/entry_water')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--report',type=Path,default=HERE/'results/entry_surface_refinement.json')
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--last',type=int,default=144)
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    main(a.cache,a.output or a.cache,a.report,a.first,a.last)
