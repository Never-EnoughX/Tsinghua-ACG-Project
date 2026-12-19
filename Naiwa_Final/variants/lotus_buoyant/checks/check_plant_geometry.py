"""Check the submerged character, plant and glass using their actual triangles."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from mathutils.bvhtree import BVHTree
import numpy as np

HERE=Path(__file__).resolve().parents[1]
from checks.check_glass import rot,triangle_hits,walls
from fluid.tank_bounds import HALF_X, HALF_Y, BOTTOM
from film.lotus_frame_inputs import sha
from checks.check_body_crossings import frog_mesh


def stem_mesh(centers,radii):
    vectors=np.gradient(centers,axis=0)
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    u=np.cross(vectors,[0.,1.,0.]);u/=np.linalg.norm(u,axis=1,keepdims=True)
    v=np.cross(vectors,u)
    ang=np.arange(12)*2*np.pi/12
    p=centers[:,None,:]+radii[:,None,None]*(u[:,None,:]*np.cos(ang)[None,:,None]+v[:,None,:]*np.sin(ang)[None,:,None])
    a=np.arange((len(centers)-1)*12);b=a//12*12+(a+1)%12
    f=np.r_[np.c_[a,b,b+12],np.c_[a,b+12,a+12]]
    return p.reshape(-1,3),f


def check(plant,track,entry,output):
    v,tri,labels,groups,belly_idx=frog_mesh()
    fixed_tree=BVHTree.FromPolygons(v.tolist(),tri[groups!=labels.index('Belly')].tolist(),all_triangles=True)
    belly_tri=np.searchsorted(belly_idx,tri[groups==labels.index('Belly')]).tolist()
    belly0=v[belly_idx]
    rest_tree=BVHTree.FromPolygons(belly0.tolist(),belly_tri,all_triangles=True)
    with np.load(track) as d:
        pos=d['position'];quat=d['quaternion'];clock=d['time']
        deform=d['belly_delta'] if 'belly_delta' in d else None
    with np.load(plant) as d:
        leaf_clock=d['time']
        vertices=d['vertices'] if 'vertices' in d else d['leaf_vertices']
        stems=d[next(k for k in ('stem','leaf_stem','leaf_stem_nodes') if k in d)]
        faces=d['faces'] if 'faces' in d else d['leaf_triangles']
        radius=d['leaf_stem_radius'] if 'leaf_stem_radius' in d else d['stem_radius']
        if np.ndim(radius)>1:radius=radius[0]
    if (len(vertices)!=len(clock) or len(stems)!=len(clock) or len(leaf_clock)!=len(clock)
            or not np.allclose(clock,leaf_clock,rtol=0,atol=1.e-6)
            or not all(np.isfinite(x).all() for x in (pos,quat,vertices,stems,radius))):
        raise ValueError('Plant and body clocks differ or data are missing')
    hits=[]; clearance=np.full(3,np.inf)
    for i,t in enumerate(clock):
        k=i
        a,sth=stem_mesh(stems[k],radius)
        verts=np.vstack((vertices[k],a));tris=np.vstack((faces,sth+len(vertices[k])))
        local=(verts-pos[i])@rot(quat[i])
        tree=BVHTree.FromPolygons(local.tolist(),tris.tolist(),all_triangles=True)
        bh=fixed_tree.overlap(tree)
        if deform is None:soft=rest_tree
        else:soft=BVHTree.FromPolygons((belly0+deform[i]).tolist(),belly_tri,all_triangles=True)
        sh=soft.overlap(tree)
        gh={name:n for name,(lo,hi) in walls().items() if (n:=triangle_hits(verts,tris,lo,hi))}
        if deform is not None:v[belly_idx]=belly0+deform[i]
        posed=v@rot(quat[i]).T+pos[i]
        distances=np.array([HALF_X-abs(posed[:,0]).max(),HALF_Y-abs(posed[:,1]).max(),posed[:,2].min()-BOTTOM])
        if not np.isfinite(distances).all():raise ValueError('Invalid body geometry')
        clearance=np.minimum(clearance,distances)
        body_hits={}
        if distances.min()<=0:
            body_hits={name:n for name,(lo,hi) in walls().items() if (n:=triangle_hits(posed,tri,lo,hi))}
        if bh or sh or gh or body_hits:
            hits.append(dict(frame=i,time=float(t),body=len(bh),belly=len(sh),glass=gh,body_glass=body_hits))
    result=dict(passed=not hits,frames=len(clock),plant=str(plant.name),track=str(track.name),intersections=hits,
                entry=entry,track_sha256=sha(track),plant_sha256=sha(plant),
                minimum_body_plane_clearances_m=dict(zip(('x_walls','y_walls','floor'),clearance.tolist())))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(f'{len(hits)} intersecting poses, first: {hits[:3]}',flush=True)
    if hits:raise ValueError('The plant intersects the frog or tank')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plant',type=Path,required=True)
    p.add_argument('--track',type=Path,required=True);p.add_argument('--entry',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    check(a.plant,a.track,a.entry,a.output)
