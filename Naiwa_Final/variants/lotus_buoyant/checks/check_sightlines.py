"""Measure opaque-object occlusion of all five scans from the chosen camera.

Use Blender only as an independent triangle ray tester. Liquid and glass are
transparent and excluded here. Inspect the optically rendered key frames too.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.check_body_crossings import frog_mesh
from checks.check_glass import closed_stanford_mesh,rot
from film.lotus_frame_inputs import sha
from rendering.plant_mesh import leaf_shell,tube
from rendering import showcase_camera
from rendering import detail_camera


def tree(points,faces):
    return BVHTree.FromPolygons(points.tolist(),faces.tolist(),all_triangles=True)


class Object:
    def __init__(self,mesh,eye,center,rotation,scale=1.):
        self.mesh=mesh
        self.local_eye=Vector(rotation.T@(eye-center)/scale)
        self.turn=Matrix(rotation.T.tolist())
        self.scale=scale

    def depth(self,d):
        hit=self.mesh.ray_cast(self.local_eye,self.turn@d)
        return np.inf if hit[0] is None else hit[3]*self.scale


def inspect(cache,out,res=22,view='showcase'):
    if res<8:
        raise ValueError('Use at least eight samples per projected dimension')
    if view not in ('showcase','detail'):
        raise ValueError('Unsupported angle')
    optics=showcase_camera if view=='showcase' else detail_camera
    width,height=(showcase_camera.WIDTH,showcase_camera.HEIGHT) if view=='showcase' else (1920,1080)
    track=cache/'contact.npz'
    plant=cache/'lotus.npz'
    eye,look,lens=optics.camera_pose()
    eye=np.asarray(eye)
    forward=np.subtract(look,eye)
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    focal=width*lens/36.
    with np.load(track) as f:
        states={key:f[key] for key in ['time','position','quaternion','belly_delta','bunny_visible',
                                        'bunny_pos','bunny_quat','bunny_radius','contact_impulse']}
    with np.load(plant) as f:
        if str(f['contact_sha256'])!=sha(track) or not np.allclose(f['time'],states['time'],rtol=0,atol=1.e-7):
            raise ValueError('Blade and body provenance differs')
        verts=f['vertices'];triangles=f['faces'];stem=f['stem'];radius=f['leaf_stem_radius']
        if radius.ndim==2:radius=radius[0]
        loads=f['leaf_normal_impulse']
        schedule=f['substep_time']
    frog,faces,names,groups,belly=frog_mesh()
    soft=groups==names.index('Belly')
    solid_mesh=tree(frog,faces[~soft])
    belly_faces=np.searchsorted(belly,faces[soft])
    scan,scan_tri=closed_stanford_mesh()
    scan_tree=tree(scan,scan_tri)
    rows={j:[] for j in range(5)}
    g=(np.arange(res)+.5)/res
    sample=np.stack(np.meshgrid(g,g),axis=-1).reshape(-1,2)
    for i,t in enumerate(states['time'][:-1]):
        active=np.flatnonzero(states['bunny_visible'][i])
        if not len(active):continue
        center=states['position'][i]
        orientation=rot(states['quaternion'][i])
        head=Object(solid_mesh,eye,center,orientation)
        skin=tree(frog[belly]+states['belly_delta'][i],belly_faces)
        soft_body=Object(skin,eye,center,orientation)
        points,polys=leaf_shell(verts[i],triangles)
        stalk,stalk_tri=tube(stem[i],radius)
        plant_tree=tree(np.vstack((points,stalk)),np.vstack((polys,stalk_tri+len(points))))
        scan_objects={}
        boxes={}
        for j in active:
            pos=states['bunny_pos'][i,j];r=states['bunny_radius'][j];R=rot(states['bunny_quat'][i,j])
            scan_objects[j]=Object(scan_tree,eye,pos,R,r)
            d=scan@R.T*r+pos-eye
            xy=np.column_stack((d@right,d@up))/(d@forward)[:,None]
            boxes[j]=(xy.min(0),xy.max(0))
        ray_origin=Vector(eye)
        for j in active:
            lo,hi=boxes[j]
            overlap=[k for k,(a,b) in boxes.items() if k!=j and np.all(a<=hi) and np.all(b>=lo)]
            sx,sy=(lo+sample*(hi-lo)).T
            direction=forward+sx[:,None]*right+sy[:,None]*up
            direction/=np.linalg.norm(direction,axis=1)[:,None]
            total=blocked_by_leaf=blocked_by_body=blocked_by_toy=0
            for s in direction:
                ray=Vector(s)
                depth=scan_objects[j].depth(ray)
                if not np.isfinite(depth):continue
                total+=1
                limit=depth-1.e-4
                if plant_tree.ray_cast(ray_origin,ray,limit)[0] is not None:
                    blocked_by_leaf+=1
                elif head.depth(ray)<limit or soft_body.depth(ray)<limit:
                    blocked_by_body+=1
                elif any(scan_objects[k].depth(ray)<limit for k in overlap):
                    blocked_by_toy+=1
            if not total:raise ValueError(f'Unsampled silhouette in frame {i} scan {j+1}')
            visible=total-blocked_by_body-blocked_by_leaf-blocked_by_toy
            rows[j].append(dict(frame=i,silhouette=total,visible=visible,ratio=visible/total,
                                blocked_leaf=blocked_by_leaf,blocked_body=blocked_by_body,blocked_toy=blocked_by_toy,
                                box_px=(np.r_[lo,hi]*focal+[width/2,height/2,width/2,height/2]).round(2).tolist()))
        if i%60==0:print('Measured foreground coverage through',i,flush=True)
    review=[]
    for j in rows:
        first_leaf=float(schedule[np.flatnonzero(loads[:,j]>0)[0]])
        belly_i=int(np.flatnonzero(states['contact_impulse'][:,j]>0)[0])
        def row_at(k):
            return min(rows[j],key=lambda row:abs(row['frame']-k))
        review.append(dict(bunny=j+1,release=rows[j][0],first_leaf=row_at(round(first_leaf*24)),
                           first_belly=row_at(belly_i),worst=min(rows[j],key=lambda r:r['ratio']),
                           hidden_frames=[r['frame'] for r in rows[j] if r['visible']==0],
                           final=rows[j][-1]))
    ok=all(all(r[k]['ratio']>=.35 for k in ('release','first_leaf','first_belly')) for r in review)
    boxes=np.array([r['box_px'] for seq in rows.values() for r in seq])
    margin=min(boxes[:,0].min(),boxes[:,1].min(),width-boxes[:,2].max(),height-boxes[:,3].max())
    ok=bool(ok and margin>1 and all(not seq['hidden_frames'] for seq in review))
    result=dict(passed=ok,camera_id=optics.camera_id(),contact_sha256=sha(track),leaf_sha256=sha(plant),
                view=view,dimensions=[width,height],minimum_scan_margin_px=round(float(margin),2),
                grid_per_silhouette=[res,res],views=sum(map(len,rows.values())),
                scope='Direct camera rays. Counts opaque occluders before the visible scan, excluding glass, water and refraction. Pixel boxes use a bottom-left image origin.',
                summary=review,frame_measurements={j+1:r for j,r in rows.items()})
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf8')
    for row in review:print(row['bunny'],[(k,round(row[k]['ratio'],3)) for k in ('first_leaf','first_belly','worst','final')])
    if not ok:raise ValueError('A scan was cropped, completely hidden, or severely obscured during release or first contact')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=HERE/'cache')
    p.add_argument('--view',choices=('showcase','detail'),default='showcase')
    p.add_argument('--out',type=Path)
    p.add_argument('--resolution',type=int,default=22)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    inspect(args.cache,args.out or HERE/f'results/{args.view}_sightlines.json',args.resolution,args.view)
