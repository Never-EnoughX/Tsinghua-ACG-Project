"""Check every material triangle and the water/solid join across the two shots."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np

from dynamics.lotus_binding import inspect
from dynamics.lotus_geometry import topology

HERE = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def elements(v,faces):
    tri=v[faces]
    edges=np.roll(tri,-1,axis=1)-tri
    return np.cross(edges[:,0],-edges[:,2]),np.linalg.norm(edges,axis=2)


def check(entry,tail,track,water,out):
    rest,faces,radii,_=topology()
    normal,length=elements(rest,faces)
    ref_norm=np.linalg.norm(normal,axis=1)
    fixed=radii<=1/12
    reference_points=rest[fixed]-rest[fixed].mean(axis=0)
    stages=[]
    with np.load(HERE/'cache/lotus_reference.npz') as ref:
        for path,key in ((entry/'lotus.npz','leaf_vertices'),(tail,'vertices')):
            with np.load(path) as plant:
                geometry=plant[key]
                info=inspect(plant,ref)
            angle=1.;shortest=1.;longest=1.;bad=0
            for v in geometry:
                u,_,vh=np.linalg.svd(reference_points.T @ (v[fixed]-v[fixed].mean(axis=0)))
                if np.linalg.det(u@vh)<0:
                    u[:,-1]*=-1
                n,actual_length=elements(v@(u@vh).T,faces)
                cosine=(normal*n).sum(axis=1)/(ref_norm*np.linalg.norm(n,axis=1))
                angle=min(angle,float(cosine.min()))
                bad+=int((cosine<=0).sum())
                ratio=actual_length/length
                shortest=min(shortest,float(ratio.min()))
                longest=max(longest,float(ratio.max()))
            info.update(reversed_face_samples=bad,min_cosine_in_material_frame=angle,
                        min_edge_ratio=shortest,max_edge_ratio=longest,file_sha256=digest(path))
            stages.append(info)
    with np.load(entry/'lotus.npz') as a,np.load(tail) as b:
        leaf_error=float(np.abs(a['leaf_vertices'][-1]-b['vertices'][0]).max())
        stem_error=float(np.abs(a['leaf_stem'][-1]-b['stem'][0]).max())
    with np.load(entry/'body_coupled.npz') as a,np.load(track) as b:
        dt=float(np.median(np.diff(a['time'])))
        if not (np.allclose(np.diff(a['time']),dt) and np.allclose(np.diff(b['time']),dt)):
            raise ValueError('Output clocks differ')
        joint_errors={k:float(np.abs(a[k][-1]-b[k][0]).max()) for k in ('position','quaternion','velocity','angular_velocity')}
    same_water=digest(entry/'F0144.npz')==digest(water/'F0000.npz')
    passed=(same_water and max(leaf_error,stem_error,*joint_errors.values())<2e-6
            and not any(s['reversed_face_samples'] for s in stages))
    result=dict(passed=passed,sections=stages,join=dict(leaf_max_abs_m=leaf_error,stem_max_abs_m=stem_error,
                body_max_abs_by_field=joint_errors,identical_water_mesh=same_water),
                description='All three edges of every leaf triangle and its area normal relative to the corresponding rest triangle, after removing the rigid hub rotation. Counts include the shared seam state in each section.')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    if not passed:
        raise ValueError(f'Leaf topology or section seam failed; see {out}')
    print('Verified both material meshes and their shared physical state.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--entry',type=Path,default=HERE/'cache/entry_water')
    p.add_argument('--tail',type=Path,default=HERE/'cache/lotus.npz')
    p.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--water',type=Path,default=HERE/'cache/water')
    p.add_argument('--out',type=Path,default=HERE/'results/leaf_sequence.json')
    a=p.parse_args()
    check(a.entry,a.tail,a.track,a.water,a.out)
