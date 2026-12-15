"""Reconstruct the liquid and physically separated droplets from FLIP densities."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from impact_mesh import _march, _taubin
from body_entry import matrix


def dilate(mask):
    enlarged=mask.copy()
    for d in range(3):
        front=[slice(None)]*3;back=front.copy()
        front[d]=slice(1,None);back[d]=slice(None,-1)
        enlarged[tuple(front)] |= mask[tuple(back)]
        enlarged[tuple(back)] |= mask[tuple(front)]
    return enlarged


def isolate_drops(rho,smoothed,origin,step):
    # Use a lower isovalue to classify connectivity than for drawing the
    # visible surface, so thin jets joining the bulk aren't turned into beads.
    wet=rho>.085
    first_z=np.clip(round((-.32-origin[2])/step),1,wet.shape[2]-1)
    bulk=np.zeros_like(wet);bulk[:,:,:first_z]=wet[:,:,:first_z]
    for _ in range(sum(wet.shape)):
        nxt=dilate(bulk)&wet
        if np.array_equal(bulk,nxt): break
        bulk=nxt
    isolated=wet & ~bulk
    if not isolated.any():
        return np.empty((0,3),np.float32),np.empty(0,np.float32)
    cells=set(map(tuple,np.argwhere(isolated)))
    drops=[];radii=[]
    while cells:
        seed=cells.pop();points=[seed];q=deque([seed])
        while q:
            i,j,k=q.popleft()
            for near in ((i-1,j,k),(i+1,j,k),(i,j-1,k),(i,j+1,k),(i,j,k-1),(i,j,k+1)):
                if near in cells:
                    cells.remove(near);points.append(near);q.append(near)
        pts=np.asarray(points);idx=tuple(pts.T)
        weights=rho[idx];vol=float(weights.sum()*step**3)
        radius=(3*vol/(4*np.pi))**(1/3)
        if radius>.065:
            continue   # Larger detached sheets/lobes preserve their full meshes.
        center=origin+np.average(pts,axis=0,weights=weights)*step
        if center[2]<-.20: continue
        drops.append(center);radii.append(radius)
        smoothed[idx]=0.
    return np.asarray(drops,np.float32).reshape(-1,3),np.asarray(radii,np.float32)


def reconstruct(packed,meta):
    grid=packed.astype(np.float32)/255
    origin=np.asarray(meta['mesh_origin']);step=meta['mesh_spacing']
    # Discard deep liquid only when all columns there are filled. A non-flat
    # impacting free surface can descend deeply; preserve every actual cavity.
    low=np.flatnonzero(np.quantile(grid,.005,axis=(0,1))<.44)
    lo=max(0,int(low[0])-3) if len(low) else 0
    lo=min(lo,int(round((-.55-origin[2])/step)))
    grid=grid[:,:,lo:];origin=origin.copy();origin[2]+=lo*step
    smooth=grid.copy()
    for d in range(3):
        pad=[(0,0)]*3;pad[d]=(1,1);p=np.pad(smooth,pad,mode='reflect')
        front=[slice(None)]*3;back=front.copy()
        front[d]=slice(2,None);back[d]=slice(None,-2)
        smooth=.2*(p[tuple(front)]+p[tuple(back)])+.6*smooth
    droplets,radii=isolate_drops(grid,smooth,origin,step)
    v,faces=_march(smooth,.46,origin,step)
    if not len(faces): raise ValueError('No water-air isosurface in the density grid.')
    # The trim may cut empty cells beneath the body. No horizontal Z lid is
    # introduced by _march, which only visits actual density crossings.
    boundary_x=np.isclose(abs(v[:,0]),meta['tank_half_extents'][0]);boundary_y=np.isclose(abs(v[:,1]),meta['tank_half_extents'][1]);old=v.copy()
    v=_taubin(v,faces)
    v[boundary_x,0]=old[boundary_x,0];v[boundary_y,1]=old[boundary_y,1]
    return v.astype(np.float32),faces.astype(np.int32),droplets,radii


def remove_submerged_solid_faces(v,faces,drops,radii,body,f,step):
    if body is None: return faces,drops,radii
    pos=body['position'][f];R=matrix(body['quaternion'][f]);centers=body['ellipsoid_centers'];axes=body['ellipsoid_radii']
    def distance(points):
        local=(points-pos)@R
        dist=np.full(len(points),np.inf)
        for c,a in zip(centers,axes):
            ell=(local-c)/a
            n=np.linalg.norm(ell,axis=1)
            d=(n-1)*n/np.maximum(np.linalg.norm(ell/a,axis=1),.0001)
            dist=np.minimum(dist,d)
        return dist
    ids=np.flatnonzero((v[:,2]<body['measured_level_at_body'][f]-.02)&(np.abs(v[:,0]-pos[0])<1.65)&(np.abs(v[:,1]-pos[1])<1.9))
    touching=np.zeros(len(v),bool);touching[ids]=distance(v[ids])<step*1.8
    faces=faces[~touching[faces].all(axis=1)]
    if len(drops):
        ok=distance(drops)>-radii
        drops,radii=drops[ok],radii[ok]
    return faces,drops,radii


def build(output,timeout=1200):
    densities=output/'.density';source=densities/'run.json'
    due=time.monotonic()+timeout
    while not source.is_file():
        if time.monotonic()>due: raise TimeoutError(source)
        time.sleep(1)
    meta=json.loads(source.read_text(encoding='utf8'));origin=np.array(meta['mesh_origin']);step=meta['mesh_spacing'];fps=meta['fps']
    repeat={};rows=[];base_dir=output/'.pre_mesh';base_dir.mkdir(exist_ok=True)
    # Extraction can overlap GPU computation. Store the independent surface
    # once, then remove wetted proxy interfaces after the final pose is saved.
    for f in range(meta['frames']):
        while True:
            try:
                names=json.loads((densities/'frames.json').read_text(encoding='utf8'))
                key=names[f]['density'];break
            except (FileNotFoundError,IndexError,json.JSONDecodeError):
                if time.monotonic()>due: raise TimeoutError(f'Waiting for water density at frame {f}')
                time.sleep(1)
        if key not in repeat:
            with np.load(densities/key) as z:
                v,fa,d,ra=reconstruct(z['density'],meta)
            name=base_dir/('M'+key[1:]);repeat[key]=name
            np.savez(name,vertices=v,faces=fa,drops=d,radii=ra)
        if f%16==0: print('extracted',f,flush=True)
    while not (output/'body_coupled.npz').exists():
        if time.monotonic()>due:raise TimeoutError('Waiting for coupled body')
        time.sleep(1)
    with np.load(output/'body_coupled.npz') as saved:
        body=dict(saved)
    calm_key=names[0]['density']; static_file=None;static_template=None
    for f,source_frame in enumerate(names):
        key=source_frame['density'];tm=f/fps
        if key==calm_key and static_file is not None:
            # Constant pre-contact intervals use one actual reconstruction.
            row={**static_template,'index':f,'time':tm,'file':static_file}
            rows.append(row);continue
        with np.load(repeat[key]) as z:
            v,fa,drop,ra=z['vertices'],z['faces'],z['drops'],z['radii']
        fa,drop,ra=remove_submerged_solid_faces(v,fa,drop,ra,body,f,step)
        used,remap=np.unique(fa,return_inverse=True);v=v[used]; fa=remap.reshape(-1,3).astype(np.int32)
        dest=output/f'F{f:04d}.npz'
        np.savez_compressed(dest,vertices=v,faces=fa,drops=drop,radii=ra)
        if (not np.isfinite(v).all() or not np.isfinite(drop).all() or not np.isfinite(ra).all() or np.any(ra<=0)
            or not len(fa) or not (0<=fa.min()<=fa.max()<len(v))): raise ValueError(f'Invalid {dest}')
        half=meta['tank_half_extents'];pos=body['position'][f];left=(v[:,0]<pos[0]-.15)&(v[:,0]>pos[0]-1.4)&(abs(v[:,1]-pos[1])<1.)
        right=(v[:,0]>pos[0]+.15)&(v[:,0]<pos[0]+1.4)&(abs(v[:,1]-pos[1])<1.)
        wall=np.isclose(v[:,0],half[0],atol=.003)
        if not (left.any() and right.any() and wall.any()): raise ValueError('Missing measurement region')
        row=dict(index=f,time=tm,file=dest.name,vertices=len(v),triangles=len(fa),droplets=len(drop),max_z=float(v[:,2].max()),
                 all_water_max_z=max(float(v[:,2].max()),float(np.max(drop[:,2]+ra)) if len(drop) else -np.inf),
                 left_q97_z=float(np.percentile(v[left,2],97)),right_q97_z=float(np.percentile(v[right,2],97)),right_wall_q95_z=float(np.percentile(v[wall,2],95)))
        rows.append(row)
        if key==calm_key: static_file=dest.name;static_template=row
    meta=json.loads(source.read_text(encoding='utf8'))
    contact=np.where(body['immersed_volume']>0)[0];first_t=body['time'][contact[0]] if len(contact) else 0.
    before=[r for r in rows if r['time']<first_t-.04];impact=[r for r in rows if first_t<=r['time']<=first_t+.50]
    asym=max(impact,key=lambda r:abs(r['right_q97_z']-r['left_q97_z']))
    meta.update(frame_count=meta['frames'],frames=rows,coordinates='Blender world XYZ, Z up; cavity proxy and body cache use the same world transform.',
        extracted_surface='Three-dimensional trilinear marker-volume density, mirrored wall support, isosurface via marching tetrahedra. Only detached small components of marker density become separate rendered droplets; larger detached liquid is meshed.',
        precontact_abs_q97_surface=max(max(abs(r['left_q97_z']),abs(r['right_q97_z'])) for r in before),
        early_asymmetry={'time':asym['time'],'right_q97_z':asym['right_q97_z'],'left_q97_z':asym['left_q97_z'],
                         'abs_difference':abs(asym['right_q97_z']-asym['left_q97_z'])},
        peak_detached_small_drops=max(r['droplets'] for r in rows),peak_right_wall_q95_z=max(r['right_wall_q95_z'] for r in rows),
        first_wetted_frame_s=float(first_t),min_body_bottom=float(body['hull_bottom'].min()),
        end_tilt_deg=np.degrees(np.arccos(np.clip(matrix(body['quaternion'][-1])[2,2],-1,1))))
    (output/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print({k:meta[k] for k in ('peak_detached_small_drops','peak_right_wall_q95_z','early_asymmetry','end_tilt_deg')},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=HERE/'cache/water');ap.add_argument('--timeout',type=float,default=1200)
    a=ap.parse_args();build(a.output,a.timeout)
