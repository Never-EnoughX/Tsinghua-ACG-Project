"""Strip solid contact membranes, then condition and track true particle density surfaces."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parents[1]))
from collections import deque
from impact_mesh import _march, _taubin
from dynamics.body_deep import matrix
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT
from geometry.wet_skin import Skin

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


def atomic_npz(path, **data):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as file:
        np.savez_compressed(file,**data)
    tmp.replace(path)


def reconstruct(packed,meta,skin):
    grid=packed.astype(np.float32)/255
    origin=np.asarray(meta['mesh_origin']);step=meta['mesh_spacing']
    # Discard deep liquid only when all columns there are filled. A non-flat
    # impacting free surface can descend deeply; preserve every actual cavity.
    low=np.flatnonzero(np.quantile(grid,.005,axis=(0,1))<.44)
    lo=max(0,int(low[0])-3) if len(low) else 0
    lo=min(lo,int(round((-.55-origin[2])/step)))
    grid=grid[:,:,lo:];origin=origin.copy();origin[2]+=lo*step
    smooth=skin.fill_solid(grid,origin,step)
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


def load_geometry():
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as z:
        return dict(z)


def extract_one(task):
    src,rec,meta=task; source=src/'.density'/rec['density']; name='F'+source.name[1:]
    skin=Skin(load_geometry(),rec['position'],matrix(rec['quat']))
    with np.load(source) as z:
        v,fa,p,r=reconstruct(z['density'],meta,skin)
    # Only real particles can become drops. A centroid inside or immediately
    # attached to skin is not an independent airborne droplet.
    ok=skin.sample(p)>r; p,r=p[ok],r[ok]
    atomic_npz(src/name,vertices=v,faces=fa,drops=p,radii=r)
    half=meta['tank_half_extents']; xpos=rec['position'][0];ypos=rec['position'][1]
    left=(v[:,0]<xpos-.15)&(v[:,0]>xpos-1.4)&(abs(v[:,1]-ypos)<1.)
    right=(v[:,0]>xpos+.15)&(v[:,0]<xpos+1.4)&(abs(v[:,1]-ypos)<1.)
    wall=np.isclose(v[:,0],half[0],atol=.003)
    return dict(index=rec['index'],time=rec['time'],file=name,max_z=float(v[:,2].max()),droplets=len(p),
                right_wall_q95_z=float(np.quantile(v[wall,2],.95)),left_q97_z=float(np.quantile(v[left,2],.97)),
                right_q97_z=float(np.quantile(v[right,2],.97)),triangles=len(fa),vertices=len(v))


def clip_one(job):
    src,dest,row,rec,spill=job
    with np.load(src/row['file']) as data:
        a=dict(data)
    skin=Skin(load_geometry(),rec['position'],matrix(rec['quat']));v=a['vertices'];fa=a['faces']
    v,fa,contact=skin.clip(v,fa)
    # An outside chord on a convex toe can dip inside at its midpoint. Clear
    # the very few such chords by bisection into four triangles, then recut.
    near=np.flatnonzero(np.all((v[fa[:,0]]>skin.lo-.06)&(v[fa[:,0]]<skin.hi+.06),axis=1))
    bad=np.zeros(len(fa),bool)
    if len(near):
        tri=fa[near];mids=(v[tri]+v[np.roll(tri,1,axis=1)])*.5
        bad[near]=np.min(skin.sample(mids.reshape(-1,3)).reshape(-1,3),axis=1)<-.0007
    if np.any(bad):
        tri=fa[bad];mids=(v[tri]+v[np.roll(tri,1,axis=1)])*.5
        midid=len(v)+np.arange(len(tri)*3).reshape(-1,3);v=np.concatenate((v,mids.reshape(-1,3)))
        built=[fa[~bad],midid[:,[0,1,2]]]
        for k in range(3):built.append(np.column_stack((tri[:,k],midid[:,(k+1)%3],midid[:,k])))
        v,fa,second=skin.clip(v,np.concatenate(built));contact=np.r_[contact,second]
    # Remove orphan triangles produced by degenerate tangent contacts.
    keep=np.linalg.norm(np.cross(v[fa[:,1]]-v[fa[:,0]],v[fa[:,2]]-v[fa[:,0]]),axis=1)>1e-12
    fa=fa[keep];used,remap=np.unique(fa,return_inverse=True);cv=v[contact]
    rim_gap=skin.sample(cv) if len(cv) else np.empty(0)
    v=v[used].astype('f4');v[:,:2]=np.clip(v[:,:2],[-HALF_X,-HALF_Y],[HALF_X,HALF_Y]);fa=remap.reshape(-1,3).astype('i4')
    if v[:,2].min() < BOTTOM-1.e-5:raise RuntimeError('Water surface crossed the tank bottom')
    a['vertices']=v;a['faces']=fa
    distance=skin.sample(a['drops'])
    stretch=a['drop_aspect'];r=a['radii']
    major=r*stretch**(2/3);minor=r*stretch**(-1/3)
    extent=np.sqrt(minor[:,None]**2+(major**2-minor**2)[:,None]*a['drop_axis']**2)
    near=abs(a['drops'][:,:2])+extent[:,:2]>=[HALF_X,HALF_Y]
    rims=RIM_HEIGHT
    below=a['drops'][:,2,None]-extent[:,2,None]<=rims
    keep=(distance>major+.0015)&~np.any(near&below,axis=1)&(a['drops'][:,2]-extent[:,2]>BOTTOM)
    for k in ('drops','radii','drop_axis','drop_aspect','drop_id'):a[k]=a[k][keep]
    # Explicitly conserve and display water which flew above an open wall.
    # A marker is never transferred to the internal grid again after crossing.
    elapsed=row['time']-spill['events'][:,0];pos=spill['events'][:,1:4]+spill['events'][:,4:7]*elapsed[:,None]
    pos[:,2]-=.5*9.81*elapsed**2
    radius=float(spill['marker_radius']);ext=(elapsed>=0)&(pos[:,2]>=float(spill['gallery_floor'])+radius)
    count=int(ext.sum());a['drop_external']=np.r_[np.zeros(len(a['drops']),bool),np.ones(count,bool)]
    if count:
        a['drops']=np.vstack((a['drops'],pos[ext])).astype('f4');a['radii']=np.r_[a['radii'],np.full(count,radius,'f4')]
        a['drop_axis']=np.vstack((a['drop_axis'],np.tile([0.,0.,1.],(count,1)))).astype('f4')
        a['drop_aspect']=np.r_[a['drop_aspect'],np.ones(count,'f4')];a['drop_id']=np.r_[a['drop_id'],(10000000+spill['ids'][ext]).astype('i4')]
    atomic_npz(dest/row['file'],**a)
    if np.any(~np.isfinite(v)) or np.any(~np.isfinite(a['drops'])):raise ValueError('Nonfinite rendered mesh')
    # Distinguish the connected dense sheet and isolated droplets in the
    # report. The upper quantile/fan area is robust to single stray filaments.
    pts=v[fa].astype(float);area=.5*np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1);cen=pts.mean(axis=1)
    wave=cen[:,2]>.28;order=np.argsort(cen[:,2]);cum=np.cumsum(area[order]);quant=float(cen[order[np.searchsorted(cum,.99*cum[-1])],2])
    spread=(np.percentile(cen[wave,:2],95,axis=0)-np.percentile(cen[wave,:2],5,axis=0)).tolist() if wave.sum()>15 else [0.,0.]
    return dict(**{**row,'droplets':len(a['drops']),'vertices':len(v),'triangles':len(fa)},
          contact_rim_samples=len(contact),contact_rim_max_clearance=float(rim_gap.max()) if len(rim_gap) else 0.,
          min_mesh_sdf=float(skin.sample(v).min()),water_sheet_q99_z=quant,elevated_sheet_area=float(area[wave].sum()),
          elevated_sheet_horizontal_spans=spread)
