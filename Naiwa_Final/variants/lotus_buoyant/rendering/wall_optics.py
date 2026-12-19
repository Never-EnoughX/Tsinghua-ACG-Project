"""Triangulate all wet and dry parts of four glass panes from the actual free surface."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

HERE=Path(__file__).resolve().parents[1]
from fluid.tank_bounds import HALF_X,HALF_Y,RIM_HEIGHT,BOTTOM


def perimeter(v,faces,axis,limit):
    at=abs(v[:,axis]-limit)<2.e-6
    near=faces[at[faces].sum(axis=1)>=2]
    edges=np.concatenate((near[:,[0,1]],near[:,[1,2]],near[:,[2,0]]))
    edges=edges[at[edges].all(axis=1)]
    keys,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    return keys[counts==1]


def wet_at(points,contour):
    # Cross all fluid/air interfaces on a vertical ray. A folded wave may
    # contain several disjoint wet intervals at the same wall coordinate.
    wet=np.ones(len(points),bool)
    if not len(contour):return wet
    a,b=contour[:,0],contour[:,1]
    nonvertical=abs(b[:,0]-a[:,0])>1.e-10
    a,b=a[nonvertical],b[nonvertical]
    for i in range(0,len(points),192):
        u,z=points[i:i+192].T
        hits=((a[:,0]<=u[:,None])&(u[:,None]<b[:,0]))|((b[:,0]<=u[:,None])&(u[:,None]<a[:,0]))
        h=a[:,1]+(b[:,1]-a[:,1])*(u[:,None]-a[:,0])/(b[:,0]-a[:,0])
        wet[i:i+len(z)]=np.count_nonzero(hits&(h<z[:,None]),axis=1)%2==0
    return wet


def panel(v,f,axis,sign):
    half=(HALF_X,HALF_Y);span=half[1-axis];edge=perimeter(v,f,axis,sign*half[axis])
    ids,indices=np.unique(edge,return_inverse=True)
    uv=v[ids][:,[1-axis,2]].astype(float);contour=uv[indices.reshape(-1,2)]
    top=max(RIM_HEIGHT,float(uv[:,1].max(initial=RIM_HEIGHT)))
    heights=[BOTTOM,RIM_HEIGHT]+([top] if top>RIM_HEIGHT+1e-6 else [])
    corners=np.array([(u,z) for z in heights for u in (-span,span)])
    n=len(uv);all_uv=np.vstack((uv,corners))
    edges=indices.reshape(-1,2).tolist()
    for k in range(len(heights)):
        edges.append([n+k*2,n+k*2+1])
        if k:edges.extend(([n+2*k-2,n+2*k],[n+2*k-1,n+2*k+1]))
    # Full convex hull constrained by the measured contact segments. The
    # finite rim is an explicit constraint, so above-rim water meets air.
    coords,_,tri,original,_,_=delaunay_2d_cdt([Vector(a) for a in all_uv],edges,[],0,1.e-7,True)
    coords=np.asarray(coords);tri=np.array(tri,dtype='i')
    xyz=np.zeros((len(coords),3),'f');xyz[:,axis]=sign*half[axis]
    xyz[:,1-axis]=coords[:,0];xyz[:,2]=coords[:,1]
    source=np.full(len(coords),-1,'i')
    for i,items in enumerate(original):
        existing=[ids[j] for j in items if j<n]
        if existing:source[i]=existing[0];xyz[i]=v[existing[0]]
    mid=coords[tri].mean(axis=1);wet=wet_at(mid,contour)
    exposed=mid[:,1]>RIM_HEIGHT+1e-7
    valid=~exposed|wet;tri=tri[valid];wet=wet[valid];exposed=exposed[valid]
    phase=np.where(exposed,2,np.where(wet,0,1)).astype('b')
    # The submerged boundary is outward from liquid. The dry pane is
    # outward from the glass and therefore points back into the vessel.
    normals=np.cross(xyz[tri[:,1]]-xyz[tri[:,0]],xyz[tri[:,2]]-xyz[tri[:,0]])[:,axis]
    flip=normals*sign*np.where(phase==1,-1,1)<0
    tri[flip]=tri[flip][:,[0,2,1]]
    return xyz,tri,source,phase,len(edge),int((source>=0).sum())


def geometry(data):
    v,f=data['vertices'],data['faces']
    xyz=[];faces=[];topid=[];phase=[];side=[];edges=[];contact_points=[];offset=0
    for j,(axis,sgn) in enumerate(((0,-1),(0,1),(1,-1),(1,1))):
        p,t,s,m,n,k=panel(v,f,axis,sgn)
        xyz.append(p);faces.append(t+offset);topid.append(s);phase.append(m);side.append(np.full(len(t),j,'b'))
        offset+=len(p);edges.append(n);contact_points.append(k)
    base=np.array([[-HALF_X,-HALF_Y,BOTTOM],[-HALF_X,HALF_Y,BOTTOM],[HALF_X,HALF_Y,BOTTOM],[HALF_X,-HALF_Y,BOTTOM]],'f')
    xyz.append(base);faces.append(np.array([[0,1,2],[0,2,3]],'i')+offset);topid.append(np.full(4,-1,'i'))
    phase.append(np.zeros(2,'b'));side.append(np.full(2,4,'b'))
    return dict(wall_vertices=np.concatenate(xyz),wall_faces=np.concatenate(faces),
                wall_top_index=np.concatenate(topid),wall_phase=np.concatenate(phase),wall_side=np.concatenate(side),
                wall_contact_edges=np.array(edges,'i'),wall_shared_points=np.array(contact_points,'i'))


def make_water(data,axes,gauges,materials,floor,flat=False):
    # Both shot families receive the same geometric dielectric boundaries.
    from rendering.render_entry import base
    payload=data if 'wall_vertices' in data else {**dict(data),**geometry(data)}
    v=payload['vertices'];f=payload['faces'];pv=payload['wall_vertices'];pf=payload['wall_faces']
    raw=payload['wall_top_index'];m=payload['wall_phase']
    loose=np.flatnonzero(raw<0);add,inv=np.unique(pv[loose],axis=0,return_inverse=True)
    shared=raw.copy();shared[loose]=len(v)+inv
    wet=m!=1;allface=np.vstack((f,shared[pf[wet]]))
    iswall=m[wet]==0;material=np.r_[np.zeros(len(f),'i'),iswall.astype('i')]
    top,submerged,glass,_=materials
    liquid=base.triangles('Water and its exact glass contact line',np.vstack((v,add)),allface,top)
    liquid.data.materials.append(submerged);liquid.data.polygons.foreach_set('material_index',material)
    # A flat pane must not borrow the normal of a moving crest at a crease.
    liquid.data.polygons.foreach_set('use_smooth',np.r_[np.ones(len(f),bool),np.zeros(wet.sum(),bool)])
    dry=base.triangles('Inside glass in contact with air',pv,pf[m==1],glass)
    dry.data.polygons.foreach_set('use_smooth',np.zeros((m==1).sum(),bool))
    liquid.data.update();dry.data.update()
    return [liquid,dry]


def measured_spray(data,density_path,raw_path,meta):
    from geometry.refine_surface import measure_shape
    d=data['drops'];external=data.get('drop_external',np.zeros(len(d),bool))
    with np.load(raw_path) as raw:centers=raw['drops'];radii=raw['radii']
    selected=[];source=[]
    for j in np.flatnonzero(~external):
        if not len(centers):continue
        distance=np.linalg.norm(centers-d[j],axis=1);k=int(np.argmin(distance))
        if distance[k]<=.0091 and k not in source:selected.append(j);source.append(k)
    source=np.asarray(source,dtype=int);selected=np.asarray(selected,dtype=int)
    drops=centers[source];r=radii[source];axes=[];stretch=[]
    if len(source):
        with np.load(density_path) as f:density=f['density']
        for p,rad in zip(drops,r):
            a,b=measure_shape(density,np.asarray(meta['mesh_origin']),meta['mesh_spacing'],p,rad,meta['marker_volume'])
            axes.append(a);stretch.append(b)
    axes=np.asarray(axes,'f').reshape(-1,3);stretch=np.asarray(stretch,'f')
    major=r*stretch**(2/3);minor=r*stretch**(-1/3)
    extent=np.sqrt(minor[:,None]**2+(major**2-minor**2)[:,None]*axes**2)
    wetwall=(abs(drops[:,:2])+extent[:,:2]>=[HALF_X,HALF_Y])&(drops[:,2,None]-extent[:,2,None]<=RIM_HEIGHT)
    keep=~np.any(wetwall,axis=1)&(drops[:,2]-extent[:,2]>BOTTOM)
    data.update(drops=drops[keep],radii=r[keep],drop_axis=axes[keep],drop_aspect=stretch[keep],
                drop_id=data['drop_id'][selected[keep]],drop_external=np.zeros(keep.sum(),bool),
                drop_physical=np.ones(keep.sum(),bool),drop_measurement_id=source[keep].astype('i'))


def bake(cache,raw,first=0,last=None):
    if raw is None and cache.resolve()==(HERE/'cache/entry_water').resolve():raw=HERE/'.work/entry_raw'
    meta=json.loads((cache/'manifest.json').read_text(encoding='utf8'));done={}
    for row in meta['frames'][first:last]:
        file=cache/row['file']
        if file.name in done:continue
        with np.load(file) as src:d=dict(src)
        if raw:
            rec=json.loads((raw/'.density'/f"state_{row['index']:04d}.json").read_text())
            measured_spray(d,raw/'.density'/rec['density'],raw/rec['density'].replace('D','F',1),meta)
        result=geometry(d);tmp=file.with_suffix('.wall')
        with tmp.open('wb') as out:np.savez_compressed(out,**{**d,**result})
        tmp.replace(file);done[file.name]=dict(edges=result['wall_contact_edges'].tolist(),shared=result['wall_shared_points'].tolist(),droplets=len(d['drops']))
    for row in meta['frames']:
        if row['file'] in done:row['droplets']=done[row['file']]['droplets']
    meta['peak_detached_small_drops']=max(row['droplets'] for row in meta['frames'])
    meta['visible_spray']='Each dot is the measured center of one detached group in the current frame of the reconstructed FLIP marker density. Size, axis and aspect come from this same group. Exterior ballistic extrapolations are excluded.'
    (cache/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (cache/'wall_panels.json').write_text(json.dumps(done),encoding='utf8')
    print(f'Closed {len(done)} surfaces against their exact glass contact segments',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--cache',type=Path,required=True);cli.add_argument('--raw',type=Path)
    a=cli.parse_args(sys.argv[sys.argv.index('--')+1:]);bake(a.cache,a.raw)
