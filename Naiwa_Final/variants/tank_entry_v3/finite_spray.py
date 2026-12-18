"""V2 surface conditioning with finite-height wall contact in the spray tracker."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'tank_entry_v2'))
import refine_surface as ref
from tank_bounds import RIM_HEIGHT,HALF_X,HALF_Y


def condition(source,dest,first=0):
    dest.mkdir(parents=True,exist_ok=True)
    meta=json.loads((source/'manifest.json').read_text(encoding='utf8'));rows=meta['frames']
    half=np.array([HALF_X,HALF_Y]);step=meta['mesh_spacing'];origin=np.asarray(meta['mesh_origin']);frames=[];nearwall=0;onsurface=0;raw_count=0
    with np.load(source/'water_gauges.npz') as gauges:
        water=gauges['height'];xy0=np.array([gauges['x'][0],gauges['y'][0]]);cell=gauges['x'][1]-gauges['x'][0]
    for i,row in enumerate(rows):
        with np.load(source/row['file']) as data:p,r=data['drops'],data['radii']
        raw_count+=len(r);remaining=np.min(half-np.abs(p[:,:2]),axis=1)
        attached_wall=(remaining<r+.5*step)&(p[:,2]-r<RIM_HEIGHT+.2*step)
        attached_surface=p[:,2]-r<ref.sample(water[i],p[:,:2],xy0,cell)+.2*step
        nearwall+=int(attached_wall.sum());onsurface+=int((attached_surface&~attached_wall).sum());keep=~(attached_surface|attached_wall)
        p,r=p[keep],r[keep];axes=[];stretch=[]
        if len(r):
            with np.load(source/'.density'/('D'+row['file'][1:])) as z: density=z['density']
            for pt,rad in zip(p,r):
                axis,aspect=ref.measure_shape(density,origin,step,pt,rad,meta['marker_volume']);axes.append(axis);stretch.append(aspect)
        frames.append(dict(p=p,r=r,axis=np.array(axes).reshape(-1,3),aspect=np.array(stretch)))
    tracks=ref.track(frames,meta['fps']);drops,stats=ref.outputs(frames,tracks,half,meta['fps'])
    # Retain the entire spray history, but only build surface graphs needed
    # by the unfrozen suffix and its one-frame temporal stencil.
    names=list(dict.fromkeys(r['file'] for r in rows[max(0,first-1):]));info={}
    for name in names:
        with np.load(source/name) as data:info[name]=ref.graph(data['vertices'],half,.045)
    memo={};updated=[];before_hi=[];after_hi=[]
    for i,row in enumerate(rows):
        if i<first:
            updated.append(row)
            continue
        name=row['file']
        if name not in memo:
            with np.load(source/name) as d:v,faces=d['vertices'],d['faces']
            now=info[name];left=info[rows[max(i-1,0)]['file']];right=info[rows[min(i+1,len(rows)-1)]['file']]
            conditioned=ref.condition_surface(v,now,left,right,half,.045)
            np.savez_compressed(dest/name,vertices=conditioned,faces=faces,**ref.arrays(drops[i]))
            next_graph=ref.graph(conditioned,half,.045);valid=now[1]>.95
            for buf,val in ((before_hi,now[2]),(after_hi,next_graph[2])):
                buf.append(float(np.sqrt(np.mean((val-ref.blur(val,1.05))[valid]**2))))
            memo[name]={**row,'droplets':len(drops[i]),'max_vertical_mesh_correction':float(np.abs(conditioned[:,2]-v[:,2]).max())}
        updated.append({**memo[name],'time':row['time'],'index':i})
    stats['visible_nearwall']=int(stats['visible_nearwall'])
    if first:
        stats['highpass_first_frame']=first
    stats.update(raw=raw_count,wall_contact=nearwall,surface_contact=onsurface,mean_highpass_before=np.mean(before_hi),mean_highpass_after=np.mean(after_hi),
        surface_method='V2 bounded local graph conditioning on portions with a single-valued free surface; overhangs and steep wave fronts use the volumetric reconstruction.',
        source_method='Match actual detached FLIP density components; reconstructed covariance ellipsoids. Markers above the glass rim can form tracks on both sides of its projected XY plane.')
    meta['frames']=updated;meta['surface_and_spray_revision']=stats
    for label in ('body_coupled.npz','water_gauges.npz'):shutil.copy2(source/label,dest/label)
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
