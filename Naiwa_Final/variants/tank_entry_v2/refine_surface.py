"""Reconstruct trackable airborne drops and condition the single-valued liquid surface.

Consumes the archived 3-D FLIP result; this is a rendering reconstruction, and
does not change either body pose or simulated particle motion. Only NumPy is needed.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / 'tank_entry/cache/water'
OUT = HERE / 'cache/water'


def blur(field, sigma):
    radius = int(np.ceil(2.7 * sigma))
    coordinate = np.arange(-radius, radius + 1)
    kernel = np.exp(-.5 * (coordinate / sigma)**2)
    kernel /= kernel.sum()
    for axis in range(2):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (radius, radius)
        padded = np.pad(field, pads, mode='reflect')
        out = np.zeros_like(field)
        for i, w in enumerate(kernel):
            indices = [slice(None)] * 2
            indices[axis] = slice(i, i + field.shape[axis])
            out += w * padded[tuple(indices)]
        field = out
    return field


def sample(field, xy, origin, cell):
    grid = np.clip((xy - origin) / cell, 0., np.asarray(field.shape) - 1.00001)
    x, y = np.floor(grid).astype(int).T
    u, v = (grid - np.column_stack((x, y))).T
    return ((1-u) * ((1-v)*field[x,y] + v*field[x,y+1]) +
            u * ((1-v)*field[x+1,y] + v*field[x+1,y+1]))


def graph(v, half, cell):
    shape = np.rint(2*half/cell).astype(int)+1
    xy = np.rint((v[:,:2]+half)/cell).astype(int)
    xy = np.clip(xy,0,shape-1)
    ids = xy[:,0]*shape[1]+xy[:,1]
    count = np.bincount(ids, minlength=np.prod(shape))
    total = np.bincount(ids, weights=v[:,2], minlength=len(count))
    mean = (total / np.maximum(count,1)).reshape(shape)
    low = np.full(len(count),np.inf); high = np.full(len(count),-np.inf)
    np.minimum.at(low,ids,v[:,2]); np.maximum.at(high,ids,v[:,2])
    thickness = np.maximum(high-low,0.).reshape(shape)
    # Reject bins with multiple surface sheets. A steep or plunging crown
    # is not a height graph; preserve its original 3-D mesh.
    confidence = (count.reshape(shape)>0) * np.clip((.085-thickness)/.045,0.,1.)
    support = blur(confidence,1.5)
    averaged = blur(confidence*mean,1.5) / np.maximum(support,1.e-9)
    gx,gy = np.gradient(averaged,cell)
    slope = np.hypot(gx,gy)
    mask = confidence * np.clip((support-.84)/.13,0.,1.) * np.clip((.85-slope)/.50,0.,1.)
    return averaged, mask, mean


def condition_surface(v, info, before, after, half, cell):
    smooth, mask, _ = info
    # Apply a temporal correction only where the coherent surface moves less
    # than a fraction of one cell. Incoming and returning crests pass unlagged.
    dt_hi = np.maximum(np.abs(before[0]-smooth),np.abs(after[0]-smooth))
    settled = np.clip((.018-dt_hi)/.014,0.,1.) * before[1] * after[1]
    target = smooth + .18*settled*(before[0]+after[0]-2*smooth)
    h = sample(target,v[:,:2],-half,cell)
    w = sample(mask,v[:,:2],-half,cell)
    err = h-v[:,2]
    # The proximity gate protects both separated spray mesh and submerged folds.
    w *= np.clip((.09-abs(err))/.045,0.,1.)
    out = v.copy()
    out[:,2] += w*np.clip(err,-.040,.040)
    return out


def measure_shape(density, origin, step, p, radius, marker_volume):
    center = (p-origin)/step
    half = max(2, int(np.ceil(2.4*radius/step)))
    lower = np.maximum(np.floor(center).astype(int)-half,0)
    upper = np.minimum(np.ceil(center).astype(int)+half+1, density.shape)
    block = density[tuple(slice(a,b) for a,b in zip(lower,upper))]
    idx = np.argwhere(block>21)
    if len(idx)<2:
        return np.array([0.,0.,1.]),1.
    weights = block[tuple(idx.T)].astype(float)
    x = (idx + lower-center)*step
    keep = np.linalg.norm(x,axis=1)<max(2.4*radius,1.65*step)
    x,weights=x[keep],weights[keep]
    if len(x)<2: return np.array([0.,0.,1.]),1.
    x -= np.average(x,axis=0,weights=weights)
    moment = (x*weights[:,None]).T@x/weights.sum() + np.eye(3)*step**2/12
    val,vec = np.linalg.eigh(moment)
    marker_count = 4*np.pi*radius**3/(3*marker_volume)
    reliable = np.clip((marker_count-1)/2.5,0,1)
    ratio = np.sqrt(val[-1] / max(1.e-10,.5*(val[0]+val[1])))
    return vec[:,-1],1. + reliable*min(max(ratio-1.,0.),1.2)


def detect(source, manifest, levels, measurement_path):
    half = np.asarray(manifest['tank_half_extents']); step=manifest['mesh_spacing']
    origin = np.asarray(manifest['mesh_origin']); gauge_origin=np.array([levels['x'][0],levels['y'][0]])
    gauge_cell = levels['x'][1]-levels['x'][0]
    signature = hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    moments = None
    if measurement_path.is_file():
        with np.load(measurement_path, allow_pickle=False) as data:
            if str(data['source_sha256']) == signature:
                moments = (data['offsets'], data['axis'], data['aspect'])
    offsets = [0]
    all_frames=[]; totals=dict(raw=0, wall_contact=0, surface_contact=0, raw_nearwall=0)
    memo = {}
    for f,row in enumerate(manifest['frames']):
        name=row['file']
        if name not in memo:
            with np.load(source/name) as mesh:
                memo[name]=(mesh['drops'].copy(),mesh['radii'].copy())
        pos, radii=memo[name]
        wall=np.min(half-np.abs(pos[:,:2]),axis=1)
        level=sample(levels['height'][f],pos[:,:2],gauge_origin,gauge_cell)
        wet_wall = wall < (radii + .5*step)
        wet_surface = pos[:,2]-radii < level + .20*step
        totals['raw']+=len(pos);totals['wall_contact']+=int(wet_wall.sum())
        totals['surface_contact']+=int((wet_surface & ~wet_wall).sum())
        totals['raw_nearwall']+=int((wall<.08).sum())
        keep = ~(wet_wall|wet_surface)
        p,r = pos[keep],radii[keep]
        axes=[];aspect=[]
        if moments is not None:
            lo, hi = moments[0][f:f+2]
            if hi-lo != len(r):
                raise ValueError(f'Archived density measurements disagree at frame {f}.')
            axes, aspect = moments[1][lo:hi], moments[2][lo:hi]
        elif len(r):
            with np.load(source/'.density'/('D'+name[1:])) as data:
                density=data['density']
                for point,radius in zip(p,r):
                    a,s=measure_shape(density,origin,step,point,radius,manifest['marker_volume'])
                    axes.append(a);aspect.append(s)
        all_frames.append(dict(p=p,r=r,axis=np.array(axes).reshape(-1,3),aspect=np.array(aspect)))
        offsets.append(offsets[-1]+len(r))
    if moments is None:
        np.savez_compressed(measurement_path, source_sha256=signature, offsets=np.array(offsets),
                            axis=np.concatenate([o['axis'] for o in all_frames]),
                            aspect=np.concatenate([o['aspect'] for o in all_frames]))
    return all_frames,totals


def track(frames, fps):
    # One-to-one nearest prediction. Use a ballistic next observation to seed a
    # new track; once linked, the preceding measured velocity disambiguates it.
    tracks=[]; active={}; gdt=np.array([0.,0.,-9.81/fps**2])
    for f,now in enumerate(frames):
        p,r=now['p'],now['r']; links={}
        if f and active and len(p):
            prev=frames[f-1]; x,rad=prev['p'],prev['r']
            ia,ib=np.nonzero(np.linalg.norm(x[:,None,:]-p[None,:,:],axis=2)<.34)
            if len(ia):
                delta=p[ib]-x[ia]
                drift=np.empty(len(x)); prediction=np.empty_like(x)
                for j in range(len(x)):
                    tr=tracks[active[j]]
                    if len(tr)>1:
                        k,_=tr[-2]; old=frames[k]['p'][tr[-2][1]]
                        prediction[j]=x[j]+(x[j]-old)+gdt
                        drift[j]=1.
                    else:
                        prediction[j]=x[j];drift[j]=0.
                err=np.linalg.norm(p[ib]-prediction[ia],axis=1)
                cost=np.where(drift[ia]>0,err,.24*np.linalg.norm(delta,axis=1)+.036)
                if f+1<len(frames) and len(frames[f+1]['p']):
                    idx=np.where(drift[ia]==0)[0]
                    for batch in np.array_split(idx,max(1,(len(idx)+189)//190)):
                        pred=p[ib[batch]]+delta[batch]+gdt
                        future=frames[f+1]['p']
                        nearest=np.linalg.norm(pred[:,None,:]-future[None,:,:],axis=2).min(axis=1)
                        cost[batch]+=.72*np.minimum(nearest,.15)
                voljump=np.abs(np.log(r[ib]/rad[ia]))
                cost+=.045*voljump
                good=(voljump < .66) & ((drift[ia]==0)|(err<.085))
                used=set()
                for v in np.argsort(np.where(good,cost,np.inf)):
                    if not good[v]: break
                    a,b=int(ia[v]),int(ib[v])
                    if a not in used and b not in links:
                        links[b]=active[a];used.add(a)
        for j in range(len(p)):
            if j not in links:
                links[j]=len(tracks);tracks.append([])
            tracks[links[j]].append((f,j))
        active=links
    return tracks


def outputs(frames,tracks,half,fps):
    output=[[] for _ in frames]; kept=[]; residuals=[]
    for tid,tr in enumerate(tracks):
        if len(tr)<4: continue
        p=np.array([frames[f]['p'][i] for f,i in tr]); r=np.array([frames[f]['r'][i] for f,i in tr]);
        a=np.array([frames[f]['axis'][i] for f,i in tr]); stretch=np.array([frames[f]['aspect'][i] for f,i in tr]);
        # Reject unsupported amorphous clusters (including some persistent
        # spurious specks embedded in the discrete fluid/solid mask).
        gdt=np.array([0.,0.,-9.81/fps**2]); acc=p[2:]-2*p[1:-1]+p[:-2]-gdt
        if np.median(np.linalg.norm(acc,axis=1)) > .05: continue
        residuals.extend(np.linalg.norm(acc,axis=1).tolist()); kept.append(len(tr))
        # Use measured observed positions, with a bounded (<1/3 reconstruction
        # cell) sub-grid ballistic residual correction. Endpoints are unchanged.
        corr=.25*acc;corr *= np.minimum(1.,.009/np.maximum(1e-7,np.linalg.norm(corr,axis=1)))[:,None]
        p[1:-1]+=corr
        volume_radius=np.cbrt(.25*r[:-2]**3+.5*r[1:-1]**3+.25*r[2:]**3);r[1:-1]=volume_radius
        for j in range(1,len(a)):
            if a[j]@a[j-1]<0: a[j]*=-1
        a[1:-1]=(a[:-2]+2*a[1:-1]+a[2:])/4
        a/=np.maximum(1e-8,np.linalg.norm(a,axis=1))[:,None]
        stretch[1:-1]=(stretch[:-2]+2*stretch[1:-1]+stretch[2:])/4
        for j,(f,_) in enumerate(tr):
            output[f].append((p[j],r[j],a[j],stretch[j],tid))
    stats={'emitted_tracks':len(kept),'track_duration_frames_min':min(kept,default=0),
           'track_duration_frames_median':float(np.median(kept)) if kept else 0.,
           'median_ballistic_prediction_error':float(np.median(residuals)) if residuals else 0.,
           'visible_nearwall':sum(np.min(half-np.abs(p[:2]))<.08 for row in output for p,*_ in row)}
    return output,stats


def arrays(row):
    return dict(drops=np.asarray([o[0] for o in row],np.float32).reshape(-1,3),
                radii=np.asarray([o[1] for o in row],np.float32),
                drop_axis=np.asarray([o[2] for o in row],np.float32).reshape(-1,3),
                drop_aspect=np.asarray([o[3] for o in row],np.float32),
                drop_id=np.asarray([o[4] for o in row],np.int32))


def run(source, dest, measurement_path):
    dest.mkdir(parents=True,exist_ok=True)
    m=json.loads((source/'manifest.json').read_text(encoding='utf8')); rows=m['frames'];half=np.asarray(m['tank_half_extents']);cell=.045
    with np.load(source/'water_gauges.npz') as gauges: frames,totals=detect(source,m,gauges,measurement_path)
    tracks=track(frames,m['fps']); out,spray=outputs(frames,tracks,half,m['fps'])
    print('tracks',len(tracks),spray, flush=True)
    names=list(dict.fromkeys(r['file'] for r in rows)); infos={}
    for n in names:
        with np.load(source/n) as data: infos[n]=graph(data['vertices'],half,cell)
    stats=[];memo={}
    for f,row in enumerate(rows):
        name=row['file']
        if name in memo:
            stats.append({**memo[name],'index':f,'time':row['time']});continue
        with np.load(source/name) as data:
            v=data['vertices'];faces=data['faces']
        now=infos[name];before=infos[rows[max(0,f-1)]['file']];after=infos[rows[min(len(rows)-1,f+1)]['file']]
        v2=condition_surface(v,now,before,after,half,cell)
        drop=arrays(out[f]); np.savez_compressed(dest/name,vertices=v2,faces=faces,**drop)
        nextinfo=graph(v2,half,cell)
        valid=now[1]>.95
        old_hi=now[2]-blur(now[2],1.05);new_hi=nextinfo[2]-blur(nextinfo[2],1.05)
        local_wall=np.abs(v[:,0]-half[0])<.003
        rr={**row,'droplets':len(drop['radii']), 'max_z':float(v2[:,2].max()),
            'all_water_max_z':max(float(v2[:,2].max()),float(np.max(drop['drops'][:,2]+drop['radii'])) if len(drop['radii']) else -np.inf),
            'right_wall_q95_z':float(np.quantile(v2[local_wall,2],.95)),
            'wall_q95_delta':float(np.quantile(v2[local_wall,2],.95)-np.quantile(v[local_wall,2],.95)),
            'single_surface_highpass_rms_before':float(np.sqrt(np.mean(old_hi[valid]**2))),
            'single_surface_highpass_rms_after':float(np.sqrt(np.mean(new_hi[valid]**2))),
            'max_vertical_mesh_correction':float(np.abs(v2[:,2]-v[:,2]).max())}
        stats.append(rr);memo[name]=rr
    for n in ('body_coupled.npz','water_gauges.npz'):
        shutil.copyfile(source/n,dest/n)
    spray.update({k:int(v) for k,v in totals.items()});spray['visible_nearwall']=int(spray['visible_nearwall'])
    spray['rendered_drop_frame_observations']=sum(r['droplets'] for r in stats)
    spray['source_method']='Centroids from archived FLIP density components; subgrid resolved covariance, trajectory matching with gravity and volume continuity. No re-seeding. Wall/surface-touching, short-lived and inconsistent tracks excluded from independent free-spray instances.'
    spray['surface_method']='Binned height reconstruction on graph-like portions. Preserve overhangs and sharp slopes, bound geometric correction to 0.040 and apply temporal subcell correction only to quiescent fixed-world patches.'
    spray['rms_wall_q95_change']=float(np.sqrt(np.mean([r['wall_q95_delta']**2 for r in stats])))
    spray['mean_highpass_before']=float(np.mean([r['single_surface_highpass_rms_before'] for r in stats[16:]]))
    spray['mean_highpass_after']=float(np.mean([r['single_surface_highpass_rms_after'] for r in stats[16:]]))
    m['frames']=stats;m['peak_detached_small_drops']=max(r['droplets'] for r in stats);m['surface_and_spray_revision']=spray
    (dest/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    print(json.dumps(spray),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ORIGINAL);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--measured-shapes', type=Path, default=HERE/'drop_observation_shapes.npz',
                   help='Archived covariance measurements from the original FLIP densities. Regenerated if missing.')
    args=p.parse_args();run(args.source,args.output,args.measured_shapes)
