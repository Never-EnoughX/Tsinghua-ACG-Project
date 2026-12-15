"""Verify unique finite-rim exits, exterior flight and solid box clearances."""
from pathlib import Path
import argparse
import json

import numpy as np
from tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT,GLASS_THICKNESS,SIDE_NAMES


def flight_position(record, dt):
    p=np.asarray(record[1:4])+np.asarray(dt)[...,None]*record[4:7]
    p[...,2]-=.5*9.81*np.asarray(dt)**2
    return p


def validate(out, trim=False):
    with np.load(out/'overflow.npz') as z:sp=dict(z)
    ids=sp['ids'];ev=sp['events'].astype(float);side=sp['side'];r=float(sp['marker_radius']);floor=float(sp['gallery_floor'])
    half=np.array([HALF_X,HALF_Y]);rims=np.full(4,RIM_HEIGHT);widths=np.full(4,GLASS_THICKNESS);tmin=1000.;min_rim=1000.;counts={}
    if len(np.unique(ids))!=len(ids):raise ValueError('Marker reentered or overflowed twice')
    walls=[]
    for s in range(4):
        axis=s//2;sign=-1 if s%2==0 else 1
        lo=[-half[0]-GLASS_THICKNESS,-half[1]-GLASS_THICKNESS,BOTTOM];hi=[half[0]+GLASS_THICKNESS,half[1]+GLASS_THICKNESS,rims[s]]
        lo[axis]=sign*half[axis]-widths[s] if sign==-1 else half[axis];hi[axis]=sign*half[axis] if sign==-1 else half[axis]+widths[s]
        walls.append((np.array(lo),np.array(hi)))
    end=[];contacts=[];ends=[]
    for j,(t,x,y,z,u,v,w) in enumerate(ev):
        s=side[j]-1;axis=s//2;sign=-1 if s%2==0 else 1
        if abs([x,y][axis]-sign*half[axis])>.001 or sign*[u,v][axis]<=0:raise ValueError('No outward crossing at the recorded wall face')
        clearance=z-r-rims[s];min_rim=min(min_rim,clearance)
        if clearance<-.0001:raise ValueError('Particle crossed below the physical rim')
        impact=(w+np.sqrt(w*w+2*9.81*(z-floor-r)))/9.81
        # Detect first encounter with a physical rim, side or the gallery floor.
        dt=np.arange(0,impact,.00025);pp=flight_position(ev[j],dt)
        arrival=impact;reason='gallery floor'
        for wi,(lo,hi) in enumerate(walls):
            def gap(xyz):
                dv=np.maximum(np.maximum(lo-xyz,xyz-hi),0.);return np.linalg.norm(dv,axis=-1)-r
            entered=np.flatnonzero(gap(pp)<=0.)
            if len(entered):
                k=entered[0]
                a=dt[max(0,k-1)];b=dt[k]
                for _ in range(20):
                    mid=(a+b)/2
                    if gap(flight_position(ev[j],mid))<0:b=mid
                    else:a=mid
                if a<arrival:arrival=a;reason=SIDE_NAMES[wi]+' glass'
        end.append(t+arrival);ends.append(flight_position(ev[j],arrival));contacts.append(reason)
        airborne=pp[dt<arrival]
        for lo,hi in walls:
            if len(airborne):
                dv=np.maximum(np.maximum(lo-airborne,airborne-hi),0.)
                tmin=min(tmin,float(np.linalg.norm(dv,axis=1).min()-r))
    for s,name in enumerate(('west','east','south','north')): counts[name]=int(np.sum(side==s+1))
    result=dict(markers=len(ids),by_side=counts,minimum_clearance_at_rim=min_rim if len(ids) else None,
                minimum_clearance_to_wall_boxes_on_exterior_arc=tmin if len(ids) else None,
                radius=r,captured_at_first_contact={k:contacts.count(k) for k in set(contacts)},method='Continuous apex and floor-intersection times for ballistics; 4kHz wall envelope sampling through the finite thickness after each exact outward crossing.',passed=bool(tmin>-.001))
    end=np.asarray(end); contacts=np.asarray(contacts)
    np.savez_compressed(out/'spill_contacts.npz',ids=ids,contact_times=end,position=np.asarray(ends),reason=contacts)
    if trim:
        m=json.loads((out/'manifest.json').read_text(encoding='utf8'))
        event_order=np.argsort(ids);memo={};observations=0
        for row in m['frames']:
            name=row['file']
            if name in memo:
                row['droplets']=memo[name]
                continue
            with np.load(out/name) as z:a=dict(z)
            ext=np.flatnonzero(a['drop_external']);keep=np.ones(len(a['drops']),bool)
            if len(ext):
                original=a['drop_id'][ext]-10000000;j=event_order[np.searchsorted(ids[event_order],original)]
                if not np.array_equal(ids[j],original):raise ValueError('Unknown escaped marker ID')
                keep[ext]=row['time']<end[j]
            if not np.all(keep):
                for k in ('drops','radii','drop_axis','drop_aspect','drop_id','drop_external'):a[k]=a[k][keep]
                tmp=(out/name).with_suffix('.trim')
                with tmp.open('wb') as fh:np.savez_compressed(fh,**a)
                tmp.replace(out/name)
            observations+=int(np.sum(a['drop_external']));row['droplets']=len(a['drops']);memo[name]=len(a['drops'])
        m['exterior_rendering']={'airborne_observations':observations,'captured_at_first_contact':result['captured_at_first_contact'],
         'after_contact':'Water that wets an external wall or reaches the floor leaves the airborne spray set, is accounted for as deposited volume and never reenters the tank.'}
        m['peak_detached_small_drops']=max(r['droplets'] for r in m['frames'])
        (out/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf8')
    (out/'overflow_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result),flush=True)
    if not result['passed']:raise ValueError('Exterior flight intersects a finite wall thickness')


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--cache',type=Path,default=Path(__file__).parent/'cache/water_low');cli.add_argument('--trim',action='store_true');a=cli.parse_args();validate(a.cache,a.trim)
