"""Derive the cut and camera tracks from the accepted roll, collision, water and body states."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]


def stamp(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(vector):
    return vector/max(np.linalg.norm(vector),1.e-10)


def fixed(timeline,indices,tag,eye,focus,lens):
    timeline['eye'][indices]=eye;timeline['focus'][indices]=focus
    timeline['lens'][indices]=lens;timeline['shot'][indices]=tag


def smooth(values,i):
    samples=np.clip(i+np.arange(-3,4),0,len(values)-1)
    return np.average(values[samples],weights=(1,2,3,4,3,2,1),axis=0)


def time_of(row,name):
    x=row.get(name)
    return None if x is None else float(x)


def director(stage,contact,events,roll_events,gauge):
    ts=stage['time'][:-1];N=len(ts);frog=contact['position'];rabbit=contact['bunny_com']
    time=stage['time'];rows=events['events']
    tl=dict(time=ts,eye=np.zeros((N,3)),focus=np.zeros((N,3)),lens=np.zeros(N),
            shot=np.full(N,'wide',dtype='U30'),performer=np.full(N,-1,int),
            inset=np.zeros(N,bool))
    fixed(tl,slice(None),'wide',(8.65,-4.55,5.68),(.06,-1.21,.69),45.)
    fixed(tl,ts<=stage['departure'][0],'seat',(2.38,-7.04,2.18),(.24,-3.65,.95),51.)
    claimed=np.zeros(N,bool)
    origin=contact['position'][0]
    for j,row in enumerate(rows):
        h=time_of(row,'first_contact')
        if h is None:continue
        i0=int(np.argmin(abs(time-h)))
        # Keep a section of waterline in the composition to read extra draft.
        mask=(ts>=h-.14)&(ts<=h+.39)
        look=np.r_[.63*rabbit[i0,j,:2]+.37*frog[i0,:2],.31]
        direction=unit(np.r_[rabbit[i0,j,:2]-frog[i0,:2],0.]+np.array([.32,-.66,0.]))
        perpendicular=np.array([-direction[1],direction[0],0.])
        if perpendicular[0]<0:perpendicular*=-1
        eye=look+3.55*perpendicular+.42*direction+[0.,0.,.91]
        fixed(tl,mask,'belly_contact',eye,look,49.)
        tl['performer'][mask]=j
    # Mark the deepest *loaded* pose outside the first entry. It is shown
    # against an unmoving glass panel even as the frog and bunnies translate.
    loaded=np.flatnonzero(ts>(rows[0]['first_contact']+.20))
    low=int(loaded[np.argmin(frog[loaded,2])])
    frank=frog[low].copy();frank[2]=.02
    mask=(abs(np.arange(N)-low)<=8)&(tl['shot']=='wide')
    fixed(tl,mask,'loaded_waterline',frank+[5.5,-1.2,.60],frank,52.)
    events_in=roll_events.get('events',roll_events.get('rolloff_events',[])) if isinstance(roll_events,dict) else roll_events
    if len(events_in)<2:raise ValueError('Need the actual self-roll and the collision-driven roll')
    summary=[];waves=[]
    x,y,height=gauge['x'],gauge['y'],gauge['height']
    for e in sorted(events_in,key=lambda r:float(r['water_entry'])):
        j=int(e['bunny'])-1
        other=e.get('partner')
        partner=None if other is None else int(other)-1
        wet=float(e['water_entry']);exit_t=float(e['support_exit'])
        began=e.get('collision_time') if partner is not None else e.get('onset')
        began=exit_t-.31 if began is None else min(float(began),exit_t)
        dry=int(np.argmin(abs(time-exit_t)));w=int(np.argmin(abs(time-wet)))
        last=e.get('submerged_time')
        finish=min(ts[-1],max(wet+.75,min(wet+1.20,float(last)+.20) if last is not None else wet+.80))
        start=max(0.,began-(.25 if partner is not None else .19))
        landing=rabbit[w,j]
        outward=unit(landing[:2]-frog[w,:2])
        along=np.array([-outward[1],outward[0]])
        if along[0]<0:along=-along
        # Pick the glass quarter looking across the roll and slightly back
        # toward the frog. This reveals the downward turn against clear water.
        towards=unit(.76*along+.61*outward)
        origin_xy=.65*landing[:2]+.35*frog[w,:2]
        eye=np.r_[origin_xy+4.70*towards,.57]
        free=np.flatnonzero((ts>=start)&(ts<=finish))
        for i in free:
            animal=smooth(rabbit[:,j],i)
            body=smooth(frog,i)
            progress=np.clip((ts[i]-exit_t)/max(wet+.60-exit_t,.5),0.,1.)
            progress=progress*progress*(3.-2.*progress)
            target=.74*animal+.26*body
            if partner is not None and ts[i]<(float(e.get('collision_time') or began)+.35):
                target=.56*animal+.31*smooth(rabbit[:,partner],i)+.13*body
            target[2]=(.81*animal[2]+.19*(body[2]+.23))+.035
            # Fix the physical viewpoint; only the aim and focal length follow
            # the actor from the supporting belly through the actual waterline.
            lens=51.-6.*progress
            fixed(tl,i,'struck_roll' if partner is not None else 'self_roll',eye,target,lens)
            tl['performer'][i]=j
        claimed[free]=True
        # Choose a near-wall crest or trough from the physical height history.
        candidates=[(abs(landing[0]-x[0]),0,0),(abs(landing[0]-x[-1]),0,-1),
                    (abs(landing[1]-y[0]),1,0),(abs(landing[1]-y[-1]),1,-1)]
        _,axis,side=min(candidates)
        edge=height[:,side,:] if axis==0 else height[:,:,side]
        coords=y if axis==0 else x
        near=np.flatnonzero(abs(coords-landing[1-axis])<.78)
        early=np.flatnonzero((time>=wet-.17)&(time<wet))
        late=np.flatnonzero((ts>=wet+.20)&(ts<=min(wet+2.1,ts[-1])))
        if len(early) and len(late) and len(near):
            baseline=np.mean(edge[early][:,near],axis=0)
            delta=edge[late][:,near]-baseline
            rr,cc=np.unravel_index(np.argmax(abs(delta)),delta.shape)
            peak=int(late[rr]);at=float(coords[near[cc]])
            wall=np.zeros(3);wall[axis]=(x if axis==0 else y)[side];wall[1-axis]=at;wall[2]=edge[peak,near[cc]]
            waves.append((peak,wall,axis,side,float(delta[rr,cc]),j))
        summary.append(dict(bunny=j+1,partner=other,onset=began,support_exit=exit_t,water_entry=wet,
                            camera_start=start,camera_end=finish))
    # Echo inserts never cut off either causally continuous roll.
    observations=[]
    for peak,wall,axis,side,amplitude,j in waves:
        direction=np.zeros(3);direction[axis]=1. if side==-1 else -1.
        tangent=np.zeros(3);tangent[1-axis]=1. if wall[1-axis]<0 else -1.
        frame_ids=np.arange(max(0,peak-6),min(N,peak+9))
        available=(~claimed[frame_ids])&(tl['shot'][frame_ids]=='wide')
        for release in stage['departure']:available&=abs(ts[frame_ids]-release)>.24
        runs=np.split(frame_ids[available],np.flatnonzero(np.diff(frame_ids[available])>1)+1)
        longest=max(runs,key=len)
        observations.append(dict(bunny=j+1,peak_frame=peak,wall_point=wall.tolist(),height_change=amplitude,
                                 used=len(longest)>=7))
        if len(longest)<7:continue
        fixed(tl,longest,'wall_wave',wall+2.45*direction+1.65*tangent+[0.,0.,1.10],
              wall-.66*direction+[0.,0.,.04],43.)
    # End with the complete episode: swimmers at depth and rabbits still
    # afloat on the frog remain in the same fixed observation window.
    ending=max(e['camera_end'] for e in summary)
    last_contact=max(e['first_contact'] or 0. for e in rows)
    ids=np.flatnonzero((ts>=max(ending+.1,last_contact+.46))&(tl['shot']!='wall_wave'))
    if len(ids):
        cloud=np.vstack((rabbit[-3].reshape(-1,3),frog[-3]+[0.,0.,.15]))
        centre=.5*(cloud.min(0)+cloud.max(0))
        centre[2]=min(centre[2],-.18)
        eye=centre+np.array([6.05,-2.08,1.25])
        fixed(tl,ids,'aftermath',eye,centre,43.)
    return tl,dict(rolls=summary,wall_observations=observations,deepest_loaded_frame=low,
                   loaded_centroid_z=float(frog[low,2]),start_centroid_z=float(origin[2]))


def run(args):
    with np.load(args.stage) as z:stage=dict(z)
    with np.load(args.contact) as z:contact=dict(z)
    with np.load(args.gauge) as z:gauge=dict(z)
    events=json.loads(args.events.read_text(encoding='utf8'))
    rolls=json.loads(args.rolls.read_text(encoding='utf8'))
    tl,report=director(stage,contact,events,rolls,gauge)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**tl)
    report.update(contact_sha256=stamp(args.contact),stage_sha256=stamp(args.stage),gauge_sha256=stamp(args.gauge),
                  roll_events_sha256=stamp(args.rolls),camera_sha256=stamp(args.output),frames=len(tl['time']))
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key,name in [('stage','cache/staging.npz'),('contact','cache/contact.npz'),('gauge','cache/water/water_gauges.npz'),
                     ('events','results/contact.json'),('rolls','results/rolloff_events.json'),('output','cache/camera.npz')]:
        p.add_argument('--'+key,type=Path,default=HERE/name)
    run(p.parse_args())
