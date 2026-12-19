"""Account for expelled marker water deposited on the outside garden pot and nursery foliage."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.check_overflow import flight_position

def evaluate(cache,trim):
    a=dict(np.load(cache/'overflow.npz'))
    joined=dict(np.load(cache/'spill_contacts.npz'))
    with np.load(cache/'lotus.npz') as f:
        axis=f['time'];stems=f['leaf_stem'];rad=f['leaf_stem_radius'];blade=f['leaf_vertices']
    assert np.array_equal(a['ids'],joined['ids'])
    with np.load(HERE/'cache/plant_rest_render.npz') as file:
        xyz=file['vertices'];faces=file['faces'];tags=file['object_id'];names=file['names']
    fixed=tags>=2;fids=np.flatnonzero(fixed)
    tree=BVHTree.FromPolygons(xyz.tolist(),faces[fixed].tolist(),all_triangles=True)
    reasons=list(joined['reason']);ends=joined['contact_times'].copy();positions=joined['position'].copy()
    events=[];observation_dt=.0005;r=float(a['marker_radius'])
    static_min=xyz[faces[fixed]].min(axis=(0,1)) -r-.01
    static_max=xyz[faces[fixed]].max(axis=(0,1)) +r+.01
    nearest_stem=float('inf');stem_events=[]
    for j,rec in enumerate(a['events'].astype(float)):
        if a['side'][j]!=1:continue
        age=np.arange(0,ends[j]-rec[0],observation_dt)
        if not len(age):continue
        world=flight_position(rec,age)
        # West crossings travel farther west, away from the load-bearing blade.
        if np.any(world[:,0]>=blade[:,:,0].min()-.02):
            raise ValueError('An exterior arc also needs swept leaf-blade evaluation')
        # Use reconstructed moving tapered stem centreline for each ball position.
        times=age+rec[0];right=np.clip(np.searchsorted(axis,times),1,len(axis)-1);left=right-1
        k=np.clip((times-axis[left])/(axis[right]-axis[left]),0,1)
        C=stems[left]*(1-k)[:,None,None]+stems[right]*k[:,None,None]
        e=C[:,1:]-C[:,:-1];D=world[:,None]-C[:,:-1]
        t=np.clip((D*e).sum(-1)/np.maximum((e*e).sum(-1),1.e-12),0,1)
        gap=np.linalg.norm(D-t[:,:,None]*e,axis=-1)-((1-t)*rad[:-1]+t*rad[1:]+r)
        nearest_stem=min(nearest_stem,float(gap.min()))
        candidates=np.flatnonzero(((world>=static_min)&(world<=static_max)).all(axis=1))
        for i in candidates:
            xyz_hit,_,fid,dist=tree.find_nearest(world[i],r+.006)
            if xyz_hit is None or dist>r:continue
            lo=age[max(0,i-1)];hi=age[i]
            for _ in range(14):
                mid=(lo+hi)*.5
                hit,_,ff,dd=tree.find_nearest(flight_position(rec,mid),r+.006)
                if hit is not None and dd<=r:hi=mid;fid=ff
                else:lo=mid
            ends[j]=rec[0]+hi
            positions[j]=flight_position(rec,hi)
            reasons[j]=str(names[tags[fids[fid]]])
            events.append(dict(id=int(a['ids'][j]),time=float(ends[j]),target=reasons[j]))
            break
        st=gap[times<ends[j]]
        if st.size and st.min()<=0.:
            i=int(np.flatnonzero(st.min(axis=1)<=0.)[0]);seg=int(np.argmin(st[i]))
            def stem_gap(delay):
                tt=rec[0]+delay;hi=int(np.clip(np.searchsorted(axis,tt),1,len(axis)-1));lo=hi-1
                u=np.clip((tt-axis[lo])/(axis[hi]-axis[lo]),0,1)
                c=stems[lo,seg:seg+2]*(1-u)+stems[hi,seg:seg+2]*u
                x=flight_position(rec,delay);edge=c[1]-c[0]
                s=float(np.clip((x-c[0])@edge/(edge@edge),0,1))
                bv=((1-s)*(stems[hi,seg]-stems[lo,seg])+s*(stems[hi,seg+1]-stems[lo,seg+1]))/(axis[hi]-axis[lo])
                return np.linalg.norm(x-c[0]-s*edge)-r-((1-s)*rad[seg]+s*rad[seg+1]),s,bv
            lo=age[max(0,i-1)];hi=age[i]
            for _ in range(17):
                mid=(lo+hi)/2
                if stem_gap(mid)[0]<0.:hi=mid
                else:lo=mid
            _,s,bv=stem_gap(hi);ends[j]=rec[0]+hi;positions[j]=flight_position(rec,hi)
            reasons[j]='exterior petiole';events=[e for e in events if e['id']!=int(a['ids'][j])]
            velocity=rec[4:]+[0,0,-9.81*hi]
            J=(1000.*4*np.pi*r**3/3)*(velocity-bv)
            event=dict(id=int(a['ids'][j]),time=float(ends[j]),target=reasons[j],segment=seg,weight=s,
                       wetting_impulse_Ns=J.tolist())
            stem_events.append(event);events.append(event)
    if trim:
        np.savez_compressed(cache/'spill_contacts.npz',ids=a['ids'],contact_times=ends,position=positions,reason=reasons)
        m=json.loads((cache/'manifest.json').read_text())
        if events:
            changed={e['id']:e['time'] for e in events}
            visited={}
            for row in m['frames']:
                name=row['file']
                if name in visited:row['droplets']=visited[name];continue
                with np.load(cache/name) as z:data=dict(z)
                ids=data['drop_id'].astype(np.int64)-10000000
                keep=np.array([row['time']<changed.get(int(i),np.inf) for i in ids])
                if not keep.all():
                    for key in ('drops','radii','drop_axis','drop_aspect','drop_id','drop_external','drop_physical'):
                        if key in data:data[key]=data[key][keep]
                    temp=(cache/name).with_suffix('.incoming')
                    with temp.open('wb') as f:np.savez_compressed(f,**data)
                    temp.replace(cache/name)
                row['droplets']=len(data['drops']);visited[name]=row['droplets']
            (cache/'manifest.json').write_text(json.dumps(m,indent=2))
    report=dict(outflow_markers=len(a['ids']),west_markers=int((a['side']==1).sum()),
                exterior_stem_clearance_m=None if not np.isfinite(nearest_stem) else nearest_stem,
                first_deposition_events=events,exterior_stem_events=stem_events,flight_sampling_hz=1/observation_dt)
    if stem_events:
        from dynamics.lotus_geometry import stem_rest,topology
        nodes,ss,_=stem_rest();tip=nodes[-1]-nodes[-2];length=np.linalg.norm(np.diff(nodes,axis=0),axis=1).sum()
        Jtot=0.;Ltot=0.
        for ev in stem_events:
            seg=ev['segment'];s=ev['weight'];J=np.array(ev['wetting_impulse_Ns'])
            sf=ss[seg:seg+2];w=np.array([1-s,s])
            Jtot+=np.linalg.norm(J)*float(w@(sf**2*(3-2*sf)))
            Ltot+=np.linalg.norm(J)*float(w@abs(sf**2*(sf-1)))*length
        # Energy bounds for the least stiff / lightest component of the
        # actual rooted petiole coordinate set; peak motion occurs with no damping.
        rest,tri,*_=topology();span=float(np.linalg.norm(rest-rest[0],axis=1).max())
        report.update(exterior_generalized_translation_impulse_bound_Ns=Jtot,
            exterior_generalized_angular_impulse_bound_Nms=Ltot,
            exterior_tip_motion_bound_m=Jtot/np.sqrt(62*23500)+span*Ltot/np.sqrt(20*5400),
            exterior_coupling='External escaped markers deposit on first physical contact. This unrendered outflow load is recorded separately; only in-tank plant contact is fed into the coupled mechanics.')
    (cache/'plant_exterior_deposits.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--cache',type=Path,required=True);cli.add_argument('--trim',action='store_true')
    args=cli.parse_args(sys.argv[sys.argv.index('--')+1:]);evaluate(args.cache,args.trim)
