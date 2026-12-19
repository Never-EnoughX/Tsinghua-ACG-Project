"""Recover physical toy release, leaf exit and belly events from the coupled trajectory."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import numpy as np
from dynamics.bunny_contact import G,HERE,matrix
from dynamics.lotus_contact import DROP_HEIGHT,DROP_XY,YAW

def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def summarize(track,leaf,out,base_summary=None):
    seed=json.loads(base_summary.read_text(encoding='utf8')) if base_summary and base_summary.is_file() else {}
    for old in ('initial_spin_world_rad_s','scene_landing_reference_xy'):seed.pop(old,None)
    with np.load(track) as solids,np.load(leaf) as plate:
        digest=sha(track)
        if str(plate['contact_sha256'])!=digest:raise ValueError('Lake and lotus exports use different motion hashes')
        sub=solids['rabbit_sub_time'];dt=float(np.median(np.diff(sub)))
        pose=solids['rabbit_sub_quat'];velocity=solids['rabbit_sub_velocity'];omega=solids['rabbit_sub_omega']
        center=solids['rabbit_sub_com'];nrm=solids['substep_normal_impulse'];nt=solids['substep_time']
        inertia=solids['bunny_inertia'];pairs=solids['pair_contact_log'];L=plate['leaf_contact_log']
        # Airborne figurines can brush a few spray cells before reaching the
        # belly. Integrate the actual measured angular impulses fed to the
        # mechanical half-steps when checking angular momentum conservation.
        pressure_log=track.with_name(track.stem+'_online_fluid.npz')
        if pressure_log.is_file():
            with np.load(pressure_log) as exchange:
                pressure_time=np.r_[0.,exchange['substep_end_time']]
                fluid_angular=np.concatenate((np.zeros((1,5,3)),np.cumsum(exchange['angular_impulse'],axis=0)))
        else:pressure_time=fluid_angular=None
        result=[]
        for j,release in enumerate(plate['leaf_spawn_time']):
            if not np.isfinite(release):continue
            # The row ending at release+dt contains one gravity integration
            # after initialization; invert that step to recover pre-drop data.
            i=int(np.argmin(abs(sub-(release+dt))))
            v0=velocity[i,j]-dt*G
            c0=center[i,j]-dt*v0-.5*dt*dt*G
            q0=pose[i,j];yaw=2*np.arctan2(q0[3],q0[0])
            hits=L[L[:,1]==j];b=np.flatnonzero(nrm[:,j]>1.e-6)
            combinations=pairs[((pairs[:,1]==j)|(pairs[:,2]==j))&(pairs[:,0]>=release)]
            rot=matrix(q0);world_L=(rot@inertia[j]@rot.T)@omega[i,j]
            ev=dict(id=j+1,scheduled_release_s=float(plate['spawn_time'][j]),release_from_rest_s=float(release),
                    initialization_world_com_m=c0.tolist(),initial_world_velocity_m_s=v0.tolist(),
                    initial_world_quaternion_wxyz=q0.tolist(),initial_yaw_rad=float(yaw),initial_world_angular_momentum_Nms=world_L.tolist(),
                    first_leaf_contact=float(hits[0,0]) if len(hits) else None,
                    last_leaf_contact=float(hits[-1,0]) if len(hits) else None,
                    last_leaf_com_m=plate['leaf_exit_com'][j].tolist(),last_leaf_world_velocity_m_s=plate['leaf_exit_velocity'][j].tolist(),
                    last_leaf_quaternion_wxyz=plate['leaf_exit_quat'][j].tolist(),last_leaf_world_angular_momentum_Nms=plate['leaf_exit_angular_momentum'][j].tolist(),
                    leaf_normal_impulse_Ns=float(hits[:,2].sum()),leaf_tangential_impulse_norm_sum_Ns=float(hits[:,12].sum()),
                    leaf_rabbit_net_impulse_Ns=hits[:,3:6].sum(axis=0).tolist(),leaf_equal_opposite_net_impulse_Ns=hits[:,6:9].sum(axis=0).tolist(),
                    maximum_local_blade_deflection_at_contact_m=float(abs(hits[:,13]).max()) if len(hits) else None,
                    first_belly_contact=float(nt[b[0]]) if len(b) else None,
                    last_belly_contact=float(nt[b[-1]]) if len(b) else None,
                    belly_normal_impulse_Ns=float(nrm[:,j].sum()),belly_positive_contact_steps=int(len(b)),
                    first_intertoy_contact=float(combinations[0,0]) if len(combinations) else None)
            same_initials=np.linalg.norm(c0[:2]-DROP_XY[j])<.0001 and abs(yaw-YAW[j])<.00001
            if same_initials:ev['specified_drop_height_above_local_leaf_m']=float(DROP_HEIGHT[j])
            if len(hits) and len(b):
                until=min(nt[b[0]],ev['first_intertoy_contact'] or np.inf)
                free=np.flatnonzero((sub>=hits[-1,0]+.9*dt)&(sub<until-1.e-8))
                if len(free):
                    angular=[]
                    for k in free:
                        r=matrix(pose[k,j]);angular.append(r@inertia[j]@r.T@omega[k,j])
                    ev['unobstructed_flight_duration_s']=float(until-hits[-1,0])
                    change=np.asarray(angular)-angular[0]
                    ev['flight_max_angular_momentum_change_Nms']=float(np.linalg.norm(change,axis=1).max())
                    if fluid_angular is not None:
                        applied=np.stack([np.interp(sub[free],pressure_time,fluid_angular[:,j,k]) for k in range(3)],axis=1)
                        applied-=applied[0].copy()
                        ev['flight_net_water_angular_impulse_Nms']=applied[-1].tolist()
                        ev['flight_max_angular_momentum_balance_residual_Nms']=float(np.linalg.norm(change-applied,axis=1).max())
            old=next((e for e in seed.get('events',[]) if e['id']==j+1),{})
            for key in ('separation','recontact','bounce_apex','airborne_world_rise','peak_relative_gap',
                        'first_contact_belly_weight','max_rotation_after_impact_degrees',
                        'tank_contact_microsteps','final_world_spin_rad_s'):
                if key in old:ev[key]=old[key]
            result.append(ev)
        seed.update(events=result,source_pose='Static release over the current moving triangular lotus surface.',
                    model='Closed Stanford six-DOF figurines, finite-element lotus membrane/plate and compliant petiole, elastic frog belly and rigid-body response, fluid boundary pressure and angular impulse.',
                    contact_archive_sha256=digest,leaf_archive_sha256=sha(leaf),
                    leaf_material_nodes=int(len(plate['leaf_rest_vertices'])),leaf_triangles=int(len(plate['leaf_triangles'])),
                    maximum_measured_toy_leaf_pair_impulse_residual_Ns=float(np.linalg.norm(L[:,3:6]+L[:,6:9],axis=1).max()),
                    actual_duration_s=float(sub[-1]),mechanical_steps_per_second=round(1/dt))
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(clean(seed),indent=2,allow_nan=False),encoding='utf8')
    return seed

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=HERE/'cache/contact.npz')
    cli.add_argument('--leaf',type=Path,default=HERE/'cache/lotus.npz')
    cli.add_argument('--base-summary',type=Path,default=HERE/'results/contact.json')
    cli.add_argument('--output',type=Path,default=HERE/'results/lotus_contact_events.json')
    args=cli.parse_args();summarize(args.source,args.leaf,args.output,args.base_summary)
