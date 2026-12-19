"""Dry contact fixture. The integrated film supplies the frog, water and other solids."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np

from dynamics import bunny_contact as base
from dynamics import rotating_contact as rigid
from dynamics.lotus_contact import LotusSystem,HERE,HUB,SHEET_KG_M2,BENDING_NM,TENSION_N_M


def run(out,count=5,seconds=9.5,mass_factor=1.,dt=1/384,first_drop=None,resolution=None):
    leaf=LotusSystem(resolution=resolution)
    if first_drop is not None:leaf.drop_xy[0]=first_drop[:2];leaf.yaw[0]=first_drop[2]
    initial=leaf.paint_state()
    reference=HERE/'cache/lotus_reference.npz'
    if not resolution and not reference.exists():
        np.savez_compressed(reference,leaf_rest=leaf.rest_vertices,leaf_triangles=leaf.faces,
                            leaf_vertices=initial['vertices'],leaf_velocity=initial['velocity'],
                            leaf_stem_nodes=initial['stem'],leaf_stem_radius=leaf.stem_radius,
                            r=leaf.radii,theta=leaf.theta,hub=initial['hub'])
    rigid.configure_scene()
    model=rigid.RigidSimulation();skin=model.belly()
    toys=model.toys(skin,base.TankBody().mass,mass_factor=mass_factor)[:count]
    frames=[];events=[{} for _ in toys]
    def take(t):
        surface=leaf.paint_state()
        frames.append((t,surface['vertices'].copy(),surface['stem'].copy(),
                       [a.p.copy() for a in toys],[a.q.copy() for a in toys],[a.v.copy() for a in toys],
                       [a.center.copy() for a in toys],[a.omega.copy() for a in toys],[a.active for a in toys]))
    take(0)
    for i in range(round(seconds/dt)):
        t=i*dt;leaf.step(dt)
        for j,toy in enumerate(toys):
            leaf.advance_toy(toy,t,dt);J=leaf.contact(toy,dt,t+dt)
            if J>0:
                events[j].update(last_location=toy.center.tolist(),last_velocity=toy.v.tolist(),last_time=t+dt)
            if np.isfinite(leaf.last[j]) and toy.center[2]<.64 and 'below_abdomen_height' not in events[j]:
                events[j]['below_abdomen_height']=dict(t=t+dt,com=toy.center.tolist(),velocity=toy.v.tolist())
        if (i+1)%16==0:take(t+dt)
    vals=dict(zip(('time','leaf_vertices','leaf_stem_nodes','bunny_pos','bunny_quat','bunny_velocity',
                   'bunny_com','bunny_angular_velocity','bunny_visible'),[np.array(z) for z in zip(*frames)]))
    audit=leaf.dump_audit();ledger=audit['leaf_contact_log']
    for j,e in enumerate(events):
        rows=ledger[ledger[:,1]==j]
        if len(rows):
            e.update(first_contact=float(rows[0,0]),normal_impulse_Ns=float(rows[:,2].sum()),
                     initial_contact_world=rows[0,9:12].tolist(),
                     contact_bend_m=float(abs(rows[:,13]).max()),duration_s=float(rows[-1,0]-rows[0,0]))
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,**vals,**audit,bunny_mass=np.array([a.mass for a in toys]))
    stats=dict(events=events,root_motion_m=leaf.max_hub_travel,maximum_local_bend_m=leaf.max_bend,
               mass_factor=mass_factor,blade_area_m2=leaf.material_description()['triangulated_surface_area_m2'],
               blade_mass_kg=float(leaf.mass.sum()),area_density_kg_m2=SHEET_KG_M2,
               material=leaf.material_description(),
               equivalent_bending_rigidity_Nm=BENDING_NM,equivalent_membrane_tension_N_m=TENSION_N_M,
               max_paired_impulse_residual_Ns=float(np.linalg.norm(ledger[:,3:6]+ledger[:,6:9],axis=1).max()) if len(ledger) else None)
    out.with_suffix('.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=5)
    p.add_argument('--seconds',type=float,default=9.5);p.add_argument('--mass-factor',type=float,default=1.)
    p.add_argument('--first-drop',nargs=3,type=float,metavar=('X','Y','YAW'))
    p.add_argument('--resolution',nargs=2,type=int,metavar=('RADIAL','ANGULAR'))
    args=p.parse_args();run(args.out,args.count,args.seconds,args.mass_factor,first_drop=args.first_drop,resolution=args.resolution)
