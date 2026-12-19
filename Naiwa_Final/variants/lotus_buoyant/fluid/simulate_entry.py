"""Solve the complete six-second glass-tank entry and preserve its exact restart."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import shutil
import time
import numpy as np
import taichi as ti

from fluid.replay_entry_water import HERE,Tank,TankBody,cuda,atomic_npz,finish_cuda
from fluid.bunny_water import save_json,surface_plane
from fluid.water_deep import extrapolate_incident_surface
from fluid.stable_sums import reconstruction,METHOD
from fluid.tank_bounds import RIM_HEIGHT,GLASS_THICKNESS,GALLERY_FLOOR,SIDE_NAMES
from fluid.water_plant_contact import PlantContact
from dynamics.lotus_contact import LotusSystem


def solve():
    cuda();opened=time.monotonic()
    out=HERE/'.work/entry_raw';index=out/'.density';index.mkdir(parents=True,exist_ok=True)
    public=HERE/'cache/entry_water';public.mkdir(parents=True,exist_ok=True)
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as f:sim=Tank(.045,dict(f),2.16,9.)
    volume=reconstruction(sim);body=TankBody()
    body.center_of_mass[0]+=.97
    body.velocity[0]=-.84
    leaf=LotusSystem();plant=PlantContact(sim,leaf.paint_state())
    leaf_frames=[];plant_hits=[];plant_J=[];plant_nodes=[];plant_liquid=[]
    z=sim.lo[2]+(np.arange(sim.shape[2])+.5)*sim.dx
    initial=np.ascontiguousarray(np.broadcast_to(np.maximum(-z/sim.dx,0)*body.gravity/192,sim.shape),dtype=np.float32)
    sim.pressure.from_numpy(initial);sim.scratch.from_numpy(initial)
    meta=json.loads((HERE/'cache/geometry/tank.json').read_text())
    meta={k:meta[k] for k in ('dx','mesh_spacing','mesh_origin','tank_half_extents','bottom','marker_volume','particles',
          'marker_spacing','fps','duration','substeps','pressure_iterations','density_ratio','exterior_motion')}
    meta.update(frames=145,grid=list(sim.shape),recording_air_top=sim.air_top,gpu=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
        wall_boundary='Zero normal MAC velocity and Neumann pressure. Tangential MAC velocities, preprojection velocities and valid interpolation weights reflect evenly into wall ghosts before divergence and after projection.')
    if sim.stable:meta['scatter_sum']=METHOD
    save_json(index/'run.json',meta)
    poses={k:[] for k in ('time','position','quaternion','velocity','angular_velocity','roll_deg','pitch_deg','immersed_volume','hull_bottom',
                            'measured_level_at_body','water_force','water_torque','incident_plane')}
    rows=[];wall=[];gauges=[];plane=np.zeros(3);active=False
    for i in range(145):
        for sub in range(8 if i else 0):
            for _ in range(2):leaf.step(1/384)
            body.step(1/192,lambda xy:plane[0]+xy@plane[1:])
            active=active or body.hull_bottom()<.16
            if active:
                sim.sim_time[None]=(i-1+(sub+1)/8)/24;sim.set_pose(body)
                plant.snapshot();sim.advance(1/192,body.gravity,52)
                blade,stem,hits,fluid=plant.collide(leaf.paint_state(),1/192)
                leaf.apply_external_nodal_impulses(blade);leaf.apply_external_stem_impulses(stem)
                plant_hits.append(hits);plant_J.append([blade.sum(0),stem.sum(0)]);plant_liquid.append(fluid)
                plant_nodes.append(np.r_[np.linalg.norm(blade,axis=1).sum(),np.linalg.norm(stem,axis=1).sum()])
                sim.record_limits()
            else:
                plant_hits.append([0,0]);plant_J.append(np.zeros((2,3)));plant_liquid.append(np.zeros(3));plant_nodes.append([0.,0.])
        leaf_frames.append(leaf.paint_state())
        gauge=sim.surface_gauge() if active else np.zeros(tuple(sim.wet_xy))
        if active:plane=surface_plane(extrapolate_incident_surface(sim,gauge,body))
        pos,q=body.pose();wall.append(sim.wall_diagnostics() if active else np.zeros((4,4)))
        gauges.append(gauge.astype('f'))
        for key,val in zip(poses,(i/24,pos,q,body.velocity,body.omega,*body.tilt(),body.immersed_volume,body.hull_bottom(),
                                 plane[0]+plane[1:]@pos[:2],body.last_water_force,body.last_water_torque,plane)):
            poses[key].append(np.array(val,copy=True))
        name=f'D{i:04d}.npz' if active or i==0 else 'D0000.npz'
        if name!='D0000.npz' or i==0:
            values=np.uint8(np.clip(np.rint(volume.sample()*255),0,255))
            atomic_npz(index/name,True,density=values)
        row=dict(index=i,time=i/24,density=name,position=pos.tolist(),quat=q.tolist())
        rows.append(row);save_json(index/f'state_{i:04d}.json',row)
        if i%24==0:print('Free-slip entry',i,'/ 144',round(time.monotonic()-opened,1),'s',flush=True)
    sides=sim.exit_side.to_numpy();ids=np.flatnonzero(sides);events=sim.exit_state.to_numpy()[ids]
    atomic_npz(out/'overflow.npz',True,ids=ids,side=sides[ids],events=events,marker_radius=sim.marker_radius,gallery_floor=GALLERY_FLOOR)
    args={k:np.stack(v) for k,v in poses.items()};args.update(volume=np.asarray(body.volume),immersed_fraction=np.asarray(poses['immersed_volume'])/body.volume)
    atomic_npz(out/'body_coupled.npz',True,**args)
    atomic_npz(out/'water_gauges.npz',True,x=sim.x,y=sim.y,time=args['time'],height=np.stack(gauges))
    atomic_npz(out/'wall_velocity.npz',True,time=args['time'],probes=np.stack(wall))
    atomic_npz(public/'lotus.npz',True,time=args['time'],leaf_triangles=leaf.faces,
               **{f'leaf_{key}':np.stack([p[key] for p in leaf_frames]) for key in leaf_frames[0] if key!='stem_radius'},
               leaf_stem_radius=leaf.stem_radius)
    atomic_npz(public/'plant_restart.npz',True,**leaf.get_state())
    atomic_npz(public/'plant_exchange.npz',True,time=np.arange(1,1153)/192,hits=plant_hits,
               body_impulse=plant_J,fluid_impulse=plant_liquid,sum_nodal_impulse_magnitudes=plant_nodes)
    atomic_npz(HERE/'.work/restart.npz',particles=sim.p.to_numpy(),velocities=sim.v.to_numpy(),pressure=sim.pressure.to_numpy(),
        scratch=sim.scratch.to_numpy(),exit_side=sides,exit_ids=ids,exit_events=events,gauge=gauges[-1])
    limits=sim.hist.to_numpy().tolist()
    names=('west_max_z','east_max_z','south_max_z','north_max_z','SW_max_z','SE_max_z','NW_max_z','NE_max_z','global_max_z','bottom_penetration','x_wall_penetration','y_wall_penetration')
    meta.update(wall_tops=dict.fromkeys(SIDE_NAMES,RIM_HEIGHT),wall_thickness=GLASS_THICKNESS,escaped_markers=len(ids),
                escaped_volume=len(ids)*sim.particle_volume,particle_boundary_limits=dict(zip(names,limits)),solve_seconds=time.monotonic()-opened)
    for name in ('body_coupled.npz','water_gauges.npz','wall_velocity.npz','overflow.npz'):shutil.copyfile(out/name,public/name)
    save_json(index/'run.json',meta);save_json(index/'frames.json',rows);save_json(out/'solver.json',meta)
    print('Saved exact free-slip entry and checkpoint.',flush=True);finish_cuda()


if __name__=='__main__':solve()
