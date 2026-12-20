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
from dynamics.pressure_body import advance_body, report_volume, GlassContact
from dynamics.body_deep import quat_product, spin
from fluid.pressure_faces import DT, SWEEPS, FROG, PressureFaces
from fluid.gap_pressure import TrappedFilms


class EntryTank(Tank):
    def __init__(self, *args):
        super().__init__(*args)
        self.films = TrappedFilms(self)

    def pressure_solve(self, iterations):
        self.films.separate()
        return super().pressure_solve(iterations)


def solve(x=1.735, y=-.03, vx=-.98, vy=.035, roll=14., pitch=2.):
    cuda();opened=time.monotonic()
    out=HERE/'.work/entry_raw';index=out/'.density';index.mkdir(parents=True,exist_ok=True)
    public=HERE/'cache/entry_water';public.mkdir(parents=True,exist_ok=True)
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as f:sim=EntryTank(.045,dict(f),2.16,9.)
    traction = PressureFaces(sim)
    pending = np.zeros(6)
    measured, applied, wet_faces = [], [], []
    volume=reconstruction(sim);body=TankBody()
    with np.load(HERE/'cache/geometry/skin_surface.npz') as skin:
        body.glass = GlassContact(skin['points'])
    # Initial pose and velocity only. No trajectory targets or post-entry resets.
    body.center_of_mass[:2] = [x, y]
    body.velocity[:2] = [vx, vy]
    body.quaternion = quat_product(spin([0.,np.deg2rad(roll),0.]),spin([np.deg2rad(pitch),0.,0.]))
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
    meta.update(coupling='MAC face pressure impulse and moment about frog COM, applied on the next fluid step. Immersion is diagnostic only.',
                initial_com=body.center_of_mass.tolist(),initial_velocity=body.velocity.tolist(),
                initial_orientation=body.quaternion.tolist())
    if sim.stable:meta['scatter_sum']=METHOD
    save_json(index/'run.json',meta)
    poses={k:[] for k in ('time','position','quaternion','velocity','angular_velocity','roll_deg','pitch_deg','immersed_volume','hull_bottom',
                            'measured_level_at_body','water_force','water_torque','incident_plane')}
    rows=[];wall=[];gauges=[];plane=np.zeros(3);active=False
    for i in range(145):
        for sub in range(8 if i else 0):
            for _ in range(2):leaf.step(1/384)
            applied.append(advance_body(body, DT, pending))
            active=active or body.hull_bottom()<.16
            if active:
                sim.sim_time[None]=(i-1+(sub+1)/8)/24;sim.set_pose(body)
                plant.snapshot();sim.advance(DT,body.gravity,SWEEPS)
                loads, counts = traction.read(body.gravity)
                pending = loads[FROG].copy()
                wet_faces.append(counts[FROG])
                blade,stem,hits,fluid=plant.collide(leaf.paint_state(),1/192)
                leaf.apply_external_nodal_impulses(blade);leaf.apply_external_stem_impulses(stem)
                plant_hits.append(hits);plant_J.append([blade.sum(0),stem.sum(0)]);plant_liquid.append(fluid)
                plant_nodes.append(np.r_[np.linalg.norm(blade,axis=1).sum(),np.linalg.norm(stem,axis=1).sum()])
                sim.record_limits()
            else:
                wet_faces.append(0)
                plant_hits.append([0,0]);plant_J.append(np.zeros((2,3)));plant_liquid.append(np.zeros(3));plant_nodes.append([0.,0.])
            measured.append(pending.copy())
        leaf_frames.append(leaf.paint_state())
        gauge=sim.surface_gauge() if active else np.zeros(tuple(sim.wet_xy))
        if active:plane=surface_plane(extrapolate_incident_surface(sim,gauge,body))
        report_volume(body, plane)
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
        if i%6==0:
            print('Pressure entry',i,'/ 144',round(time.monotonic()-opened,1),'s',
                  'pos',pos.round(3),'v',body.velocity.round(3),'tilt',body.tilt().round(2),
                  'bottom',round(body.hull_bottom(),3),'wet',round(body.immersed_volume/body.volume,3),flush=True)
    sides=sim.exit_side.to_numpy();ids=np.flatnonzero(sides);events=sim.exit_state.to_numpy()[ids]
    atomic_npz(out/'overflow.npz',True,ids=ids,side=sides[ids],events=events,marker_radius=sim.marker_radius,gallery_floor=GALLERY_FLOOR)
    args={k:np.stack(v) for k,v in poses.items()};args.update(volume=np.asarray(body.volume),immersed_fraction=np.asarray(poses['immersed_volume'])/body.volume)
    atomic_npz(out/'body_coupled.npz',True,**args)
    atomic_npz(public/'frog_pressure.npz',True,time=np.arange(1,len(measured)+1)*DT,
               measured=measured,applied=applied,wet_faces=wet_faces,initial=np.zeros(6))
    atomic_npz(out/'water_gauges.npz',True,x=sim.x,y=sim.y,time=args['time'],height=np.stack(gauges))
    atomic_npz(out/'wall_velocity.npz',True,time=args['time'],probes=np.stack(wall))
    atomic_npz(public/'lotus.npz',True,time=args['time'],leaf_triangles=leaf.faces,
               **{f'leaf_{key}':np.stack([p[key] for p in leaf_frames]) for key in leaf_frames[0] if key!='stem_radius'},
               leaf_stem_radius=leaf.stem_radius)
    atomic_npz(public/'plant_restart.npz',True,**leaf.get_state())
    atomic_npz(public/'plant_exchange.npz',True,time=np.arange(1,1153)/192,hits=plant_hits,
               body_impulse=plant_J,fluid_impulse=plant_liquid,sum_nodal_impulse_magnitudes=plant_nodes)
    atomic_npz(HERE/'.work/restart.npz',particles=sim.p.to_numpy(),velocities=sim.v.to_numpy(),pressure=sim.pressure.to_numpy(),
        scratch=sim.scratch.to_numpy(),exit_side=sides,exit_ids=ids,exit_events=events,gauge=gauges[-1],
        frog_pending=pending)
    limits=sim.hist.to_numpy().tolist()
    names=('west_max_z','east_max_z','south_max_z','north_max_z','SW_max_z','SE_max_z','NW_max_z','NE_max_z','global_max_z','bottom_penetration','x_wall_penetration','y_wall_penetration')
    meta.update(wall_tops=dict.fromkeys(SIDE_NAMES,RIM_HEIGHT),wall_thickness=GLASS_THICKNESS,escaped_markers=len(ids),
                escaped_volume=len(ids)*sim.particle_volume,particle_boundary_limits=dict(zip(names,limits)),solve_seconds=time.monotonic()-opened)
    for name in ('body_coupled.npz','water_gauges.npz','wall_velocity.npz','overflow.npz'):shutil.copyfile(out/name,public/name)
    meta.update(frog_glass_contacts=body.glass.contacts,max_glass_correction_m=body.glass.max_correction)
    save_json(index/'run.json',meta);save_json(index/'frames.json',rows);save_json(out/'solver.json',meta)
    print('Saved exact free-slip entry and checkpoint.',flush=True);finish_cuda()


if __name__=='__main__':solve()
