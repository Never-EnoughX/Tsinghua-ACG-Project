"""Advance the current moving body, elastic belly, five rabbits and glass-tank FLIP together."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import pickle
import shutil
import time

import numpy as np
import taichi as ti

from fluid.bunny_water import save_json,body_at_end,surface_plane
from fluid.belly_fluid import BellyMap
from fluid.replay_entry_water import HERE,atomic_npz,cuda,finish_cuda
from fluid.rotating_water_solids import RotatingTank
from dynamics.body_deep import matrix
from fluid.water_deep import extrapolate_incident_surface
from fluid.stable_sums import reconstruction,METHOD
from fluid.tank_bounds import SIDE_NAMES,RIM_HEIGHT,GLASS_THICKNESS,GALLERY_FLOOR
from fluid.water_plant_contact import PlantContact
from fluid.pressure_faces import DT, SWEEPS, FROG, PressureFaces, UNIT
from dynamics.pressure_body import SkinTransfer


def restore(sim, path):
    """Keep occupied cells and particles intact when extending the air region."""
    with np.load(path) as saved:
        particles, sides = saved['particles'], saved['exit_side']
        if np.any(particles[sides==0,2] > sim.air_top-.15):
            raise ValueError('Use a taller air domain for this checkpoint')
        sim.p.from_numpy(particles)
        sim.v.from_numpy(saved['velocities'])
        sim.exit_side.from_numpy(sides)
        events = np.zeros((sim.n,7), np.float32)
        previous = saved['exit_events'].copy()
        if 'prefix_frame' not in saved:
            previous[:,0] -= 6.
        else:
            sim.hist.from_numpy(saved['limits'])
        events[saved['exit_ids']] = previous
        sim.exit_state.from_numpy(events)
        for key,field in (('pressure',sim.pressure), ('scratch',sim.scratch)):
            values = saved[key]
            if values.shape[:2] != sim.shape[:2]:
                raise ValueError('Checkpoint grid and tank dimensions disagree')
            nz = sim.shape[-1]
            if values.shape[-1] < nz:
                values = np.pad(values, ((0,0),(0,0),(0,nz-values.shape[-1])))
            field.from_numpy(np.ascontiguousarray(values[:,:,:nz]))
        return saved['gauge'].copy()


class LiveGlassWater:
    def __init__(self,pose,template,checkpoint,out,seconds,surface=True,resume=None,air_top=4.5):
        cuda()
        with np.load(HERE/'cache/geometry/skin_sdf.npz') as file:geom=dict(file)
        with np.load(HERE/'cache/bunny_fluid_skin.npz') as file:scan=dict(file)
        with np.load(template) as reference:
            for k in ('belly_grid_x','belly_grid_y','belly_grid_height'):
                if k in pose and not np.allclose(reference[k],pose[k],rtol=0,atol=2e-6):
                    raise ValueError(f'Mechanical and liquid reference skin disagree at {k}')
        self.map=BellyMap(template,geom)
        if not 4.5 <= air_top <= 9.:
            raise ValueError('Online air height must fit the 9 m entry domain')
        self.sim=RotatingTank(.045,geom,2.16,air_top,self.map,scan,np.asarray(pose['bunny_radius']))
        self.traction = PressureFaces(self.sim, online=True)
        self.transfer = SkinTransfer(pose, geom)
        self.frog_measured, self.frog_applied, self.frog_faces = [], [], []
        self.mode_J, self.tissue_J = [], []
        self.initial_frog = None
        if resume:
            with np.load(resume/'liquid.npz') as wet:
                if 'entry_final_impulse' in wet:
                    self.initial_frog = wet['entry_final_impulse'].copy()
        if self.initial_frog is None:
            with np.load(checkpoint) as wet:
                if 'frog_pending' not in wet:
                    raise ValueError('Regenerate the entry using pressure integration before continuing')
                self.initial_frog = wet['frog_pending'].copy()
        self.plant=PlantContact(self.sim,self.leaf_pose(pose))
        self.plant_hits=[];self.plant_liquid_J=[];self.plant_body_J=[];self.plant_nodal_totals=[]
        self.gauge=restore(self.sim,resume/'liquid.npz' if resume else checkpoint)
        self.body,self.plane=body_at_end()
        self.reconstruction=reconstruction(self.sim) if surface else None
        self.out=out;out.mkdir(parents=True,exist_ok=True)
        self.density=out/'.density';self.rows=[]
        self.steps=0;self.start=time.monotonic()
        self.timed_from=0
        self.body_rows={k:[] for k in ('time','position','quaternion','velocity','angular_velocity','incident_plane','measured_level_at_body')}
        self.gauges=[];self.wall=[];self.J=[];self.T=[];self.faces=[];self.depth=[];self.count=[]
        self.received_J=[];self.received_T=[];self.received_time=[]
        self.frameJ=np.zeros((5,3));self.frameT=np.zeros((5,3));self.frameW=np.zeros(5,dtype=int)
        self.render_J=[];self.render_T=[];self.render_faces=[]
        opening=json.loads((HERE/'cache/geometry/tank.json').read_text(encoding='utf8'))
        keys=('dx','mesh_spacing','mesh_origin','tank_half_extents','bottom','marker_volume','marker_spacing','fps',
              'substeps','pressure_iterations','density_ratio','exterior_motion')
        self.meta={k:opening[k] for k in keys}
        self.meta.update(frames=round(seconds*24)+1,duration=seconds,particles=self.sim.n,replay_start_time=6.,
            grid=self.sim.shape,recording_air_top=self.sim.air_top,gpu=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
            solid='Rendered frog shape with locally deforming belly and five closed rotating Stanford rabbit scans.',
            coupling='Frog and rabbits share 192 Hz moving-face pressure integration. Two 384 Hz mechanical steps share each previous impulse. Pressure also loads the elastic belly via transpose interpolation. The incident plane is diagnostic for the frog.',
            branch='simultaneously advancing free-rotation rabbits and water',simultaneous_wet_crease_projection=True,
            belly_grid_spacing=[self.map.spacing]*2,belly_local_depth=self.map.depth,rigid_samples_per_second=384)
        if self.sim.stable:self.meta['scatter_sum']=METHOD
        if self.reconstruction:
            self.density.mkdir(exist_ok=True)
            self.meta.update(mesh_spacing=float(self.reconstruction.step),mesh_origin=self.reconstruction.origin.tolist())
        if resume:
            self.restore_history(resume,pose)
        else:self.capture(pose,0)

    def checkpoint(self,folder,state):
        folder.mkdir(parents=True,exist_ok=True)
        sim=self.sim;sides=sim.exit_side.to_numpy();ids=np.flatnonzero(sides)
        atomic_npz(folder/'liquid.npz',particles=sim.p.to_numpy(),velocities=sim.v.to_numpy(),
            pressure=sim.pressure.to_numpy(),scratch=sim.scratch.to_numpy(),exit_side=sides,
            exit_ids=ids,exit_events=sim.exit_state.to_numpy()[ids],limits=sim.hist.to_numpy(),
            gauge=self.gauge,prefix_frame=np.array(self.steps//8),entry_final_impulse=self.initial_frog)
        with (folder/'mechanics.pkl').open('wb') as stream:pickle.dump(state,stream,protocol=5)
        histories=['frog_measured','frog_applied','frog_faces','mode_J','tissue_J',
                   'gauges','wall','J','T','faces','depth','count','received_J','received_T','received_time',
                   'render_J','render_T','render_faces','plant_hits','plant_liquid_J','plant_body_J','plant_nodal_totals']
        atomic_npz(folder/'history.npz',True,**{k:np.asarray(getattr(self,k)) for k in histories},
                   **{f'body_{k}':np.asarray(v) for k,v in self.body_rows.items()})
        save_json(folder/'ready.json',dict(steps=self.steps,raw=str(self.out.resolve()),has_surface=bool(self.reconstruction),
                                          stable_sums=self.sim.stable))

    def restore_history(self,folder,pose):
        record=json.loads((folder/'ready.json').read_text(encoding='utf8'))
        if record.get('stable_sums',False)!=self.sim.stable:
            raise ValueError('The restarted fluid and the saved prefix must use the same accumulation mode')
        self.steps=record['steps'];self.timed_from=self.steps;self.set_body(pose)
        if abs(pose['time']-self.steps/192)>1e-8:raise ValueError('Restart clocks differ')
        with np.load(folder/'history.npz') as f:
            if any(k not in f or len(f[k]) != self.steps for k in
                   ('frog_measured','frog_applied','frog_faces','mode_J','tissue_J')):
                raise ValueError('Missing or incomplete frog pressure history')
            for k in f:
                if k.startswith('body_'):self.body_rows[k[5:]]=list(f[k])
                else:setattr(self,k,list(f[k]))
        self.plane=self.body_rows['incident_plane'][-1]
        if self.reconstruction:
            if not record['has_surface']:raise ValueError('The checkpoint has no rendered liquid prefix')
            original=Path(record['raw'])/'.density'
            for frame in range(self.steps//8+1):
                item=f'state_{frame:04d}.json'
                row=json.loads((original/item).read_text(encoding='utf8'));self.rows.append(row)
                for file in (item,row['density']):
                    a=original/file;b=self.density/file
                    if a.resolve()==b.resolve():continue
                    if b.exists():
                        if a.read_bytes()!=b.read_bytes():raise ValueError(f'Unrelated existing simulation state {b}')
                    else:
                        try:os.link(a,b)
                        except OSError:shutil.copyfile(a,b)
            # Raw triangulations are immutable. A subsequent mesher verifies
            # their exact rigid/belly prefix digest against the new complete
            # trajectory before including them.
            old_mark=original.parent/'.mesh_prefix.json'
            if old_mark.is_file() and original.parent.resolve()!=self.out.resolve():
                stamp=json.loads(old_mark.read_text(encoding='utf8'))
                if len(stamp['rows'])<=self.steps//8+1:
                    for row in stamp['rows']:
                        a=original.parent/row['file'];b=self.out/row['file']
                        if b.exists():continue
                        try:os.link(a,b)
                        except OSError:shutil.copyfile(a,b)
                    save_json(self.out/'.mesh_prefix.json',stamp)

    def set_body(self,p):
        self.body.quaternion=np.asarray(p['quaternion'])
        self.body.omega=np.asarray(p['angular_velocity'])
        self.body.velocity=np.asarray(p['velocity'])
        self.body.center_of_mass=np.asarray(p['position'])+matrix(self.body.quaternion)@self.body.local_com
        self.sim.set_pose(self.body)

    @staticmethod
    def leaf_pose(p):
        return {k:p['leaf_'+k] for k in ('vertices','stem')}

    def pending_load(self, skin):
        if self.steps == 0:
            return self.initial_frog, np.zeros_like(skin.v), np.zeros_like(skin.dv)
        return self.frog_measured[-1], self.mode_J[-1], self.tissue_J[-1]

    def step(self,p,leaf,skin):
        sim=self.sim
        self.steps+=1
        if abs(float(p['time'])-self.steps/192)>1e-7:
            raise ValueError(f'Liquid and mechanical clocks differ at step {self.steps}')
        self.set_body(p)
        d=self.map.sample(p['belly_grid_delta'])*self.map.live_support
        vel=self.map.sample(p['belly_grid_velocity'])*self.map.live_support
        if np.min(d)<-self.map.depth+.01:raise ValueError('Invalid inverted belly layer')
        sim.d1.from_numpy(d);sim.d0.from_numpy(d-vel/192)
        sim.interpolate_belly(1.,192.)
        sim.upload_rabbits(p['bunny_pos'],p['bunny_com'],p['bunny_velocity'],p['bunny_angular_velocity'],
                          np.array([matrix(q) for q in p['bunny_quat']]),np.asarray(p['bunny_visible']))
        sim.sim_time[None]=self.steps/192
        self.plant.snapshot();sim.advance(DT,self.body.gravity,SWEEPS)
        blade,stem,hits,fluid=self.plant.collide(self.leaf_pose(p),1/192)
        leaf.apply_external_nodal_impulses(blade);leaf.apply_external_stem_impulses(stem)
        self.plant_hits.append(hits);self.plant_liquid_J.append(fluid)
        self.plant_body_J.append([blade.sum(0),stem.sum(0)])
        self.plant_nodal_totals.append([np.linalg.norm(blade,axis=1).sum(),np.linalg.norm(stem,axis=1).sum()])
        sim.resolve_wet_creased_markers()
        sim.record_limits()
        loads, counts = self.traction.read(self.body.gravity)
        self.frog_measured.append(loads[FROG].copy())
        self.frog_faces.append(counts[FROG])
        modes, local = self.transfer.generalized(skin, self.traction.skin.to_numpy()*UNIT)
        self.mode_J.append(modes)
        self.tissue_J.append(local)
        J,T,faces = loads[:FROG,:3].copy(), loads[:FROG,3:].copy(), counts[:FROG].copy()
        if not np.isfinite(J).all() or not np.isfinite(T).all():raise FloatingPointError('Nonfinite fluid impulse')
        self.J.append(J);self.T.append(T);self.faces.append(faces)
        self.frameJ+=J;self.frameT+=T;self.frameW+=faces
        if self.steps%8==0:
            sim.depth_residual.fill(0.);sim.deep_markers.fill(0)
            sim.sample_marker_clearance()
            self.gauge=sim.surface_gauge()
            self.plane=surface_plane(extrapolate_incident_surface(sim,self.gauge,self.body))
            self.capture(p,self.steps//8)
        return J,T

    def capture(self,p,frame):
        t=float(p['time']);pos=np.asarray(p['position']);q=np.asarray(p['quaternion'])
        values=(t,pos,q,p['velocity'],p['angular_velocity'],self.plane,self.plane[0]+self.plane[1:]@pos[:2])
        for key,val in zip(self.body_rows,values):self.body_rows[key].append(np.array(val,copy=True))
        self.gauges.append(self.gauge.copy())
        if frame:self.wall.append(self.sim.wall_diagnostics())
        else:
            with np.load(HERE/'cache/entry_water/wall_velocity.npz') as stats:self.wall.append(stats['probes'][-1])
        self.render_J.append(self.frameJ.copy());self.render_T.append(self.frameT.copy());self.render_faces.append(self.frameW.copy())
        self.frameJ.fill(0);self.frameT.fill(0);self.frameW.fill(0)
        self.depth.append(self.sim.depth_residual.to_numpy());self.count.append(self.sim.deep_markers.to_numpy())
        if self.reconstruction:
            name=f'D{frame:04d}.npz';dest=self.density/name
            opening=HERE/'.work/entry_raw/.density/D0144.npz'
            if frame==0 and opening.exists():shutil.copyfile(opening,dest)
            else:
                values=np.uint8(np.clip(np.rint(self.reconstruction.sample()*255),0,255))
                atomic_npz(dest,True,density=values)
            row=dict(index=frame,time=t,density=name,position=pos.tolist(),quat=q.tolist())
            self.rows.append(row);save_json(self.density/f'state_{frame:04d}.json',row)
        if frame%12==0:
            print('Online frame',frame,'seconds',round(time.monotonic()-self.start,1),
                  'pos',pos.round(3),'tilt',self.body.tilt().round(2),
                  'min belly',round(float(p['belly_grid_delta'].min()),4),flush=True)

    def receive(self,state):
        self.frog_applied.append(state.applied_body.copy())
        self.received_J.append(np.array(state.last_applied_impulse,copy=True))
        self.received_T.append(np.array(state.last_applied_angular_impulse,copy=True))
        self.received_time.append(self.steps/192+1/192)

    def finish(self,track,exchange):
        sim=self.sim
        times=np.array(self.body_rows['time'])
        digest=hashlib.sha256(track.read_bytes()).hexdigest()
        atomic_npz(self.out/'body_coupled.npz',True,**{k:np.asarray(v) for k,v in self.body_rows.items()})
        atomic_npz(self.out/'water_gauges.npz',True,x=sim.x,y=sim.y,time=times,height=np.stack(self.gauges))
        atomic_npz(self.out/'wall_velocity.npz',True,time=times,probes=np.stack(self.wall))
        atomic_npz(self.out/'plant_exchange.npz',True,time=np.arange(1,self.steps+1)/192,hits=self.plant_hits,
                   body_impulse=self.plant_body_J,fluid_impulse=self.plant_liquid_J,sum_nodal_impulse_magnitudes=self.plant_nodal_totals)
        atomic_npz(self.out/'rabbit_pressure.npz',True,time=times,impulse=np.stack(self.render_J),angular_impulse=np.stack(self.render_T),
                   wet_faces=np.stack(self.render_faces),max_marker_depth=np.stack(self.depth),markers_deeper_than_one_mm=np.stack(self.count))
        m=np.arange(1,self.steps,dtype=float)/192
        atomic_npz(exchange.with_name(exchange.stem+'_frog.npz'),True,
                   time=np.arange(1,self.steps+1)*DT, initial=self.initial_frog,
                   measured=self.frog_measured,applied=self.frog_applied,wet_faces=self.frog_faces,
                   modal_impulse=self.mode_J,tissue_impulse=self.tissue_J,contact_sha256=np.asarray(digest))
        atomic_npz(exchange,True,time=m,measured_time=m,applied_time=np.asarray(self.received_time[1:]),wet_faces=np.stack(self.faces[:-1]),
                   measured_impulse=np.stack(self.J[:-1]),measured_angular_impulse=np.stack(self.T[:-1]),
                   applied_impulse=np.stack(self.received_J[1:]),applied_angular_impulse=np.stack(self.received_T[1:]),
                   terminal_measured_time=np.asarray(self.steps/192),terminal_measured_impulse=self.J[-1],
                   terminal_measured_angular_impulse=self.T[-1],contact_sha256=np.asarray(digest))
        sides=sim.exit_side.to_numpy();ids=np.flatnonzero(sides);events=sim.exit_state.to_numpy()[ids]
        atomic_npz(self.out/'overflow.npz',True,ids=ids,side=sides[ids],events=events,
                   marker_radius=np.asarray(sim.marker_radius),gallery_floor=np.asarray(GALLERY_FLOOR))
        limits=sim.hist.to_numpy().tolist()
        names=('west_max_z','east_max_z','south_max_z','north_max_z','SW_max_z','SE_max_z','NW_max_z','NE_max_z',
               'global_max_z','bottom_penetration','x_wall_penetration','y_wall_penetration')
        self.meta.update(contact_sha256=digest,solve_seconds=time.monotonic()-self.start,wall_tops=dict.fromkeys(SIDE_NAMES,RIM_HEIGHT),
            pressure_film_model='Sealed single-layer liquid components have no pressure degree of freedom. Keep all markers and moving-solid contacts.',
            pressure_film_cell_steps=sim.trapped_films.total_cell_steps,
            pressure_film_first_step=self.timed_from+1,
            wall_thickness=GLASS_THICKNESS,escaped_markers=len(ids),escaped_volume=len(ids)*sim.particle_volume,
            newly_escaped=int((events[:,0]>0).sum()),particle_boundary_limits=dict(zip(names,limits)),
            timed_physical_interval_seconds=[self.timed_from/192,self.steps/192])
        if max(limits[-3:])>1e-5 or limits[8]>sim.air_top-.12:raise ValueError('Water left the vertical or wall domain')
        save_json(self.out/'solver.json',self.meta)
        if self.reconstruction:
            save_json(self.density/'run.json',self.meta);save_json(self.density/'frames.json',self.rows)


def run(args):
    from dynamics.online_bunnies import OnlineBunnies
    if not 0<args.seconds or abs(args.seconds*24-round(args.seconds*24))>1e-6:
        raise ValueError('Choose a positive duration ending on a 24 fps frame')
    if args.resume:
        # Generated locally for the matching mechanical implementation. This
        # optional checkpoint is not part of the redistributable project.
        with (args.resume/'mechanics.pkl').open('rb') as stream:state=pickle.load(stream)
        from dynamics.rotating_contact import configure_scene
        configure_scene()
        from dynamics.lotus_contact import DROP_XY,DROP_HEIGHT,YAW,START
        for j,toy in enumerate(state.toys):
            if not toy.active:
                state.leaf.drop_xy[j]=DROP_XY[j];state.leaf.drop_height[j]=DROP_HEIGHT[j]
                state.leaf.yaw[j]=YAW[j];state.leaf.spawn_time[j]=START[j];state.spawn[j]=START[j]
    else:state=OnlineBunnies()
    if args.no_rabbits:
        if any(t.active for t in state.toys):raise ValueError('Cannot suppress a rabbit after contact')
        state.leaf.spawn_time.fill(1.e6);state.spawn.fill(1.e6)
    if args.refresh_unloaded_material:
        if not args.resume:raise ValueError('Material refresh only applies to a pre-impact restart')
        state.restore_unloaded_material()
    if args.omit_fifth:
        from dynamics import bunny_contact
        if state.toys[4].active:raise ValueError('Omit the fifth rabbit only before its release')
        bunny_contact.DEPARTURE[4]=1.e6
        state.leaf.spawn_time[4]=1.e6
        state.spawn[4]=1.e6
    if args.disable_pair:
        a,b=args.disable_pair
        if not (1<=a<=5 and 1<=b<=5 and a!=b):raise ValueError('Choose two distinct rabbit IDs from 1 to 5')
        state.model.disabled_pair=tuple(sorted((a-1,b-1),reverse=True))
    water=LiveGlassWater(state.pose(),args.reference,args.checkpoint,args.output,args.seconds,not args.no_surface,args.resume,
                         air_top=getattr(args,'air_top',4.5))
    J,T=(water.J[-1],water.T[-1]) if water.steps else (np.zeros((5,3)),np.zeros((5,3)))
    checkpoint_steps={frame*8 for frame in args.checkpoint_frames}
    for _ in range(water.steps,round(192*args.seconds)):
        p=state.advance(water.plane.copy(),J,T,frog_load=water.pending_load(state.skin))
        water.receive(state)
        J,T=water.step(p,state.leaf,state.skin)
        if water.steps in checkpoint_steps:water.checkpoint(args.output/f'.restart_F{water.steps//8:04d}',state)
    if args.no_rabbits:
        atomic_npz(args.track,True,time=np.asarray(water.body_rows['time']),unloaded=np.asarray(True))
    else:state.save(args.track)
    water.finish(args.track,args.exchange)
    finish_cuda()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reference',type=Path,default=HERE/'cache/pressure_predictor.npz')
    cli.add_argument('--checkpoint',type=Path,default=HERE/'.work/restart.npz')
    cli.add_argument('--output',type=Path,default=HERE/'.work/spin_final')
    cli.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    cli.add_argument('--exchange',type=Path,default=HERE/'cache/pressure_exchange.npz')
    cli.add_argument('--seconds',type=float,default=10.5)
    cli.add_argument('--air-top',type=float,default=4.5,help='MAC grid height above water (m), up to 9 for higher spray')
    cli.add_argument('--no-surface',action='store_true')
    cli.add_argument('--no-rabbits',action='store_true',help='Matched no-rabbit comparison; frog and wet deformable leaf still evolve')
    cli.add_argument('--checkpoint-frames',type=int,nargs='*',default=[])
    cli.add_argument('--resume',type=Path)
    cli.add_argument('--refresh-unloaded-material',action='store_true')
    cli.add_argument('--omit-fifth',action='store_true',help='Matched fluid control with only the first four rabbits')
    cli.add_argument('--disable-pair',nargs=2,type=int,metavar=('A','B'),help='Control that omits only a single rabbit pair contact response')
    run(cli.parse_args())
