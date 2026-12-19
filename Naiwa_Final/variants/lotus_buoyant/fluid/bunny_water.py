"""Continue the glass-tank PIC/FLIP solve from the acquired entry checkpoint."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import time

import numpy as np
import taichi as ti

from fluid.replay_entry_water import HERE, Tank, TankBody, atomic_npz, cuda, finish_cuda
from fluid.water_deep import ReconstructionGrid, extrapolate_incident_surface
from fluid.tank_bounds import SIDE_NAMES, RIM_HEIGHT, GLASS_THICKNESS, GALLERY_FLOOR
from dynamics.body_deep import matrix


def save_json(path, result):
    temp=path.with_suffix(".incoming")
    temp.write_text(json.dumps(result),encoding="utf8")
    for attempt in range(50):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.04)


def restore(sim, checkpoint):
    with np.load(checkpoint) as saved:
        sim.p.from_numpy(saved["particles"])
        sim.v.from_numpy(saved["velocities"])
        sim.exit_side.from_numpy(saved["exit_side"])
        events=np.zeros((sim.n,7),np.float32)
        previous=saved["exit_events"].copy()
        if "prefix_frame" not in saved:previous[:,0]-=6.
        else:sim.hist.from_numpy(saved["limits"])
        events[saved["exit_ids"]]=previous
        sim.exit_state.from_numpy(events)
        for key,field in (("pressure",sim.pressure),("scratch",sim.scratch)):
            values=saved[key]
            field.from_numpy(np.ascontiguousarray(values[:,:,:sim.shape[-1]]))
        if np.any(saved["particles"][saved["exit_side"]==0,2]>sim.air_top-.15):
            raise ValueError("The physical replay needs a taller air domain")
        return saved["gauge"].copy()


def physical_prefix(track,last):
    h=hashlib.sha256()
    with np.load(track) as a:
        end=a["time"][last]
        high=a["rabbit_sub_time"] if "rabbit_sub_time" in a else np.empty(0)
        for key in ("time","position","quaternion","velocity","angular_velocity","belly_grid_x","belly_grid_y",
                    "belly_grid_height","belly_grid_delta","bunny_radius","bunny_visible","bunny_com","bunny_pos",
                    "bunny_quat","bunny_velocity","bunny_angular_velocity","rabbit_sub_time","rabbit_sub_com",
                    "rabbit_sub_pos","rabbit_sub_quat","rabbit_sub_velocity","rabbit_sub_omega"):
            if key not in a:continue
            v=a[key]
            if key.startswith('rabbit_sub_'):v=v[high<=end+1e-8]
            elif key in ("time","position","quaternion","velocity","angular_velocity","belly_grid_delta","bunny_visible",
                         "bunny_com","bunny_pos","bunny_quat","bunny_velocity","bunny_angular_velocity"):v=v[:last+1]
            h.update(key.encode());h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def save_prefix(path,sim,gauge,frame,track):
    sides=sim.exit_side.to_numpy();ids=np.flatnonzero(sides)
    atomic_npz(path,particles=sim.p.to_numpy(),velocities=sim.v.to_numpy(),pressure=sim.pressure.to_numpy(),
        scratch=sim.scratch.to_numpy(),exit_side=sides,exit_ids=ids,exit_events=sim.exit_state.to_numpy()[ids],
        limits=sim.hist.to_numpy(),gauge=gauge,prefix_frame=np.asarray(frame),
        prefix_digest=np.asarray(physical_prefix(track,frame)))


def body_at_end():
    body=TankBody()
    with np.load(HERE/"cache/entry_water/body_coupled.npz") as previous:
        body.quaternion=previous["quaternion"][-1].copy()
        R=matrix(body.quaternion)
        body.center_of_mass=previous["position"][-1]+R@body.local_com
        body.omega=previous["angular_velocity"][-1].copy()
        body.angular_momentum=R@body.inertia@R.T@body.omega
        body.velocity=previous["velocity"][-1].copy()
        last_plane=previous["incident_plane"][-1].copy()
    return body, last_plane


def set_recorded(body,track,frame,u,frame_dt):
    # Cubic Hermite interpolation of the COM. Match velocities at the ends
    # of every video interval rather than timing the FLIP obstacle by frame.
    k=frame-1
    q0,q1=track["quaternion"][k:k+2]
    p0=track["position"][k]+matrix(q0)@body.local_com
    p1=track["position"][frame]+matrix(q1)@body.local_com
    v0,v1=track["velocity"][k:k+2]
    a=2*u**3-3*u*u+1; b=u**3-2*u*u+u
    c=1-a; d=u**3-u*u
    body.center_of_mass=a*p0+b*frame_dt*v0+c*p1+d*frame_dt*v1
    body.velocity=(6*u*u-6*u)*(p0-p1)/frame_dt+(3*u*u-4*u+1)*v0+(3*u*u-2*u)*v1
    if q0@q1<0:
        q1=-q1
    body.quaternion=(1-u)*q0+u*q1
    body.quaternion/=np.linalg.norm(body.quaternion)
    body.omega=(1-u)*track["angular_velocity"][k]+u*track["angular_velocity"][frame]


def surface_plane(fit):
    z=fit(np.array([[0.,0.],[1.,0.],[0.,1.]]))
    return np.r_[z[0],z[1:]-z[0]]


def solve(args):
    cuda()
    body,plane=body_at_end()
    track=None
    if args.track:
        driver_digest=hashlib.sha256(args.track.read_bytes()).hexdigest()
        with np.load(args.track) as record:
            track={key:record[key] for key in ("time","position","quaternion","velocity","angular_velocity")}
            if "bunny_com" in record:
                for key in ("bunny_pos","bunny_com","bunny_radius","bunny_quat","bunny_visible","bunny_velocity","bunny_angular_velocity"):
                    track[key]=record[key]
                if "rabbit_sub_time" in record:
                    for key in ("rabbit_sub_time","rabbit_sub_pos","rabbit_sub_quat","rabbit_sub_com","rabbit_sub_velocity","rabbit_sub_omega"):
                        track[key]=record[key]
        times=np.asarray(track["time"])
        if abs(times[0])>1e-7 or np.max(np.abs(np.diff(times)-1/24))>1e-6:
            raise ValueError("Expected trajectory starting at zero with 24 frames/s")
    else:
        times=np.arange(round(args.seconds*24)+1)/24.
    with np.load(HERE/"cache/geometry/skin_sdf.npz") as field:
        geometry=dict(field)
    belly=None
    if track is None:
        sim=Tank(.045,geometry,2.16,args.air_top)
    else:
        from fluid.belly_fluid import BellyMap,BellyTank
        belly=BellyMap(args.track,geometry)
        if "bunny_com" in track:
            from fluid.rotating_water_solids import RotatingTank
            with np.load(HERE/"cache/bunny_fluid_skin.npz") as s:
                scan=dict(s)
            sim=RotatingTank(.045,geometry,2.16,args.air_top,belly,scan,track["bunny_radius"])
            sim.prepare_rabbit_poses(track)
        else:
            sim=BellyTank(.045,geometry,2.16,args.air_top,belly)
    ck=args.resume if args.resume else args.checkpoint
    first=0
    if args.resume:
        with np.load(ck) as f:
            last=int(f["prefix_frame"])
            if physical_prefix(args.track,last)!=str(f["prefix_digest"]):
                raise ValueError("The rigid/body/belly FLIP boundary prefix changed, so this checkpoint cannot be reused")
        first=last+1
    gauge=restore(sim,ck)
    volume=ReconstructionGrid(sim) if args.surface else None
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    archive=json.loads((HERE/"cache/geometry/tank.json").read_text(encoding="utf8"))
    retained=("dx","mesh_spacing","mesh_origin","tank_half_extents","bottom","marker_volume","marker_spacing",
              "fps","substeps","pressure_iterations","density_ratio","exterior_motion")
    info={key:archive[key] for key in retained}
    info.update(frames=len(times),duration=float(times[-1]),grid=sim.shape,recording_air_top=sim.air_top,
                particles=sim.n,branch="five bunny loads" if track else "unloaded float",replay_start_time=6.,
                gpu=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
                solid="Original Naiwa mesh SDF, six-degree-of-freedom body pose and local moving belly skin.",
                coupling="Submerged volume and drag sampled from the simulated incident free surface act on the body. Translation, angular velocity and separately measured local deformation rate drive solid boundary velocities in the 3D pressure projection. Loaded contact and fluid are advanced by partitioned replay, with the incident field from the preceding fluid pass.")
    if track is not None:
        if driver_digest!=hashlib.sha256(args.track.read_bytes()).hexdigest():
            raise RuntimeError("Coupled pose file was replaced during solver initialization")
        info["contact_sha256"]=driver_digest
        info["belly_grid_spacing"]=[float(belly.spacing),float(belly.spacing)]
        info["belly_local_depth"]=float(belly.depth)
        if "rabbit_sub_time" in track:
            info["rigid_samples_per_second"]=round(1/np.median(np.diff(track["rabbit_sub_time"])))
    if volume:
        density=output/".density"
        density.mkdir(exist_ok=True)
        info.update(mesh_spacing=float(volume.step),mesh_origin=volume.origin.tolist())
        save_json(density/'run.json',info)
    result={k:[] for k in ("time","position","quaternion","velocity","angular_velocity","incident_plane","measured_level_at_body")}
    rabbit_solids=track is not None and "bunny_com" in track
    rabbit_ps=[];rabbit_torque=[];rabbit_faces=[];rabbit_depth=[];rabbit_deep=[]
    rows=[]; gauges=[]; start=time.monotonic()
    if args.resume:
        with np.load(output/"body_coupled.npz") as f:
            result={k:list(f[k][:first]) for k in result}
        with np.load(output/"water_gauges.npz") as f:gauges=list(f["height"][:first])
        if rabbit_solids:
            with np.load(output/"rabbit_pressure.npz") as f:
                rabbit_ps,rabbit_torque,rabbit_faces,rabbit_depth,rabbit_deep=(
                    list(f[k][:first]) for k in ("impulse","angular_impulse","wet_faces","max_marker_depth","markers_deeper_than_one_mm"))
        if volume:rows=[json.loads((density/f'state_{i:04d}.json').read_text(encoding='utf8')) for i in range(first)]
        plane=result["incident_plane"][-1]
        print(f"Resuming after verified physical frame {last} of {len(times)-1}",flush=True)
    # Use the identical pressure projection and physical step as the entry.
    for f in range(first,len(times)):
        t=times[f]
        if rabbit_solids:
            sim.impulse.fill(0.);sim.moment.fill(0.);sim.faces_wet.fill(0)
            sim.depth_residual.fill(0.);sim.deep_markers.fill(0)
        if f:
            if belly is not None:
                sim.d0.from_numpy(belly.delta[f-1])
                sim.d1.from_numpy(belly.delta[f])
            for sub in range(8):
                u=(sub+1)/8
                if track is None:
                    body.step(1/192,lambda xy:plane[0]+xy@plane[1:])
                else:
                    set_recorded(body,track,f,u,1/24)
                    sim.interpolate_belly(u,24.)
                if rabbit_solids:
                    sim.set_rabbits(f,sub)
                sim.sim_time[None]=times[f-1]+u/24
                sim.set_pose(body)
                sim.advance(1/192,body.gravity,52)
                if rabbit_solids and args.strict_rabbit_contact:sim.resolve_wet_creased_markers()
                sim.record_limits()
                if rabbit_solids:sim.sample_rabbit_pressure(body.gravity/192)
            if rabbit_solids:sim.sample_marker_clearance()
            gauge=sim.surface_gauge()
            plane=surface_plane(extrapolate_incident_surface(sim,gauge,body))
        pos,q=body.pose()
        for name,val in zip(result,(t,pos,q,body.velocity,body.omega,plane,plane[0]+plane[1:]@pos[:2])):
            result[name].append(np.array(val,copy=True))
        gauges.append(gauge.astype(np.float32))
        if rabbit_solids:
            rabbit_ps.append(sim.impulse.to_numpy());rabbit_torque.append(sim.moment.to_numpy())
            rabbit_faces.append(sim.faces_wet.to_numpy())
            rabbit_depth.append(sim.depth_residual.to_numpy());rabbit_deep.append(sim.deep_markers.to_numpy())
        if volume:
            name=f"D{f:04d}.npz"
            # Preserve the exact released seam snapshot. Future samples come
            # directly from the replayed liquid, including all residual waves.
            if f==0 and (HERE/".work/entry_raw/.density/D0144.npz").exists():
                import shutil
                shutil.copyfile(HERE/".work/entry_raw/.density/D0144.npz",density/name)
            else:
                values=np.uint8(np.clip(np.rint(volume.sample()*255),0,255))
                atomic_npz(density/name,True,density=values)
            rows.append(dict(index=f,time=float(t),density=name,position=pos.tolist(),quat=q.tolist()))
            # Each published state has a unique name. A live mesh worker can
            # read it without ever holding open a file the GPU must replace.
            save_json(density/f'state_{f:04d}.json',rows[-1])
        if f%24==0:
            print(f"{info['branch']}: {f}/{len(times)-1}, {time.monotonic()-start:.0f}s",flush=True)
            if rabbit_solids and f:
                early=output/".pressure"
                early.mkdir(exist_ok=True)
                atomic_npz(early/f"step_{f:04d}.npz",True,time=times[:f+1],impulse=np.stack(rabbit_ps),
                           angular_impulse=np.stack(rabbit_torque),wet_faces=np.stack(rabbit_faces),
                           max_marker_depth=np.stack(rabbit_depth),markers_deeper_than_one_mm=np.stack(rabbit_deep))
    if args.save_checkpoint:save_prefix(args.save_checkpoint,sim,gauge,len(times)-1,args.track)
    result={key:np.stack(v) for key,v in result.items()}
    atomic_npz(output/"body_coupled.npz",True,**result)
    atomic_npz(output/"water_gauges.npz",True,x=sim.x,y=sim.y,time=times,height=np.stack(gauges))
    if rabbit_solids:
        atomic_npz(output/"rabbit_pressure.npz",True,time=times,
                   impulse=np.stack(rabbit_ps),angular_impulse=np.stack(rabbit_torque),wet_faces=np.stack(rabbit_faces),
                   max_marker_depth=np.stack(rabbit_depth),markers_deeper_than_one_mm=np.stack(rabbit_deep))
        info["bunny_solid_method"]="Five full scan signed-distance colliders with moving linear and angular boundaries, providing prescribed wet-rabbit velocity to pressure faces and excluding liquid markers from all five toys. Per-frame water pressure impulses/torques on the toys are recorded independently."
        info["simultaneous_wet_crease_projection"]=args.strict_rabbit_contact
    sides=sim.exit_side.to_numpy()
    ids=np.flatnonzero(sides)
    events=sim.exit_state.to_numpy()[ids]
    atomic_npz(output/"overflow.npz",True,ids=ids,side=sides[ids],events=events,
               marker_radius=np.asarray(sim.marker_radius),gallery_floor=np.asarray(GALLERY_FLOOR))
    limits=sim.hist.to_numpy().tolist()
    info.update(solve_seconds=time.monotonic()-start,wall_tops=dict.fromkeys(SIDE_NAMES,RIM_HEIGHT),
                wall_thickness=GLASS_THICKNESS,escaped_markers=len(ids),escaped_volume=len(ids)*sim.particle_volume,
                newly_escaped=int((events[:,0]>0).sum()),
                particle_boundary_limits=dict(zip(("west_max_z","east_max_z","south_max_z","north_max_z","SW_max_z","SE_max_z","NW_max_z","NE_max_z","global_max_z","bottom_penetration","x_wall_penetration","y_wall_penetration"),limits)))
    if max(limits[-3:])>1e-5 or limits[8]>sim.air_top-.12:
        raise RuntimeError(f"Liquid exceeded physical domain: {limits}")
    save_json(output/"solver.json",info)
    if volume:
        save_json(density/"run.json",info)
        save_json(density/"frames.json",rows)
    print(f"Saved {output}: {info['solve_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=HERE/".work/restart.npz")
    cli.add_argument("--track",type=Path)
    cli.add_argument("--seconds",type=float,default=10.5)
    cli.add_argument("--air-top",type=float,default=4.5)
    cli.add_argument("--surface",action="store_true")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--save-checkpoint",type=Path)
    cli.add_argument("--resume",type=Path)
    cli.add_argument("--strict-rabbit-contact",action="store_true")
    solve(cli.parse_args())
    finish_cuda()
