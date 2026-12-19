"""Measure the loaded liquid against the unloaded tank and both glass/solid boundaries."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np

HERE=Path(__file__).resolve().parents[1]
from geometry.wet_skin import interp
from dynamics.body_deep import matrix
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT


def filtered(h):
    # The pressure grid places the 3D gauge in cell-height increments.
    # A short spatial average measures coherent changes on the wall.
    for axis in (1,2):
        pad=[(0,0)]*3; pad[axis]=(2,2)
        g=np.pad(h,pad,mode="edge")
        h=sum(w*np.take(g,np.arange(h.shape[axis])+i,axis=axis)
              for i,w in enumerate((1,4,6,4,1)))/16.
    return h


def event_times(impulse, times):
    return [int(np.flatnonzero(impulse[:,j]>.001)[0]) for j in range(5)]


def pressure_budget(track,raw):
    with np.load(track) as states, np.load(raw/"rabbit_pressure.npz") as press:
        times=states["time"]; masses=states["bunny_mass"]
        impulse=press["impulse"]; moment=press["angular_impulse"]
        estimates=[]
        for j,n in enumerate(event_times(states["contact_impulse"],times)):
            duration=times[-1]-times[n-1]
            after=impulse[n:,j]
            weight=masses[j]*9.81
            mech=states["contact_impulse"][n:,j].sum()
            vertical=after[:,2].sum()
            absolute=np.linalg.norm(after,axis=1).sum()
            tail=(times>times[-1]-1.) & (times>times[0])
            tail_weight=tail.sum()*weight/24.
            water_support=float(impulse[tail,j,2].sum()/tail_weight)
            tail_peak_contact=float(states["contact_impulse"][tail,j].max())
            tank_floor_steps=int(states["tank_contact_steps"][tail,j,0].sum())
            estimates.append(dict(bunny=j+1,mass_kg=float(masses[j]),
                duration_after_impact_s=float(duration),weight_N=float(weight),
                sum_weight_impulse_Ns=float(weight*duration),sum_belly_normal_impulse_Ns=float(mech),
                vector_pressure_impulse_Ns=after.sum(axis=0).tolist(),
                summed_pressure_magnitude_Ns=float(absolute),
                net_vertical_pressure_over_weight=float(vertical/(weight*duration)),
                summed_pressure_magnitude_over_belly_contact=float(absolute/max(mech,1e-9)),
                largest_frame_pressure_over_frame_weight=float(np.linalg.norm(after,axis=1).max()*24/weight),
                upward_pressure_peak_Ns=float(after[:,2].max()),water_torque_impulse_Nms=moment[n:,j].sum(axis=0).tolist(),
                final_second_vertical_pressure_over_weight=water_support,
                final_second_water_force_mean_N=float(impulse[tail,j,2].sum()*24/tail.sum()),
                final_second_peak_belly_normal_impulse_Ns=tail_peak_contact,
                final_second_floor_contact_steps=tank_floor_steps,
                sum_absolute_angular_impulse_Nms=float(np.linalg.norm(moment[n:,j],axis=1).sum()),
                wet_video_intervals=int(np.sum(press["wet_faces"][:,j]>0)),
                max_marker_penetration_m=float(press["max_marker_depth"][:,j].max()),
                peak_markers_deeper_than_one_mm=int(press["markers_deeper_than_one_mm"][:,j].max())))
    return estimates


def audit(raw,water,track,four_only):
    manifest=water/"manifest.json"
    manifest_bytes=manifest.read_bytes()
    manifest_hash=hashlib.sha256(manifest_bytes).hexdigest()
    meta=json.loads(manifest_bytes)
    contact_hash=hashlib.sha256(track.read_bytes()).hexdigest()
    if meta["contact_sha256"]!=contact_hash:
        raise ValueError("The water manifest belongs to another motion archive")
    spec=json.loads((raw/".density/run.json").read_text(encoding="utf8"))
    with np.load(track) as record:
        actors=dict(record)
    if spec['contact_sha256']!=contact_hash:
        raise ValueError("Raw fluid and the recorded solid motion do not match")
    with np.load(water/"water_gauges.npz") as loaded:
        h=np.asarray(loaded["height"],dtype=float); x,y=loaded["x"],loaded["y"]; t=loaded["time"]
    unloaded=HERE/"cache/unloaded/water_gauges.npz"
    with np.load(unloaded) as control:
        if not all(np.array_equal(control[name],v) for name,v in [('x',x),('y',y),('time',t)]):
            raise ValueError("The empty tank reference uses a different grid or clock")
        control_h=np.asarray(control["height"],dtype=float)
    if (len(t)!=len(actors['time']) or not np.allclose(t,actors['time'],atol=1.e-6,rtol=0)
            or len(t)!=len(meta['frames']) or control_h.shape!=h.shape
            or not np.isfinite(h).all() or not np.isfinite(control_h).all()):
        raise ValueError("Incomplete gauge clocks or optical release")
    with np.load(water/"body_coupled.npz") as body:
        realized=body["incident_plane"]
    offsets=np.array([[0.,0.],[-.65,0.],[.65,0.],[0.,-1.0],[0.,1.0]])
    dplane=realized-actors["incident_plane"]
    probe_xy=actors["position"][:,None,:2]+offsets[None,:,:]
    feedback_error=dplane[:,0,None]+np.einsum('fpi,fi->fp',probe_xy,dplane[:,1:3])
    loaded_h=filtered(h); baseline=filtered(control_h)
    xx,yy=np.meshgrid(x,y,indexing="ij")
    xbody,ybody=actors["position"][0,:2]
    # Outside the actor's projected hull. No interior water-gauge columns
    # (where the first solid voxel can be well below the surface) enter QA.
    ellipse=((xx-xbody)/1.15)**2+((yy-ybody)/1.82)**2
    bulk=(ellipse>1.)&(loaded_h.min(axis=0)>-.5)&(baseline.min(axis=0)>-.5)
    walls={"west":xx<-HALF_X+.14,"east":xx>HALF_X-.14,
           "south":yy<-HALF_Y+.14,"north":yy>HALF_Y-.14}
    near=bulk & (ellipse<1.85)
    dh=loaded_h-baseline
    rms=lambda d:np.sqrt(np.mean(d*d,axis=1))
    wall_delta={side:rms(dh[:,mask&bulk]) for side,mask in walls.items()}
    far_rms=rms(dh[:,bulk]); near_rms=rms(dh[:,near])
    with np.load(HERE/"cache/entry_water/water_gauges.npz") as opening:
        prior=filtered(opening["height"][-25:].astype(float))
    natural=rms(np.diff(prior[:,bulk],axis=0))
    seam=float(np.mean((loaded_h[1,bulk]-loaded_h[0,bulk])**2)**.5)
    events=event_times(actors["contact_impulse"],t)
    rows=[]
    for j,n in enumerate(events):
        until=events[j+1] if j<4 else len(t)
        k=n+np.argmax(near_rms[n:until])
        rows.append(dict(bunny=j+1,first_hit=float(t[n]),window_ends=float(t[until-1]),
                         near_max_rms=float(near_rms[k]),near_peak_time=float(t[k]),
                         bulk_max_rms=float(far_rms[n:until].max()),
                         wall_peak_loaded_minus_unloaded_rms={s:float(z[n:until].max()) for s,z in wall_delta.items()},
                         global_mean_height_change=float(dh[until-1,bulk].mean())))
    fifth_only=None
    if four_only and four_only.is_file():
        with np.load(four_only) as ref:
            if not np.array_equal(t,ref["time"]) or not np.array_equal(x,ref["x"]) or not np.array_equal(y,ref["y"]):
                raise ValueError("The four-rabbit control uses a different space/time grid")
            four=ref["height"].astype(float)
        # Read the actual checkpoint from the counterfactual run. Fluid
        # atomics can diverge once the two independent integrations resume.
        branch=json.loads((four_only.parent/'solver.json').read_text(encoding='utf8'))
        start,end=branch['timed_physical_interval_seconds']
        shared_end=int(np.argmin(abs(t-start)))
        first_spawn=np.flatnonzero(actors['bunny_visible'][:,4])[0]
        if (abs(t[shared_end]-start)>1.e-6 or abs(t[-1]-end)>1.e-6
                or not events[3]<=shared_end<first_spawn<=events[4]):
            raise ValueError('Four-figure control must branch after the fourth impact and before the fifth release')
        # The published F0000 gauge is the archived entry seam. The remaining
        # pre-branch samples must be bit-identical down to individual cells.
        if not np.isfinite(four).all() or not np.array_equal(h[1:shared_end+1],four[1:shared_end+1]):
            raise ValueError("The four-only comparison does not start from identical first four impacts")
        single=loaded_h-filtered(four)
        first_hit=events[-1]
        def response(mask):
            values=rms(single[:,mask])
            peak=first_hit+int(np.argmax(values[first_hit:]))
            return dict(pre_hit_rms_max=float(values[shared_end+1:first_hit].max()),
                        after_hit_rms_peak=float(values[peak]),peak_time_s=float(t[peak]),
                        final_rms=float(values[-1]))
        fifth_only=dict(checkpoint_frame=shared_end,identical_prior_advanced_gauges=shared_end,
                        control_gauges_sha256=hashlib.sha256(four_only.read_bytes()).hexdigest(),
                        fifth_release_frame=int(first_spawn),
                        fifth_first_contact_s=float(t[first_hit]),near_character=response(near),open_water=response(bulk),
                        walls={k:response(mask&bulk) for k,mask in walls.items()},
                        method="Full three-dimensional coupled branches from the identical four-bunny state; control withholds only rabbit five. The pre-impact divergence includes CUDA transfer nondeterminism.")
    # Check actual transformed bunny surface against raw marker occupancy.
    # Sample every mesh vertex inside the tank, regardless of height; FLIP
    # density at exactly occupied solids may include sub-cell kernel support.
    with np.load(HERE/"cache/scan_closed.npz") as src:scan=src["vertices"].astype(float)
    counts=np.zeros(5,dtype=int); wet=np.zeros(5,dtype=int); maxrho=np.zeros(5)
    worst=None; wall_over=0.; floor_gap=np.inf; penetration=np.inf; nframes=0
    origin=np.asarray(spec["mesh_origin"]); spacing=spec["mesh_spacing"]
    frame_hashes={};floor_corrections=[];wall_join_max=0.;shared_counts=[];edge_counts=[]
    for i,row in enumerate(meta["frames"]):
        frame_hashes[row["file"]]=hashlib.sha256((water/row["file"]).read_bytes()).hexdigest()
        if row.get("bottom_contact_adjusted_vertices",0):
            floor_corrections.append(dict(frame=i,vertices=row["bottom_contact_adjusted_vertices"],
                                          largest_original_depth=row["bottom_contact_max_preclip_depth"]))
        with np.load(water/row["file"]) as mesh:
            verts=mesh["vertices"]
            wall_over=max(wall_over,float(np.max(abs(verts[:,:2])-[HALF_X,HALF_Y])))
            floor_gap=min(floor_gap,float(np.min(verts[:,2])-BOTTOM))
            top=mesh['wall_top_index'];shared=top>=0
            shared_counts.append(mesh['wall_shared_points']);edge_counts.append(mesh['wall_contact_edges'])
            wall_join_max=max(wall_join_max,float(np.linalg.norm(mesh['wall_vertices'][shared]-verts[top[shared]],axis=1).max(initial=0.)))
            if min(shared_counts[-1])<2 or min(edge_counts[-1])<1 or wall_join_max>.00001:
                raise ValueError(f'Open physical contact line at frame {i}')
        if "minimum_skin_signed_distance" in row and i:
            penetration=min(penetration,float(row["minimum_skin_signed_distance"]))
        points=[]; indexes=[]
        for j,r in enumerate(actors["bunny_radius"]):
            if not actors["bunny_visible"][i,j]:continue
            q=actors["bunny_quat"][i,j]; pos=actors["bunny_pos"][i,j]
            world=(scan@matrix(q).T)*r+pos
            keep=np.all(np.abs(world[:,:2])<[HALF_X,HALF_Y],axis=1)
            if keep.any():points.append(world[keep]);indexes.append(np.full(keep.sum(),j))
        if not points:continue
        nframes+=1
        with np.load(raw/".density"/f"D{i:04d}.npz") as stored:
            density=stored["density"]
        points=np.concatenate(points); indexes=np.concatenate(indexes)
        value=interp(density,(points-origin)/spacing)/255
        highest=int(np.argmax(value))
        if worst is None or value[highest]>worst["value"]:
            worst=dict(frame=i,time=float(t[i]),bunny=int(indexes[highest])+1,value=float(value[highest]),position=points[highest].tolist())
        for j in range(5):
            v=value[indexes==j]
            if len(v):
                counts[j]+=len(v); wet[j]+=int((v>=.46).sum());maxrho[j]=max(maxrho[j],v.max())
    first=water/meta["frames"][0]["file"]; previous=HERE/"cache/entry_water/F0144.npz"
    if first.read_bytes()!=previous.read_bytes() or wall_over>1.e-5 or floor_gap< -1.e-5:
        raise ValueError("Discontinuous fluid seam or out-of-tank surface")
    if manifest.read_bytes()!=manifest_bytes or hashlib.sha256(track.read_bytes()).hexdigest()!=contact_hash:
        raise ValueError("The water manifest or motion archive changed during the audit")
    return dict(
        method="Two full three-dimensional Taichi PIC/FLIP runs begin from one checkpoint. Loaded minus unloaded gauges are spatially averaged over five grid cells before RMS. Each interval includes all preceding loads and reflected waves. Units are world-space distances.",
        frames=len(t),particle_count=meta["particles"],gpu=meta["gpu"],
        reference_gauges_sha256=hashlib.sha256(unloaded.read_bytes()).hexdigest(),
        reference_hash=hashlib.sha256(previous.read_bytes()).hexdigest(),
        first_surface_matches_entry=first.read_bytes()==previous.read_bytes(),
        first_advanced_wave_rms=seam,
        preceding_second_wave_increment_median_rms=float(np.median(natural)),
        preceding_second_wave_increment_max_rms=float(natural.max()),
        incident_feedback_error=dict(probes_world_xy_offsets=offsets.tolist(),
            rms_scene_units=float(np.sqrt(np.mean(feedback_error**2))),
            p95_abs_scene_units=float(np.quantile(abs(feedback_error),.95)),
            max_abs_scene_units=float(np.max(abs(feedback_error)))),
        pre_contact_rms_median=float(np.median(far_rms[:events[0]])),events=rows,
        additional_response_to_fifth_rabbit=fifth_only,
        final_bulk_mean_loaded_minus_unloaded=float(dh[-1,bulk].mean()),
        max_side_mesh_overrun=wall_over,min_bottom_mesh_clearance=floor_gap,
        corrected_bottom_contact_frames=floor_corrections,render_mesh_sha256=frame_hashes,
        glass_contact_lines=dict(max_shared_vertex_gap_m=wall_join_max,min_shared_vertices_per_wall=np.min(shared_counts,axis=0).tolist(),
                                 min_glass_water_contact_edges_per_wall=np.min(edge_counts,axis=0).tolist()),
        rendered_gauge_sha256=hashlib.sha256((water/"water_gauges.npz").read_bytes()).hexdigest(),
        driving_contact_sha256=contact_hash,water_manifest_sha256=manifest_hash,
        min_deformed_skin_grid_clearance=penetration,
        scan_measurement=dict(vertices_per_bunny=len(scan),frames_with_bunnies_over_tank=nframes,
            tested_by_bunny=counts.tolist(),actual_marker_wet_surface_samples_by_bunny=wet.tolist(),
            largest_occupancy_by_bunny=maxrho.tolist(),worst_sample=worst),
        direct_rabbit_pressure_budget=pressure_budget(track,raw),
        direct_contact_note="Water marker occupancy includes the finite kernel support around each wet solid. The moving scans block both marker transport and pressure-grid velocities. Pressure traction on each rabbit is measured separately from the elastic support impulses.",
        raw_flux_times=[float(t[n]) for n in events])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=HERE/".work/lotus_main")
    p.add_argument("--water",type=Path,default=HERE/"cache/water")
    p.add_argument("--track",type=Path,default=HERE/"cache/contact.npz")
    p.add_argument("--four-only",type=Path,default=HERE/"cache/controls/four_water/water_gauges.npz")
    args=p.parse_args();out=audit(args.raw,args.water,args.track,args.four_only)
    dest=HERE/"results/water_checks.json"
    dest.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(out),flush=True)
