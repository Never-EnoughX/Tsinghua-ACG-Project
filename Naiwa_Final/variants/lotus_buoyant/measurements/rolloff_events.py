"""Measure loss of support, rolling motion, direct rigid contact, immersion and landing."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np
from dynamics.bunny_contact import HERE, matrix


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def displaced_quadrature():
    with np.load(HERE/'cache/bunny_fluid_skin.npz') as g:
        dx=float(g['spacing']);cells=np.argwhere(g['sdf']<0)
        _,inverse=np.unique(cells//5,axis=0,return_inverse=True)
        counts=np.bincount(inverse)
        xyz=g['origin']+dx*np.column_stack([np.bincount(inverse,weights=k)/counts for k in cells.T])
        return xyz,counts*dx**3


def wet_fraction(data,water):
    """Displaced scan volume below adjacent open water, excluding the character interior."""
    points,weights=displaced_quadrature()
    from dynamics.body_deep import read_field,skin_distance
    sdf,origin,dx=read_field();high=origin+dx*(np.array(sdf.shape)-1)
    if water is not None:
        with np.load(water) as g:
            x,y,h=g['x'],g['y'],g['height']
        gx,gy=np.meshgrid(x,y,indexing='ij')
    wet=np.zeros_like(data['bunny_visible'],dtype=float)
    reference=np.zeros_like(wet)
    for i,t in enumerate(data['time']):
        R=matrix(data['quaternion'][i])
        for j in np.flatnonzero(data['bunny_visible'][i]):
            c=data['bunny_com'][i,j];r=data['bunny_radius'][j]
            plane=data['incident_plane'][i]
            eta=plane[0]+c[:2]@plane[1:]
            if water is not None:
                dist=(gx-c[0])**2+(gy-c[1])**2
                ring=(dist>(2.5*r)**2)&(dist<(3.7*r)**2)&(h[i]>-1.)
                if ring.sum()>10:eta=float(np.median(h[i][ring]))
            reference[i,j]=eta
            if c[2]>eta+3*r:continue
            wp=(points*r)@matrix(data['bunny_quat'][i,j]).T+data['bunny_pos'][i,j]
            loc=(wp-data['position'][i])@R
            valid=np.all((loc>=origin)&(loc<=high),axis=1)
            outside=np.ones(len(wp),bool)
            if valid.any():outside[valid]=skin_distance(loc[valid],sdf,origin,dx)>0.
            wet[i,j]=(weights@((wp[:,2]<=eta)&outside))/weights.sum()
    return wet,reference


def decode_track(path):
    with np.load(path) as src:
        fields=('time','position','quaternion','velocity','angular_velocity','bunny_pos','bunny_quat',
            'bunny_com','bunny_velocity','bunny_angular_velocity','bunny_radius','bunny_mass','bunny_visible',
            'frog_mass','local_com','incident_plane','contact_impulse','pair_contact_log','tank_contact_steps',
            'support_span','support_gap','region_clearance','region_names','belly_delta','side_contact_log')
        extras=[k for k in ('bunny_mean_density_kg_m3','bunny_displacement_m3') if k in src]
        return {k:src[k] for k in (*fields,*extras)}


def rotation_change(pose, reference):
    traces=np.trace(pose@reference.T,axis1=-2,axis2=-1)
    return np.degrees(np.arccos(np.clip((traces-1)*.5,-1.,1.)))


def material_and_load(data,control=None):
    xyz,weights=displaced_quadrature()
    radii=data['bunny_radius'];mass=data['bunny_mass']
    pose=np.array([matrix(q) for q in data['quaternion']])
    z=data['position'][:,2]+(pose@data['local_com'])[:,2]
    tilt=np.degrees(np.arccos(np.clip(pose[:,2,2],-1.,1.)))
    volume=weights.sum()*radii**3
    force=data['contact_impulse']
    dents=-np.min(data['belly_delta'][:,:,2],axis=1)
    support=[]
    for j in range(len(mass)):
        steps=np.flatnonzero(force[:,j]>.1)
        support.append(dict(bunny=j+1,first_support_s=float(data['time'][steps[0]]) if len(steps) else None,
                            last_support_s=float(data['time'][steps[-1]]) if len(steps) else None,
                            supported_frames=int(len(steps)),total_measured_belly_normal_impulse_Ns=float(force[:,j].sum()),
                            peak_frame_belly_normal_impulse_Ns=float(force[:,j].max()),
                            peak_scene_belly_indent_during_support_m=float(dents[steps].max()) if len(steps) else None))
    result=dict(frog_mass_kg=float(data['frog_mass']),bunny_mass_kg=mass.tolist(),bunny_displaced_volume_m3=volume.tolist(),
                bunny_effective_density_kg_m3=(mass/(weights.sum()*radii**3)).tolist(),
                previous_mass_kg=float(data['frog_mass']*.082),mass_ratio_to_previous=float(mass[0]/(data['frog_mass']*.082)),
                theoretical_quiescent_displaced_fraction=(mass/(1000*volume)).tolist(),bunny_belly_support=support,
                peak_tilt_degrees=float(tilt.max()),peak_initial_to_lowest_com_drop_m=float(z[0]-z.min()),
                minimum_com_height_m=float(z.min()),maximum_belly_indentation_m=float(-data['belly_delta'][:,:,2].min()))
    if 'bunny_mean_density_kg_m3' in data:
        result['exact_mesh_mean_density_kg_m3']=data['bunny_mean_density_kg_m3'].tolist()
        result['exact_mesh_displacement_m3']=data['bunny_displacement_m3'].tolist()
    if control is not None and control.exists():
        with np.load(control) as ref:
            rz=ref['position'][:,2]+np.array([matrix(q)@data['local_com'] for q in ref['quaternion']])[:,2]
            interp=np.interp(data['time'],ref['time'],rz)
            result['unloaded_duration_s']=float(ref['time'][-1])
        result['unloaded_sha256']=digest(control)
        result['maximum_extra_draft_vs_unloaded_m']=float((interp-z).max())
        result['final_extra_draft_vs_unloaded_m']=float(interp[-1]-z[-1])
    return result


def measure(track,output,water=None,control=None,natural=1,dislodged=4,partner=5,unloaded=None,control_water=None):
    data=decode_track(track);clock=data['time'];p=data['position'];com=data['bunny_com'];s=data['contact_impulse']
    wet,level=wet_fraction(data,water);R=np.array([matrix(q) for q in data['quaternion']])
    pair=data['pair_contact_log'];results=[]
    for kind,bunny,other in [('natural',natural,None),('collision',dislodged,partner)]:
        j=bunny-1;contact=np.flatnonzero(s[:,j]>0.1)
        if not len(contact):raise ValueError(f'Bunny {bunny} has no elastic support')
        tangent=np.einsum('fi,fij->fj',com[:,j]-p,R)
        rel=np.array([R[i].T@matrix(data['bunny_quat'][i,j]) for i in range(len(clock))])
        collision_time=None;collision=None
        if other is not None:
            selected=pair[((pair[:,1]==other-1)&(pair[:,2]==j))|((pair[:,1]==j)&(pair[:,2]==other-1))]
            significant=selected[selected[:,3]>.025*data['bunny_mass'][j]]
            if not len(significant):raise ValueError('No measured causal contact between nominated toys')
            collision_time=float(significant[0,0]);after=int(np.searchsorted(clock,collision_time))
            cluster=selected[(selected[:,0]>=collision_time-.003)&(selected[:,0]<collision_time+.22)]
            sign=np.where(cluster[:,1]==j,1.,-1.)
            impulse=np.sum(sign[:,None]*cluster[:,4:7],axis=0)
            collision=dict(time=collision_time,normal_sum_Ns=float(cluster[:,3].sum()),net_world_impulse_Ns=impulse.tolist(),
                           instantaneous_peak_normal_Ns=float(cluster[:,3].max()),first_contact_world_m=cluster[0,7:].tolist(),
                           duration_s=float(cluster[-1,0]-cluster[0,0]))
        else:
            after=int(contact[0])
        deep=np.flatnonzero((clock>=clock[after])&(wet[:,j]>.80)&(com[:,j,2]<level[:,j]-.05))
        if not len(deep):raise ValueError(f'Bunny {bunny} never becomes substantially submerged')
        submerged=deep[0]
        recent=contact[contact<submerged]
        if not len(recent):raise ValueError('No support before immersion')
        last=recent[-1]
        side=data['side_contact_log']
        flank=side[(side[:,1]==j)&(side[:,0]>=clock[last])&(side[:,0]<clock[submerged])&(side[:,2]>.02)] if len(side) else []
        separation=float(clock[last]);side_end=float(np.max(np.asarray(flank)[:,0])) if len(flank) else None
        full_exit=max(separation,side_end or separation)
        # A partially wet toy can still be supported by the flank. Record
        # open-water entry only after its final character-side contact.
        open_candidates=np.flatnonzero((clock>=full_exit-1e-8)&(wet[:,j]>=.12))
        if not len(open_candidates):raise ValueError('No unsupported open-water entry')
        entering=open_candidates[0]
        before=contact[(contact>=contact[0])&(contact<=max(contact[0],after if other else last))]
        if other:
            recent_seat=before[clock[before]<collision_time-.16]
            seat=int(recent_seat[-1] if len(recent_seat) else before[0]);onset_time=collision_time
        else:
            broad=before[(data['support_span'][before,j,0]>=8)&(data['support_gap'][before,j]<.012)]
            seat=int(broad[0] if len(broad) else before[0])
            distance=np.linalg.norm(tangent[seat:entering+1,:2]-tangent[seat,:2],axis=1)
            angle=rotation_change(rel[seat:entering+1],rel[seat])
            moving=np.flatnonzero((distance>.035)&(angle>7.0))
            onset_time=float(clock[seat+int(moving[0])]) if len(moving) else float(clock[seat])
        onset=int(np.clip(np.searchsorted(clock,onset_time),0,len(clock)-1))
        shift=tangent[entering,:2]-tangent[onset,:2]
        slopes=rotation_change(rel[onset:submerged+1],rel[onset])
        contact_before_entry=pair[(pair[:,0]>=clock[seat])&(pair[:,0]<=clock[entering])&
             ((pair[:,1]==j)|(pair[:,2]==j))] if len(pair) else []
        x,y=com[entering,j,:2]
        margins={'west':2.70+x,'east':2.70-x,'south':2.07+y,'north':2.07-y}
        floor=np.flatnonzero(data['tank_contact_steps'][:,j,0]>0)
        patch_frames=contact[(contact>=contact[0])&(contact<=last)]
        widest=patch_frames[np.argmax(data['support_span'][patch_frames,j,3])]
        span_before=contact[contact<after] if other else patch_frames
        if not len(span_before):span_before=patch_frames
        first_index=contact[0]
        window=(clock>=max(clock[first_index],onset_time-.50))&(clock<=onset_time)
        local_before=tangent[window,:2]
        speeds=np.linalg.norm(np.diff(local_before,axis=0),axis=1)*24. if len(local_before)>1 else []
        entry=dict(kind=kind,bunny=bunny,partner=other,seated_time=float(clock[seat]),onset=onset_time,
                   first_belly_contact=float(clock[contact[0]]),last_elastic_support_time=separation,last_flank_contact=side_end,
                   support_exit=full_exit,water_entry=float(clock[entering]),submerged_time=float(clock[submerged]),
                   collision_time=collision_time,contact=collision,nearest_wall=min(margins,key=margins.get),
                   direction_local=(shift/max(1e-12,np.linalg.norm(shift))).tolist(),
                   travel_tangent_m=float(np.linalg.norm(shift)),frog_relative_orientation_change_deg=float(slopes.max()),
                   earliest_glass_floor_contact_s=float(clock[floor[0]]) if len(floor) else None,
                   estimated_water_volume_fraction_at_entry=float(wet[entering,j]),seated_support_longitudinal_fraction=float(data['support_span'][seat,j,3]),
                   widest_supported_scan_fraction=float(data['support_span'][widest,j,3]),widest_support_time=float(clock[widest]),
                   total_belly_impulse_to_roll_Ns=float(s[span_before,j].sum()),
                   initial_to_support_exit_seconds=float(full_exit-clock[first_index]),
                   median_relative_motion_before_onset_ms=float(np.median(speeds)) if len(speeds) else None,
                   fall_in_gravitational_potential_between_onset_and_submersion_J=float(data['bunny_mass'][j]*9.81*(com[onset,j,2]-com[submerged,j,2])),
                   other_toy_normal_impulse_between_seat_and_water_Ns=float(np.asarray(contact_before_entry)[:,3].sum()) if len(contact_before_entry) else 0.)
        results.append(entry)
    if water is not None:
        pressure=water.with_name('rabbit_pressure.npz')
        if pressure.is_file():
            with np.load(pressure) as f:
                pt,J,T,faces=(f[k] for k in ('time','impulse','angular_impulse','wet_faces'))
            with np.load(water) as f:
                gx,gy=np.meshgrid(f['x'],f['y'],indexing='ij');height=f['height']
            for event in results:
                j=event['bunny']-1;i=int(np.argmin(abs(clock-event['water_entry'])))
                x,y=com[i,j,:2];dist=(gx-x)**2+(gy-y)**2
                ring=(dist>.26**2)&(dist<.58**2)
                window=np.flatnonzero((pt>=clock[i]-.125)&(pt<=clock[i]+.417))
                if not len(window):continue
                start=window[0];swing=[]
                for k in window:
                    valid=ring&(height[start]>-.9)&(height[k]>-.9)
                    if valid.any():swing.append(np.mean((height[k][valid]-height[start][valid])**2)**.5)
                event['measured_water_response']=dict(pressure_sha256=digest(pressure),
                    window_seconds=[float(pt[window[0]]),float(pt[window[-1]])],
                    net_fluid_impulse_on_toy_Ns=J[window,j].sum(axis=0).tolist(),
                    net_fluid_angular_impulse_about_toy_com_Nms=T[window,j].sum(axis=0).tolist(),
                    peak_wet_grid_faces=int(faces[window,j].max()),
                    peak_local_water_height_rms_change_m=float(max(swing)) if swing else None)
    comparison=None
    if control is not None:
        other=decode_track(control);cw,_=wet_fraction(other,control_water);ids=dislodged-1
        end=min(clock[-1],other['time'][-1]);k=int(np.argmin(abs(other['time']-results[1]['water_entry'])))
        at=int(np.argmin(abs(clock-end)));co=int(np.argmin(abs(other['time']-end)))
        pre=np.flatnonzero((clock<results[1]['collision_time']-.00001)&(clock<=end))
        ctrl_pair=other['pair_contact_log']
        cp=ctrl_pair[((ctrl_pair[:,1]==ids)&(ctrl_pair[:,2]==partner-1))|((ctrl_pair[:,2]==ids)&(ctrl_pair[:,1]==partner-1))]
        if not np.array_equal(other['bunny_mass'],data['bunny_mass']):raise ValueError('The counterfactual must use the same masses')
        comparison=dict(source_sha256=digest(control),bunny=dislodged,
                        control_water_gauge_sha256=digest(control_water) if control_water else None,
                        comparison_endpoint_s=float(end),original_world_height_at_endpoint_m=float(com[at,ids,2]),
                        control_world_height_at_endpoint_m=float(other['bunny_com'][co,ids,2]),
                        original_vertical_velocity_at_endpoint_m_s=float(data['bunny_velocity'][at,ids,2]),
                        control_vertical_velocity_at_endpoint_m_s=float(other['bunny_velocity'][co,ids,2]),
                        original_submerged_fraction_at_endpoint=float(wet[at,ids]),
                        control_submerged_fraction_at_endpoint=float(cw[co,ids]),
                        control_pair_normal_impulse_Ns=float(cp[:,3].sum()),
                        maximum_preimpact_com_difference_m=float(np.linalg.norm(com[pre,ids]-other['bunny_com'][pre,ids],axis=1).max()),
                        control_belly_normal_support_in_final_half_second_Ns=float(other['contact_impulse'][(other['time']>end-.5)&(other['time']<=end),ids].sum()),
                        signed_world_height_at_main_entry_m=float(other['bunny_com'][k,ids,2]),
                        reference_open_water_fraction_at_main_entry=float(cw[k,ids]),
                        final_world_height_m=float(other['bunny_com'][-1,ids,2]),
                        final_skin_span_longitudinal_fraction=float(other['support_span'][-1,ids,3]))
        at_entry=int(np.argmin(abs(clock-results[1]['water_entry'])))
        j_control=other['contact_impulse'][(other['time']>=max(0.,other['time'][k]-.25))&(other['time']<=other['time'][k]+.25),ids].sum()
        comparison['main_com_z_at_entry_m']=float(com[at_entry,ids,2])
        comparison['control_minus_main_com_z_at_entry_m']=float(other['bunny_com'][k,ids,2]-com[at_entry,ids,2])
        comparison['control_belly_impulse_within_quarter_second_of_main_entry_Ns']=float(j_control)
        comparison['collision_caused_loss_of_support_verified']=bool(
            not len(cp) and results[1]['seated_time']<results[1]['collision_time']<results[1]['water_entry']
            and j_control>0 and cw[k,ids]<.25 and comparison['control_minus_main_com_z_at_entry_m']>.10)
    info=dict(contact_sha256=digest(track),water_gauge_sha256=digest(water) if water else None,
              units='SI, local t=0 at end of entry shot',rolls=results,body_response=material_and_load(data,unloaded),
              counterfactual=comparison,waterline_method='Median neighbouring open-water gauges when supplied; otherwise the incident plane. Immersion uses volume quadrature of the closed scanned rabbit, excluding solid frog tissue.')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf8')
    return info

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    cli.add_argument('--water',type=Path)
    cli.add_argument('--control',type=Path)
    cli.add_argument('--control-water',type=Path)
    cli.add_argument('--unloaded',type=Path,default=HERE/'cache/unloaded/body_coupled.npz')
    cli.add_argument('--output',type=Path,default=HERE/'results/rolloff_events.json')
    cli.add_argument('--natural',type=int,default=1)
    cli.add_argument('--dislodged',type=int,default=4)
    cli.add_argument('--partner',type=int,default=5)
    cli.add_argument('--require-causal-check',action='store_true',help='Require isolated roll-off and a matching pair-disabled counterfactual')
    args=cli.parse_args()
    if args.track.resolve()==(HERE/'cache/contact.npz').resolve():
        args.water=args.water or HERE/'cache/water/water_gauges.npz'
        args.control=args.control or HERE/'cache/controls/pair_disabled.npz'
        args.control_water=args.control_water or HERE/'cache/controls/pair_water/water_gauges.npz'
    result=measure(args.track,args.output,args.water,args.control,
          natural=args.natural,dislodged=args.dislodged,partner=args.partner,unloaded=args.unloaded,control_water=args.control_water)
    print(json.dumps(result,indent=2))
    if args.require_causal_check:
        comparison=result['counterfactual']
        if (not comparison or not comparison['collision_caused_loss_of_support_verified']
                or comparison['control_belly_normal_support_in_final_half_second_Ns']<=0
                or result['rolls'][0]['other_toy_normal_impulse_between_seat_and_water_Ns']!=0
                or result['rolls'][1]['other_toy_normal_impulse_between_seat_and_water_Ns']<=0):
            raise ValueError('Natural and collision-driven roll-off were not both reproduced')
