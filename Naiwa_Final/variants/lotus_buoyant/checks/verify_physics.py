"""Cross-check the numerical evidence against the actual inputs of this release.

This is a read-only consistency check. It does not turn a stored assertion into
a simulation. Use produce.py to rerun a solve, tests and geometry measurements.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from functools import lru_cache
import json
import math

import numpy as np

from film.lotus_frame_inputs import sha
from rendering.showcase_camera import camera_id,WIDTH,HEIGHT

HERE=Path(__file__).resolve().parents[1]


def require(ok,message):
    if not ok:
        raise ValueError(message)


def check_visibility(log,signature,width,height,active):
    """Count measurements independently of the camera report's summary."""
    require(log['passed'] and log['camera_id']==signature and log['dimensions']==[width,height]
            and len(log['summary'])==active.shape[1] and log['views']==int(active.sum()),
            'Wrong camera, frame counts or visibility data')
    border=math.inf
    for j,actor in enumerate(log['summary']):
        rows=log['frame_measurements'][str(j+1)]
        require(actor['bunny']==j+1 and [s['frame'] for s in rows]==np.flatnonzero(active[:,j]).tolist(),
                'Missing sightline sample')
        by_frame={s['frame']:s for s in rows}
        for item in rows:
            x0,y0,x1,y1=item['box_px']
            require(0<x0<x1<width and 0<y0<y1<height and item['visible']>0 and
                    item['visible']+item['blocked_leaf']+item['blocked_body']+item['blocked_toy']==item['silhouette']
                    and item['ratio']==item['visible']/item['silhouette'],
                    'Cropped, occluded or inconsistent scan measurement')
            border=min(border,x0,y0,width-x1,height-y1)
        for key in ('release','first_leaf','first_belly','worst','final'):
            obs=actor[key]
            require(obs==by_frame[obs['frame']],'Visibility summary differs from ray tests')
        require(not actor['hidden_frames'] and actor['release']==rows[0] and actor['final']==rows[-1]
                and actor['worst']['ratio']==min(r['ratio'] for r in rows)
                and min(actor[k]['ratio'] for k in ('release','first_leaf','first_belly'))>=.35,
                'Insufficient visibility at a critical event')
    require(border>1. and abs(log['minimum_scan_margin_px']-border)<1e-4,'Wrong minimum scan margin')


def validate_immersion(record,index,contact):
    require(record['contact_sha256']==contact and record['rabbit']==index, f'Wrong dive for {index}')
    rows=record['frames']
    require(len(rows)>1 and record['checked_vertices_per_frame']>0,f'Empty dive for {index}')
    require([r['frame'] for r in rows]==list(range(rows[0]['frame'],rows[-1]['frame']+1)),
            f'Non-contiguous dive for {index}')
    complete=[]
    for r in rows:
        h=r['maximum_scan_height_above_connected_water_m']
        require(math.isfinite(h) and (h<=0.)==(r['vertices_exposed']==0) and
                0<=r['vertices_exposed']<=record['checked_vertices_per_frame'] and
                0<=r['frame']<324 and abs(r['time_s']-r['frame']/24.)<2.e-6,
                f'Inconsistent water and model samples for {index}')
        if h<=0.:complete.append(r['frame'])
    require(complete and rows[0]['frame']<complete[0]<=complete[-1]<rows[-1]['frame'],
            f'Expected exposure both before and after full immersion of {index}')
    require(record['deepest_signed_exposure_m']==min(r['maximum_scan_height_above_connected_water_m'] for r in rows),
            f'Deepest point mismatch for {index}')
    return dict(first=complete[0],last=complete[-1],frames=len(complete),
                closest_to_surface_at_deepest_m=-record['deepest_signed_exposure_m'])


def liquid_checks(record,section,pose,hashes):
    n={'entry':145,'rabbit':325}[section]
    require(record['section']==section and record['source_sha256']==pose and
            record['frame_sha256']==hashes and record['first']==0 and record['last']==n-1 and
            set(record['samples'])=={str(i) for i in range(n)} and
            all(record['tested'][key]>0 for key in ('centroids','vertices','edge_midpoints')),
            'Incomplete or stale liquid geometry measurements')
    depths=[v['depth_m'] for v in record['samples'].values()]
    require(record['passed'] and 0.<record['limit_m']<=.006 and
            all(0.<=d<=record['limit_m'] for d in depths) and
            math.isclose(max(depths),record['maximum_depth_m']) and
            not any(v['over'] for v in record['samples'].values()),'Liquid/solid depth limit exceeded')


def check(root=HERE,require_meshes=False):
    root=Path(root)
    cache=root/'cache'
    results=root/'results'
    def read(p):
        return json.loads(p.read_text(encoding='utf8'))
    @lru_cache(None)
    def digest(rel):
        return sha(cache/rel)
    @lru_cache(None)
    def proof(label):
        return read(results/(label+'.json'))
    def bound(info,**paths):
        for k,p in paths.items():
            require(info[k]==digest(p),f'{k} is not bound to cache/{p}')
    track='contact.npz'
    leaf='lotus.npz'
    exchange='pressure_exchange.npz'
    gauge='water/water_gauges.npz'
    manifest='water/manifest.json'
    lock=proof('lotus_freeze')
    bound(lock,contact_sha256=track,exchange_sha256=exchange,leaf_sha256=leaf,
          water_manifest_sha256=manifest,entry_manifest_sha256='entry_water/manifest.json',
          solver_sha256='water/solver.json')
    bound(proof('contact'),contact_archive_sha256=track,mesh_sha256='scan_closed.npz',incident_sha256='contact_online_fluid.npz')
    require(not {'initial_spin_world_rad_s','scene_landing_reference_xy'}.intersection(proof('contact')),
            'Non-lotus launch fields found in the coupled report')
    bound(proof('lotus_contact_events'),contact_archive_sha256=track,leaf_archive_sha256=leaf)
    for ev in proof('lotus_contact_events')['events']:
        require(np.linalg.norm(ev['initial_world_velocity_m_s'])<3e-6 and
                np.linalg.norm(ev['initial_world_angular_momentum_Nms'])<1e-6,'Unexplained motion at release')
    section_records=proof('leaf_sequence')['sections']
    require([r['frames'] for r in section_records]==[145,325] and
            all(r['reversed_face_samples']==0 and r['minimum_area_ratio']>0 and
                r['min_cosine_in_material_frame']>0 for r in section_records),
            'Incomplete, inverted or degenerate blade surface')
    for section,asset in zip(section_records,['entry_water/lotus.npz',leaf]):
        bound(section,file_sha256=asset)
    for side in ('entry_water','water'):
        panel=side=='entry_water'
        folder=cache/side
        name='entry_' if panel else ''
        path1='entry_water/body_coupled.npz' if panel else track
        path2='entry_water/lotus.npz' if panel else leaf
        bound(proof(name+'character_plant'),track_sha256=path1,plant_sha256=path2)
        bound(proof(name+'plant_water'),leaf_sha256=path2,exchange_sha256=side+'/plant_exchange.npz')
        section='entry' if panel else 'rabbit'
        bound(proof('showcase_framing')['source_sha256'][section],
              track=path1,leaf=path2,optical_manifest=side+'/manifest.json')
        if panel:
            for f,h in read(folder/'lotus_ready.json').items():
                require(h==digest(side+'/'+f),'The entry surface or wet checkpoint was substituted')
    for record,file in [('water',track),('controls/four_water','controls/four.npz'),
                        ('controls/pair_water','controls/pair_disabled.npz'),('unloaded','unloaded/no_rabbit.npz')]:
        bound(read(cache/record/'solver.json'),contact_sha256=file)
    for measured,file in [(exchange,track),('controls/four_exchange.npz','controls/four.npz'),
                          ('controls/pair_exchange.npz','controls/pair_disabled.npz')]:
        with np.load(cache/measured) as forces:
            require(str(forces['contact_sha256'])==digest(file),f'Wrong trajectory for {measured}')
    for name in ('pressure_exchange','resting_contact','drop_sequence','resurfacing','leaf_sequence',
                 'lotus_scan_clearance','mechanical_substeps','bunny_glass','bunny_pairs','leaf_triangles',
                 'whole_frog_contacts','character_plant','entry_character_plant','showcase_sightlines','showcase_framing'):
        require(proof(name).get('passed') is True,'Failed numerical gate '+name)
    for key in ('whole_frog_contacts','bunny_glass'):
        require(proof(key)['strict_zero_crossings'] is True,f'Geometry penetrations reported in {key}')
    bound(proof('bunny_glass'),pose_sha256=track)
    bound(proof('bunny_pairs'),contact_sha256=track,leaf_sha256=leaf)
    bound(proof('leaf_triangles'),source_sha256=track,leaf_sha256=leaf)
    bound(proof('whole_frog_contacts'),source_sha256=track)
    bound(proof('lotus_scan_clearance'),source_sha256=track)
    bound(proof('pressure_exchange'),source_sha256=exchange)
    bound(proof('resting_contact')['current'],contact_sha256=track,pressure_sha256=exchange)
    bound(proof('drop_sequence')['source_sha256'],**{p:p for p in [track,leaf,exchange]})
    bound(proof('resurfacing'),track_sha256=track,gauges_sha256=gauge,scan_sha256='scan_closed.npz')
    bound(proof('lotus_timeline'),contact_sha256=track,leaf_sha256=leaf)
    bound(proof('showcase_sightlines'),contact_sha256=track,leaf_sha256=leaf)
    micro=proof('mechanical_substeps')
    bound(micro['source_sha256'],contact=track,blade=leaf,forces=exchange,
          body='water/body_coupled.npz',plant='water/plant_exchange.npz')
    require(micro['states']==5185 and micro['sample_rate_hz']==384 and
            all(micro[k]['passed'] and micro[k]['source_sha256']==micro['substep_sha256'] for k in ('body','blade'))
            and all(proof(k)['time_samples']==micro['states'] for k in ('bunny_glass','bunny_pairs')),
            'Missing mechanical substeps')
    support=proof('visible_support')
    bound(support,contact_sha256=track,leaf_sha256=leaf,scan_sha256='scan_closed.npz')
    shell=support['rendered_leaf_and_stem']
    require(support['passed'] and support['source_sha256']==micro['substep_sha256'] and
            shell['recorded_states']==325 and shell['bvh_checks']>0 and not shell['intersections']
            and 0.<=support['settled_fifth']['maximum_mm']<3.,
            'Visible blade or settled contact test failed')
    with np.load(cache/track) as bodies,np.load(cache/leaf) as plate:
        active=bodies['bunny_visible'][:-1]
        forces=bodies['substep_normal_impulse']
        leaf_load=plate['leaf_normal_impulse']
        late=(bodies['substep_time']+6.)/.8>=19.5
        require(not np.any(bodies['bunny_surface_offset']) and not np.any(bodies['rabbit_sub_surface_offset'])
                and proof('drop_sequence')['maximum_output_offset_m']==0.
                and np.allclose(bodies['rabbit_sub_pos'][::16],bodies['bunny_pos'],rtol=0.,atol=1.e-6),
                'Camera samples have diverged from the physical body')
        require(len(support['loaded_contacts'])==5 and support['settled_fifth']['loaded_steps']==int(np.count_nonzero(forces[late,4])),
                'Incomplete late contact inspection')
        for j,obs in enumerate(support['loaded_contacts']):
            require(obs['bunny']==j+1 and obs['belly']['loaded_steps']==np.count_nonzero(forces[:,j])
                    and obs['leaf']['loaded_steps']==np.count_nonzero(leaf_load[:,j])
                    and 0<=obs['leaf']['maximum_mm']<3. and 0<=obs['belly']['maximum_mm']<6.,
                    'Visible contact lacks corresponding physical evidence')
    shots=proof('drop_sequence')['shots']
    require(len(shots)==5 and [s['bunny'] for s in shots]==list(range(1,6)) and
            all(s['release_s']<s['first_leaf_s']<=s['last_leaf_s']<s['first_belly_s'] for s in shots),
            'Missing release, leaf compression or belly contact')
    resting=proof('resting_contact')
    obs=resting['current']
    require(obs['supported_intervals']==obs['evaluated_frame_intervals']>0 and
            0.<obs['peak_frame_turn_deg']<.5 and 0.<obs['peak_turn_relative_to_belly_frame_deg']<.5 and
            0.<=obs['peak_applied_water_impulse_Ns_19_5_to_21']<.5 and all(resting['criteria'].values()),
            'Late-contact jitter or support failure')
    impact=proof('rolloff_events')
    bound(impact,contact_sha256=track,water_gauge_sha256=gauge)
    bound(impact['body_response'],unloaded_sha256='unloaded/body_coupled.npz')
    ctrl=impact['counterfactual']
    bound(ctrl,source_sha256='controls/pair_disabled.npz',control_water_gauge_sha256='controls/pair_water/water_gauges.npz')
    require(ctrl['collision_caused_loss_of_support_verified'] and ctrl['control_pair_normal_impulse_Ns']==0.
            and ctrl['control_belly_normal_support_in_final_half_second_Ns']>0.
            and any(v['bunny']==1 and v['kind']=='natural' and v['collision_time'] is None for v in impact['rolls'])
            and any(v['bunny']==4 and v['partner']==5 and v['collision_time']<v['water_entry'] for v in impact['rolls']),
            'Causal control does not distinguish the two roll-offs')
    require(proof('resurfacing')['required_bunnies']==[1,2,3,4] and
            [e['bunny'] for e in proof('resurfacing')['bunnies'] if e['passed']]==[1,2,3,4],
            'Missing a measured return to the surface')
    dives={j:validate_immersion(proof(f'local_surface_rabbit{j}'),j,digest(track)) for j in range(1,5)}
    liquid=proof('water_checks')
    bound(liquid,reference_gauges_sha256='unloaded/water_gauges.npz',rendered_gauge_sha256=gauge,
          driving_contact_sha256=track,water_manifest_sha256=manifest)
    bound(liquid['additional_response_to_fifth_rabbit'],control_gauges_sha256='controls/four_water/water_gauges.npz')
    optical=proof('exact_water_contact')
    bound(optical,driving_contact_sha256=track,water_manifest_sha256=manifest)
    require(optical['frames']==324 and liquid['first_surface_matches_entry'] and
            liquid['min_deformed_skin_grid_clearance']>=0 and liquid['max_side_mesh_overrun']<1e-6,
            'Water bounding or seam check failed')
    glass=liquid['glass_contact_lines']
    wet=optical['reconstructed_surface_trimmed_to_rabbit_contact']
    require(glass['max_shared_vertex_gap_m']<1.e-6 and len(glass['min_shared_vertices_per_wall'])==4
            and min(glass['min_shared_vertices_per_wall'])>0 and liquid['min_bottom_mesh_clearance']>=-1.e-6
            and liquid['particle_count']==lock['particles'] and optical['tested']>0 and wet
            and all(0<=r['maximum_vertex_edge_center_depth_after_cut']<=.000401 for r in wet),
            'Water/glass seam or reconstructed contact exceeds tolerance')
    entries=proof('optical_hashes')
    require(sha(results/'optical_hashes.json')==lock['optical_hashes_sha256'] and
            liquid['render_mesh_sha256']==entries['water'] and
            entries['entry_water']['F0144.npz']==entries['water']['F0000.npz'],
            'The shared seam or an optical mesh changed')
    present=[]
    for label,n in [('entry_water',145),('water',325)]:
        hashes=entries[label]
        expect={f'F{i:04d}.npz' for i in range(n)}
        actual={p.name for p in (cache/label).glob('F[0-9][0-9][0-9][0-9].npz')}
        require(set(hashes)==expect and (not actual or actual==expect),'Incomplete surface archive '+label)
        present.append(bool(actual))
        for p in actual:
            require(hashes[p]==digest(label+'/'+p),'Changed optical mesh '+p)
    require(all(present) or (not any(present) and not require_meshes),'Missing optical meshes')
    boundaries=proof('wet_boundaries')
    require(boundaries['passed'] and boundaries['source_sha256']==lock['optical_hashes_sha256']
            and 0.<boundaries['tolerance_m']<=.006 and boundaries['per_region_per_type_per_state']>=1000,
            'Unverified water/glass or water/skin measurements')
    for segment,label,pose in [('entry','entry_water','entry_water/body_coupled.npz'),('rabbit','water',track)]:
        triangles=proof(segment+'_liquid_triangles')
        liquid_checks(triangles,segment,digest(pose),entries[label])
        boundary=boundaries['sections'][label]
        bound(boundary,source_sha256=pose,manifest_sha256=label+'/manifest.json')
        require(boundary['passed'] and boundary['states']==len(entries[label])
                and len(boundary['minimum_contact_edges'])==4 and min(boundary['minimum_contact_edges'])>0
                and 0.<=boundary['maximum_shared_vertex_gap_m']<1.e-6
                and {'character_to_glass','free_surface_to_glass','spray_to_glass'}<=set(boundary['boundary_worst'])
                and all(v['clearance_m']>=-1e-6 for v in boundary['boundary_worst'].values())
                and len(boundary['body_probes'])==4 and
                all(v['probes']>0 and not v['inside_beyond_tolerance'] and
                    0.<=v['max_confirmed_depth']<=boundaries['tolerance_m'] for v in boundary['body_probes'].values()),
                'Wet boundary violation')
    entry=proof('entry_surface_refinement')
    bound(entry,pose_sha256='entry_water/body_coupled.npz')
    require(entry['passed'] and entry['first']==0 and entry['last']==144
            and 0.<=entry['after_peak_m']<=entry['limit_m']<=.006 and
            all(entry['tested'][key]>0 for key in ('centroids','vertices','edge_midpoints')) and
            math.isclose(entry['after_peak_m'],proof('entry_liquid_triangles')['maximum_depth_m'],abs_tol=1e-6) and
            all(entries['entry_water'][k]==v['new_sha256'] and v['moved']>0 and
                k not in ('F0000.npz','F0144.npz') and v['min_area_projection']>.1 and
                v['initial_peak_m']>entry['limit_m']>=v['final_peak_m']>=0.
                for k,v in entry['changes'].items()),'Unverified changes to the reconstructed entry surface')
    require(proof('showcase_framing')['camera_id']==proof('showcase_sightlines')['camera_id']==camera_id()
            and proof('showcase_framing')['film_frames']==468 and len(proof('showcase_sightlines')['summary'])==5,
            'Framing or visibility data are for another camera')
    check_visibility(proof('showcase_sightlines'),camera_id(),WIDTH,HEIGHT,active)
    projection=proof('showcase_motion')
    current=projection['current']
    bound(current,contact_sha256=track,scan_sha256='scan_closed.npz')
    observations=current['measurements']
    require(projection['camera_id']==camera_id() and projection['size']==[WIDTH,HEIGHT]
            and projection['bunny']==5 and current['reported_interval']['first_movie_frame']==390
            and [r['first_movie_frame'] for r in observations]==list(range(375,467))
            and current['reported_interval']==observations[15] and current['peak']==max(observations,key=lambda e:e['maximum_px']),
            'Unexpected coverage of the reported jitter window')
    return dict(passed=True,rechecked_mesh_files=470 if all(present) else 0,contact_sha256=digest(track),
                verified_mechanical_states=micro['states'],dive_frames=dives,peak_late_turn_deg=obs['peak_frame_turn_deg'],
                peak_late_water_impulse_Ns=obs['peak_applied_water_impulse_Ns_19_5_to_21'],
                scope='Recorded evidence and data integrity. This command performs no simulation or interpolation.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-meshes',action='store_true')
    a=parser.parse_args()
    print(json.dumps(check(HERE,a.require_meshes),indent=2,allow_nan=False))
