"""Verify the published files without trusting the list of checksums blindly.

--create writes a receipt only after physics evidence, the H.264 media clock,
Cycles sources and every decoded-frame comparison are consistent. The delivery
receipts themselves are excluded so there are no recursive signatures.
"""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import re

import numpy as np
from lotus_frame_inputs import sha
from render_queue import VIEWS
from verify_physics import check as check_physics, check_visibility, require

HERE=Path(__file__).resolve().parent
MOVIES={v:f'Naiwa_Lotus_Buoyant_{title}.mp4' for v,title in VIEWS.items()}
REPORTS={v:('delivery.json' if v=='fixed_side' else f'delivery_{v}.json') for v in VIEWS}


def hashfile(path):
    return sha(path)


def read(path):
    def nonfinite(value):
        raise ValueError(f'Non-finite JSON constant {value} in {path}')
    return json.loads(path.read_text(encoding='utf8'),parse_constant=nonfinite)


def shared_files(folder):
    """Include modules and source meshes loaded from outside this variant."""
    project=folder.parents[1]
    paths=[project/'requirements.txt',project/'scene.json',*project.glob('*.py')]
    for name in ('tank_entry','tank_entry_v2','tank_entry_v3'):
        paths.extend((folder.parent/name).glob('*.py'))
    paths.extend((folder.parent/'tank_entry_v3/cache/geometry').glob('*.npz'))
    paths.extend(project/'assets'/name for name in
                 ('bunny/bunny.ply','lighting/forest.exr','naiwa/Naiwa.obj','naiwa/Naiwa.mtl','naiwa/Naiwa_Albedo.png'))
    return {file.relative_to(project).as_posix():sha(file) for file in sorted(paths)}


def check_readback(info,playback):
    frames=info['observations']
    require(info['full_pass'] and info['decoded_here']==info['frames']==468 and
            info['sha256']==playback['sha256'] and info['dimensions']==[playback['width'],playback['height']]
            and info['fps']==playback['display_fps'] and [r['index'] for r in frames]==list(range(468)),
            'Wrong workstation decoding run')
    require(not info['identical_neighbors'] and all(0<r['luma']<1 for r in frames) and
            all(0<r['mean_absolute_change']<1. for r in frames[1:]) and
            info['worst_absolute_change']==max(r['mean_absolute_change'] for r in frames[1:]),
            'A duplicated or invalid frame was found in local playback')
    require(info['still_indices']==[r['index'] for r in frames if 'psnr_db' in r] and
            all(r.get('psnr_db',26)>=26 for r in frames),'Missing or unmatched still in movie')


def check_late_readback(receiver,projection):
    measured=receiver['late_native_scan_motion']
    rows=measured['intervals']
    expected=projection['current']['measurements']
    require(len(rows)==len(expected)==92 and
            [r['first_frame'] for r in rows]==list(range(375,467)) and
            measured['peak']==max(rows,key=lambda r:r['estimate_px']) and
            measured['at_20_3125_s']==rows[15],
            'Incomplete decoded fifth-rabbit motion or invalid summary')
    for r,pose in zip(rows,expected):
        require(r['first_frame']==pose['first_movie_frame'] and
                math.isclose(r['display_s'],pose['start_s'],abs_tol=1.e-8) and
                r['edges']>=100 and 0.<=r['estimate_px']<1. and
                len(r['closest_integer_px'])==2 and max(map(abs,r['closest_integer_px']))<=1 and
                0.<=pose['maximum_px']<1.,'Unexpected late edge shift or time in the decoded master')


def optional(name):
    return name=='cache/entry_restart.npz' or re.fullmatch(r'cache/(entry_water|water)/F[0-9]{4}\.npz',name) is not None


def check_repeat(data,paired):
    """Tie the additional arithmetic experiment to its own numerical outputs."""
    a,b=paired['runs']
    require(not paired['entry_only'] and paired['identical'] and not paired['differing_archives']
            and a['sha256']==b['sha256'] and a['sums']==b['sums'] and len(a['sums'])==2
            and len(a['sha256'])==paired['numerical_archives']==sum(paired['by_group'].values()),
            'The two independent numerical trials differ or are incomplete')
    signature=hashlib.sha256(json.dumps(a['sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(a['file_set_sha256']==b['file_set_sha256']==signature and
            all(row['first_changed'] is None and row['maximum_component_difference']==0.
                for section in paired['arrays'].values() for row in section.values()) and
            paired['arrays']['mechanics']['rabbit_sub_com']['samples']==5185 and
            paired['arrays']['pressure']['applied_impulse']['samples']==2591,
            'Invalid repeat measurements')
    trials=[data[k] for k in ('release','fresh_fp32','stable')]
    require([run['film_source'] for run in trials]==[True,False,False] and
            all(a['sha256'][name]==trials[2][field] for name,field in (
                ('cache/contact.npz','track_sha256'),('entry_restart.npz','wet_restart_sha256'),
                ('cache/pressure_exchange.npz','pressure_sha256'),
                ('cache/entry_water/body_coupled.npz','entry_body_sha256'),
                ('cache/entry_water/water_gauges.npz','entry_height_sha256'))),
            'Wrong simulation assigned to the additional trials')
    for run in trials:
        dives=run['connected_surface_dives']
        require([e['rabbit'] for e in dives]==[1,2,3,4] and
                all((e['entire_scan_below_frames']>0)==(e['minimum_top_exposure_m']<=0.) for e in dives) and
                run['four_complete_dives_observed']==all(e['entire_scan_below_frames']>0 for e in dives),
                'Dive classification differs from per-vertex data')


def check_experiments(folder):
    results=folder/'results'
    comparison=results/'rebuild_comparison.json'
    repeat=results/'stable_repeat.json'
    if not (comparison.exists() or repeat.exists()):return
    data=read(comparison)
    require(data['paired_solve_evidence_sha256']==sha(repeat),'Unmatched repeat digest')
    check_repeat(data,read(repeat))
    selected=data['release']
    require(selected['track_sha256']==sha(folder/'cache/contact.npz') and
            selected['pressure_sha256']==sha(folder/'cache/pressure_exchange.npz') and
            selected['pair_test']['disabled_4_5_sha256']==sha(folder/'cache/controls/pair_disabled.npz') and
            all(row['evidence_sha256']==sha(results/f"local_surface_rabbit{row['rabbit']}.json")
                for row in selected['connected_surface_dives']),
            'The experiment report refers to a different release')


def included(folder,view):
    camera=view+'_'
    for file in folder.iterdir():
        if not file.is_file():continue
        if file.name==MOVIES[view] or file.suffix in ('.py','.cpp','.cmd','.sbatch','.md'):
            yield file
    for parent in ('cache','results'):
        for file in (folder/parent).rglob('*'):
            if not file.is_file():continue
            rel=file.relative_to(folder/parent)
            if any(t.startswith('.') or t=='__pycache__' for t in rel.parts):continue
            if parent=='cache':
                if rel.parts[0]=='entry_frames' or file.suffix not in ('.npz','.json','.png'):continue
            else:
                if any(rel.parts[0].startswith(v+'_') and not rel.parts[0].startswith(camera) for v in VIEWS):continue
                if rel.parts[0] in ('cluster_blender_test','rtx4060_fixed_side_timing.json','buoyancy_rise_h100.json','buoyancy_rise.json'):
                    continue
                if file.suffix not in ('.npz','.json','.png','.jpg'):continue
            yield file


def verify_view(folder,view,create=False,allow_sparse=False):
    folder=folder.resolve()
    receipt=folder/REPORTS[view]
    label=MOVIES[view]
    movie=folder/label
    evidence=folder/'results'/f'{view}_playback.json'
    images=folder/'results'/(view+'_inputs')
    required={label,evidence.name,'contact.npz','lotus.npz','entry.json','rabbit.json'}
    detail=read(evidence)
    require(detail['file']==label and detail['sha256']==hashfile(movie) and detail['decoded_frames']==468
            and detail['frames']==468 and len(detail['psnr_db_by_frame'])==468 and
            min(detail['psnr_db_by_frame'])==detail['minimum_psnr_db']>=26 and
            all(math.isfinite(v) for v in detail['psnr_db_by_frame']), f'Invalid {view} playback')
    receiver=read(folder/f'results/{view}_workstation_readback.json')
    check_readback(receiver,detail)
    counts={}
    device={}
    for section,n in [('entry',144),('rabbit',324)]:
        table=read(images/(section+'.json'))
        require(set(table)=={f'frame_{i:04d}.png' for i in range(n)},f'Missing {view}/{section} samples')
        for name,row in table.items():
            require(row['renderer']=='Cycles' and row['cast_shadow'] is True and row['frame']==int(name[6:10]),
                    f'Unexpected optical input {view} {name}')
            key=row['denoiser']
            device[key]=device.get(key,0)+1
        counts[section]=len(table)
    if view=='showcase':
        gallery=folder/'results/showcase_stills'
        required_gallery={f'{section}_{i:04d}.png' for section,ids in
                          [('Entry',[0,34,54]),('Rabbit',[35,178,198,199,225,246,247,323])] for i in ids}
        require(required_gallery=={f.name for f in gallery.glob('*.png')} and
                len(receiver['still_indices'])==len(required_gallery),'Missing or incorrect master gallery')
        motion=read(folder/'results/showcase_motion.json')
        check_late_readback(receiver,motion)
        optical=read(folder/'results/showcase_pixels.json')
        require(optical['passed'] and optical['manifest_sha256']==sha(images/'rabbit.json') and
                optical['camera_id']==motion['camera_id'] and optical['first_frame']==390 and
                optical['estimated_edge_motion_px']<1 and optical['maximum_projected_vertex_motion_px']==
                motion['current']['reported_interval']['maximum_px']<1 and
                optical['source_sha256']==[sha(gallery/f'Rabbit_{n:04d}.png') for n in (246,247)],
                'Jitter regression is not bound to the two rendered frames')
        for image in gallery.glob('*.png'):
            match=re.fullmatch(r'(Entry|Rabbit)_([0-9]{4})\.png',image.name)
            require(match is not None,f'Unexpected still {image.name}')
            section,i=match.groups()
            row=read(images/(section.lower()+'.json'))[f'frame_{i}.png']
            require(sha(image)==row['png_sha256'],f'The still {image.name} differs from the Cycles source')
    if view=='detail':
        from detail_camera import camera_id
        angles=read(folder/'results/detail_sightlines.json')
        require(angles['contact_sha256']==sha(folder/'cache/contact.npz') and
                angles['leaf_sha256']==sha(folder/'cache/lotus.npz'),'Wrong simulation for detail camera')
        with np.load(folder/'cache/contact.npz') as src:
            check_visibility(angles,camera_id(),1920,1080,src['bunny_visible'][:-1])
    paths={p.relative_to(folder).as_posix():hashfile(p) for p in included(folder,view)}
    shared=shared_files(folder)
    require(required.issubset({Path(k).name for k in paths}),'Incomplete delivery file set')
    meshes=sum(1 for name in paths if optional(name) and name.endswith('.npz') and 'restart' not in name)
    if allow_sparse and meshes==0 and not create:
        # Recheck the MP4 stream directly, even when a clone omitted the large
        # optical files. The full renderer verification is recorded, not rerun.
        from verify_detail import check_stream
        require(check_stream(movie,(detail['width'],detail['height']))==detail['mp4_clock'],'Bad H.264 clock')
        verified=None
    else:
        require(meshes==470, 'Full optical archive needed to recreate the release receipt')
        checker=importlib.import_module('verify_fixed_movie' if view=='fixed_side' else 'verify_'+view)
        verified=checker.verify(folder)
    if create:
        data=dict(phase='final',view=view,files=len(paths),verified=verified,counts=counts,denoisers=device,
                  sha256=dict(sorted(paths.items())),shared_sha256_from_naiwa_final=shared,
                  optional_in_git='cache/{entry_water,water}/F####.npz and cache/entry_restart.npz',
                  scope='Current solve, source code, validation reports, encoded view and images. Excludes workspaces, other films and historical calibration runs.')
        part=receipt.with_suffix('.writing')
        part.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        part.replace(receipt)
    data=read(receipt)
    require(data['phase']=='final' and data['view']==view and data['counts']==counts and data['denoisers']==device
            and data['files']==len(data['sha256']) and shared==data['shared_sha256_from_naiwa_final'],
            f'Inconsistent receipt or changed shared source for {view}')
    if verified is not None:
        require(json.loads(json.dumps(verified))==data['verified'],f'Different movie verification for {view}')
    expected=data['sha256']
    missing=sorted(n for n in expected.keys()-paths.keys() if not (allow_sparse and optional(n)))
    changed=sorted(n for n in paths if expected.get(n)!=paths[n])
    require(not missing and not changed,f'{view} missing {missing[:6]}, changed or extra {changed[:6]}')
    return dict(view=view,files_checked=len(paths),optical_meshes_checked=meshes,film_sha256=hashfile(movie),
                seconds=detail['display_seconds'],device=device,minimum_psnr_db=detail['minimum_psnr_db'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views',nargs='+',choices=VIEWS,default=list(VIEWS))
    parser.add_argument('--create',action='store_true')
    parser.add_argument('--allow-sparse',action='store_true',help='A Git-only copy without the two complete optical sequences')
    a=parser.parse_args()
    if a.create and a.allow_sparse:parser.error('Only full releases may produce a new receipt')
    report=check_physics(HERE,not a.allow_sparse)
    check_experiments(HERE)
    print('Checked evidence for',report['verified_mechanical_states'],'states')
    for name in a.views:
        print(json.dumps(verify_view(HERE,name,a.create,a.allow_sparse),allow_nan=False))


if __name__=='__main__':
    main()

