"""Verify a returned MP4 and its small Cycles input manifests against the frozen scene."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import re
import struct

from film.encode_fixed_side import atoms, child, media_clock
from rendering.fixed_side_camera import camera_pose
from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED
from rendering.render_fixed_side import HERE, SAMPLES, inputs
from measurements.immersion_timing import illustration_times


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_inputs(folder):
    eye,focus,lens=camera_pose()
    tables={}
    for section,count in [('entry',144),('rabbit',324)]:
        manifest=folder/(section+'.json')
        expected=inputs(section,source_manifest=manifest)
        rows=read(manifest)
        if len(expected)!=count or set(rows)!={f'frame_{i:04d}.png' for i in range(count)}:
            raise ValueError(f'{section} must have exactly {count} source frames')
        for i,(digest,water_hash,water_file) in expected.items():
            row=rows[f'frame_{i:04d}.png']
            device=row.get('denoiser')
            match={'digest':expected.signature(i,device),'frame':i,'water':water_file,'water_sha256':water_hash,
                   'camera':list(eye),'focus':list(focus),'lens':lens,'samples':SAMPLES,
                   'renderer':'Cycles','cast_shadow':True}
            if any(row.get(key)!=value for key,value in match.items()):
                raise ValueError(f'{section} frame {i} differs from the frozen scene')
            if not re.fullmatch(r'[0-9a-f]{64}',str(row.get('png_sha256',''))):
                raise ValueError(f'{section} frame {i} lacks a Cycles output checksum')
        tables[section]=rows
    return tables


def verify(directory,expected_sha=None):
    report=directory/'results/fixed_side_playback.json'
    observation=read(report)
    movie=directory/'Naiwa_Lotus_Buoyant_FixedSide.mp4'
    digest=sha(movie)
    if expected_sha and digest!=expected_sha.lower():raise ValueError('Movie differs from the transfer checksum')
    moov=child(memoryview(movie.read_bytes()),b'moov')
    streams=[child(value,b'mdia') for name,value in atoms(moov) if name==b'trak']
    video=next(s for s in streams if child(s,b'hdlr')[8:12]==b'vide')
    table=child(child(video,b'minf'),b'stbl')
    codec,sample=next(atoms(child(table,b'stsd')[8:]))
    dimensions=struct.unpack_from('>HH',sample,24)
    sample_count=struct.unpack_from('>I',child(table,b'stsz'),8)[0]
    if codec not in (b'avc1',b'avc3') or dimensions!=(1280,720) or sample_count!=468:
        raise ValueError('The actual MP4 must contain 468 H.264 pictures at 1280 × 720')
    values=dict(file=movie.name,sha256=digest,width=1280,height=720,frames=468,entry_frames=144,rabbit_frames=324,
                display_fps=str(DISPLAY_FPS),physical_fps=PHYSICAL_FPS,playback_speed=str(PLAYBACK_SPEED),
                physical_seconds=468/PHYSICAL_FPS,display_seconds=float(468/DISPLAY_FPS),decoded_frames=468,
                mp4_clock=media_clock(movie,468))
    if any(observation.get(k)!=v for k,v in values.items()):raise ValueError('Decoded MP4 proof, actual container clock or identity differs')
    if observation.get('camera')!=json.loads(json.dumps(camera_pose())):raise ValueError('Fixed camera differs from the scene')
    scores=observation['psnr_db_by_frame']
    if (len(scores)!=468 or any(not math.isfinite(v) or v<26 for v in scores) or
            observation['minimum_psnr_db']!=min(scores)):
        raise ValueError('468 successful source-versus-decoded picture comparisons required')
    manifests=directory/'results/fixed_side_inputs'
    tables=verify_inputs(manifests)
    stills=directory/'results/fixed_side_stills'
    moments=read(stills/'times.json')
    if moments!=observation['events']:raise ValueError('Event still indices differ from the encoding report')
    measured=read(directory/'results/resurfacing.json')
    if measured['track_sha256']!=sha(directory/'cache/contact.npz'):
        raise ValueError('Stale dive observations')
    phases={r['bunny']:illustration_times(directory/'results',r,measured['track_sha256'])
            for r in measured['bunnies'] if r['passed']}
    seen=set()
    for ev in moments:
        index=ev['film_frame']
        if not isinstance(index,int) or not 144<=index<468:raise ValueError('Event frame outside rabbit interval')
        expected=phases[ev['bunny']][ev['event']]
        if index!=144+round(expected*PHYSICAL_FPS) or abs(ev['physics_event_s']-6.-expected)>1.e-7:
            raise ValueError('Illustration does not match the local surface evidence')
        if abs(ev['sample_display_s']-float(index/DISPLAY_FPS))>1.e-8:raise ValueError('Incorrect event frame clock')
        if abs(ev['physics_event_s']-index/PHYSICAL_FPS)>.5/PHYSICAL_FPS+1.e-8:raise ValueError('Incorrect physical event time')
        image=stills/ev['file']
        if image.parent!=stills or image.suffix!='.png':raise ValueError('Invalid event still name')
        checks=(sha(image),ev['png_sha256'],tables['rabbit'][f'frame_{index-144:04d}.png']['png_sha256'])
        if len(set(checks))!=1:raise ValueError(f'Unexpected event still for frame {index}')
        seen.add((ev['bunny'],ev['event']))
    required={(j,kind) for j in range(1,5) for kind in ('below_nearby_gauges','lowest_center','fully_submerged','afloat')}
    if seen!=required or len(moments)!=len(required):
        raise ValueError('Each of the four diving toys requires four distinct water observations')
    for bunny in range(1,5):
        if not (stills/f'Rabbit_{bunny:02d}_Water_Sequence.jpg').is_file():raise FileNotFoundError(f'Bunny {bunny} comparison sheet')
    receipt=read(manifests/'return_receipt.json')
    reference=dict(physical_fps=PHYSICAL_FPS,display_fps=str(DISPLAY_FPS),frames=468,
                   contact_sha256=sha(directory/'cache/contact.npz'),
                   optical_manifest_sha256=sha(directory/'cache/water/manifest.json'),minimum_decode_psnr_db=min(scores))
    if any(receipt.get(k)!=v for k,v in reference.items()):raise ValueError('Return receipt references different physics or optics')
    receipt_paths=[movie,report,stills/'times.json',manifests/'entry.json',manifests/'rabbit.json']
    receipt_paths.extend(stills/ev['file'] for ev in moments)
    expected={f.relative_to(directory).as_posix():sha(f) for f in receipt_paths}
    if receipt['files_sha256']!=expected:raise ValueError('Some returned file differs from the encoding host receipt')
    return dict(movie_sha256=digest,frames=468,entry_sources=144,rabbit_sources=324,
                entry_manifest_sha256=sha(manifests/'entry.json'),rabbit_manifest_sha256=sha(manifests/'rabbit.json'),
                playback_report_sha256=sha(report),display_fps=str(DISPLAY_FPS),display_seconds=float(468/DISPLAY_FPS),
                minimum_decoded_psnr_db=min(scores),event_stills=len(moments))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movie-sha256',help='Optional checksum obtained at the encoding host')
    args=parser.parse_args()
    print(json.dumps(verify(HERE,args.movie_sha256),indent=2))
