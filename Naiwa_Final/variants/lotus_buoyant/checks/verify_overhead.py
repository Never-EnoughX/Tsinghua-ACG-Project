"""Verify the complete overhead MP4 and both returned Cycles source manifests."""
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
from film.lotus_frame_inputs import common_digest, frame_digest, sha
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED

HERE=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def stream_info(movie):
    moov=child(memoryview(movie.read_bytes()),b'moov')
    streams=[child(data,b'mdia') for name,data in atoms(moov) if name==b'trak']
    video=next(s for s in streams if child(s,b'hdlr')[8:12]==b'vide')
    table=child(child(video,b'minf'),b'stbl')
    codec,sample=next(atoms(child(table,b'stsd')[8:]))
    dimensions=struct.unpack_from('>HH',sample,24)
    frames=struct.unpack_from('>I',child(table,b'stsz'),8)[0]
    if codec not in (b'avc1',b'avc3') or dimensions!=(1280,720) or frames!=468:
        raise ValueError('Expected 468 H.264 video samples at 1280 × 720')
    return media_clock(movie,frames)


def verify(directory,expected_sha=None,render_directory=None):
    from rendering.overhead_camera import camera_pose
    from rendering.render_overhead import camera_id
    directory=Path(directory)
    results=directory/'results'
    cache=directory/'cache'
    movie=directory/'Naiwa_Lotus_Buoyant_Overhead.mp4'
    qa=read(results/'overhead_playback.json')
    digest=sha(movie)
    if expected_sha and digest!=expected_sha.lower():raise ValueError('Unexpected movie transfer checksum')
    eye,focus,lens=camera_pose()
    camera=[list(eye),list(focus),lens]
    if any(abs(a-b)>1.e-8 for a,b in zip(eye[:2],focus[:2])) or eye[2]<=focus[2]:
        raise ValueError('The camera must point straight down')
    count=468
    basic=dict(file=movie.name,sha256=digest,width=1280,height=720,frames=count,
               entry_frames=144,rabbit_frames=324,physical_fps=PHYSICAL_FPS,
               display_fps=str(DISPLAY_FPS),playback_speed=str(PLAYBACK_SPEED),
               physical_seconds=count/PHYSICAL_FPS,display_seconds=float(count/DISPLAY_FPS),
               mp4_clock=stream_info(movie),decoded_frames=count,camera=camera,view_direction_world=[0.,0.,-1.])
    for key,value in basic.items():
        if qa.get(key)!=value:raise ValueError(f'The movie or decode evidence disagrees on {key}')
    psnr=qa['psnr_db_by_frame']
    if (len(psnr)!=count or any(not math.isfinite(v) or v<26 for v in psnr) or
            qa['minimum_psnr_db']!=min(psnr)):
        raise ValueError('Full decoded-picture comparison failed')
    manifest_hashes={}
    shot=camera_id()
    if not shot.startswith('overhead_'):raise ValueError('Incorrect camera identity')
    framing=read(results/'overhead_framing.json')
    if (framing['camera_id']!=shot or framing['pose']!=camera or framing['film_frames']!=468 or
        framing['recorded_states']!={'entry':145,'rabbit':325} or min(framing['smallest_border_margins_px'])<=0):
        raise ValueError('The full-scene framing audit does not match the overhead view')
    for section,n in [('entry',144),('rabbit',324)]:
        water=cache/('entry_water' if section=='entry' else 'water')
        track=water/'body_coupled.npz' if section=='entry' else cache/'contact.npz'
        leaf=water/'lotus.npz' if section=='entry' else cache/'lotus.npz'
        if framing['source_sha256'][section]!={'track':sha(track),'leaf':sha(leaf),'optical_manifest':sha(water/'manifest.json')}:
            raise ValueError(f'Different {section} geometric inputs in the framing audit')
        local_manifest=(Path(render_directory)/section/'lotus-render.json' if render_directory else
                        results/'overhead_inputs'/(section+'.json'))
        scenes={post:common_digest(section,shot,1280,40,water,track,leaf,post,source_manifest=None if render_directory else local_manifest)
                for post in ('OPENIMAGEDENOISE_GPU','OPENIMAGEDENOISE_CPU')}
        rows=read(local_manifest)
        if set(rows)!={f'frame_{i:04d}.png' for i in range(n)}:
            raise ValueError(f'The {section} source sequence is incomplete')
        optical=read(water/'manifest.json')['frames']
        if len(optical)!=n+1:raise ValueError(f'Wrong {section} optical sample count')
        for i in range(n):
            row=rows[f'frame_{i:04d}.png']
            if row.get('denoiser') not in scenes:raise ValueError('Unknown Cycles denoising device')
            scene=scenes[row['denoiser']]
            physical=optical[i]
            frame_name=f'F{i:04d}.npz'
            if physical['index']!=i or physical['file']!=frame_name or abs(physical['time']-i/PHYSICAL_FPS)>2e-5:
                raise ValueError(f'Wrong {section} optical frame or source time at {i}')
            water_hash=sha(water/frame_name)
            expected=dict(digest=frame_digest(scene,water_hash,i),water=frame_name,water_sha256=water_hash,
                          camera=camera[0],focus=camera[1],lens=lens,samples=40,renderer='Cycles',
                          cast_shadow=True,frame=i)
            if any(row.get(k)!=v for k,v in expected.items()) or not re.fullmatch(r'[0-9a-f]{64}',row.get('png_sha256','')):
                raise ValueError(f'Frame {section} {i} differs from the frozen physics or camera')
        manifest_hashes[section]=sha(local_manifest)
    if qa.get('input_manifests_sha256')!=manifest_hashes:raise ValueError('Encoded input manifests differ from returned sources')
    for key,path in [('contact_sha256',cache/'contact.npz'),('entry_water_manifest_sha256',cache/'entry_water/manifest.json'),
                     ('water_manifest_sha256',cache/'water/manifest.json')]:
        if qa.get(key)!=sha(path):raise ValueError(f'Wrong frozen physical source for {key}')
    return dict(movie_sha256=digest,frames=count,display_seconds=basic['display_seconds'],display_fps=basic['display_fps'],
                camera_id=shot,mp4_clock=basic['mp4_clock'],minimum_decoded_psnr_db=min(psnr),input_manifests_sha256=manifest_hashes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie-sha256')
    p.add_argument('--render-directory',type=Path,help='Use the manifests from a fresh local render')
    args=p.parse_args()
    print(json.dumps(verify(HERE,args.movie_sha256,args.render_directory),indent=2))
