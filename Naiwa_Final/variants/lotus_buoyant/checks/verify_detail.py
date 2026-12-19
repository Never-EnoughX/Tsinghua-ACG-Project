"""Check the returned high-resolution oblique film against its actual MP4 clock and source meshes."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import re
import struct

from film.encode_fixed_side import atoms,child,media_clock
from film.lotus_frame_inputs import common_digest,frame_digest,sha
from film.playback_timing import DISPLAY_FPS,PHYSICAL_FPS,PLAYBACK_SPEED

HERE=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_stream(movie,dimensions=(1920,1080)):
    moov=child(memoryview(movie.read_bytes()),b'moov')
    tracks=[child(value,b'mdia') for name,value in atoms(moov) if name==b'trak']
    video=next(stream for stream in tracks if child(stream,b'hdlr')[8:12]==b'vide')
    table=child(child(video,b'minf'),b'stbl')
    codec,sample=next(atoms(child(table,b'stsd')[8:]))
    width,height=struct.unpack_from('>HH',sample,24)
    count=struct.unpack_from('>I',child(table,b'stsz'),8)[0]
    if (width,height,count)!=(*dimensions,468) or codec not in (b'avc1',b'avc3'):
        raise ValueError(f'Expected 468 H.264 pictures in {dimensions}')
    return media_clock(movie,count)


def verify(directory,expected_sha=None,render_directory=None,*,showcase=False):
    if showcase:
        from rendering.showcase_camera import camera_pose,camera_id,NAME,WIDTH,HEIGHT,SAMPLES
    else:
        from rendering.detail_camera import camera_pose,camera_id
        from rendering.render_detail import WIDTH,SAMPLES
        NAME,HEIGHT='Detail',WIDTH*9//16
    label=NAME.lower()
    directory=Path(directory)
    cache=directory/'cache'
    results=directory/'results'
    movie=directory/f'Naiwa_Lotus_Buoyant_{NAME}.mp4'
    proof=read(results/f'{label}_playback.json')
    digest=sha(movie)
    if expected_sha and digest!=expected_sha.lower():raise ValueError('Transfer checksum differs from MP4')
    eye,focus,lens=camera_pose()
    pose=[list(eye),list(focus),float(lens)]
    look=[b-a for a,b in zip(eye,focus)]
    unit=[v/math.dist(eye,focus) for v in look]
    if not -.999999<unit[2]<-.000001:raise ValueError('Expected a fixed downward oblique camera')
    direction=proof['view_direction_world']
    if len(direction)!=3 or not all(math.isclose(a,b,abs_tol=1.e-7) for a,b in zip(direction,unit)):
        raise ValueError('Encoded view direction disagrees with physical camera')
    ref=dict(file=movie.name,sha256=digest,frames=468,entry_frames=144,rabbit_frames=324,width=WIDTH,height=HEIGHT,
             samples=SAMPLES,physical_fps=PHYSICAL_FPS,display_fps=str(DISPLAY_FPS),playback_speed=str(PLAYBACK_SPEED),
             physical_seconds=468/PHYSICAL_FPS,display_seconds=float(468/DISPLAY_FPS),camera=pose,decoded_frames=468,
             mp4_clock=check_stream(movie,(WIDTH,HEIGHT)))
    for key,value in ref.items():
        if proof.get(key)!=value:raise ValueError(f'Encoded data mismatch: {key}')
    scores=proof['psnr_db_by_frame']
    if len(scores)!=468 or any(not math.isfinite(v) or v<26 for v in scores) or proof['minimum_psnr_db']!=min(scores):
        raise ValueError('The 468 decoded-picture comparisons did not pass')
    shot=camera_id()
    framing=read(results/f'{label}_framing.json')
    if showcase:
        if (framing['dimensions']!=[WIDTH,HEIGHT] or framing['pose']!=pose or framing['camera_id']!=shot
                or not framing['passed'] or framing['film_frames']!=468
                or framing['recorded_states']!={'entry':145,'rabbit':325}
                or min(framing['smallest_border_margins_px'])<.02*min(WIDTH,HEIGHT)):
            raise ValueError('Incomplete, cropped or incorrect master camera')
    else:
        selected=framing['cameras'][framing['production_pose']]
        if (framing['raster']!=[WIDTH,HEIGHT] or selected['pose']!=pose or not selected['events']):
            raise ValueError('The selected oblique camera is absent from the projected geometry audit')
        for name in ('cache/contact.npz','cache/lotus.npz','cache/scan_closed.npz','cache/entry_water/body_coupled.npz','../../assets/naiwa/Naiwa.obj'):
            if sha(directory/name)!=framing['sources'][name]:raise ValueError(f'Framing audit source mismatch for {name}')
    hashes={}
    for section,count in [('entry',144),('rabbit',324)]:
        water=cache/('entry_water' if section=='entry' else 'water')
        track=water/'body_coupled.npz' if section=='entry' else cache/'contact.npz'
        leaf=water/'lotus.npz' if section=='entry' else cache/'lotus.npz'
        if showcase and framing['source_sha256'][section]!=dict(track=sha(track),leaf=sha(leaf),optical_manifest=sha(water/'manifest.json')):
            raise ValueError(f'Camera bounds belong to another {section} simulation')
        source=(Path(render_directory)/section/'lotus-render.json' if render_directory else
                results/f'{label}_inputs'/(section+'.json'))
        scenes={post:common_digest(section,shot,WIDTH,SAMPLES,water,track,leaf,post,source_manifest=None if render_directory else source)
                for post in ('OPENIMAGEDENOISE_GPU','OPENIMAGEDENOISE_CPU')}
        rows=read(source)
        if set(rows)!={f'frame_{i:04d}.png' for i in range(count)}:raise ValueError(f'Incomplete {section} image sequence')
        optical=read(water/'manifest.json')['frames']
        if len(optical)!=count+1:raise ValueError(f'Wrong number of {section} optical states')
        for i in range(count):
            row=rows[f'frame_{i:04d}.png']
            if row.get('denoiser') not in scenes:raise ValueError('Unknown Cycles denoising device')
            scene=scenes[row['denoiser']]
            state=optical[i]
            name=f'F{i:04d}.npz'
            if state['index']!=i or state['file']!=name or abs(state['time']-i/PHYSICAL_FPS)>2e-5:
                raise ValueError(f'Unexpected optical state in {section} frame {i}')
            water_hash=sha(water/name)
            expected=dict(frame=i,digest=frame_digest(scene,water_hash,i),water=name,water_sha256=water_hash,
                          camera=pose[0],focus=pose[1],lens=pose[2],samples=SAMPLES,cast_shadow=True,
                          renderer='Cycles')
            if any(row.get(key)!=value for key,value in expected.items()) or not re.fullmatch(r'[0-9a-f]{64}',row.get('png_sha256','')):
                raise ValueError(f'Incorrect detailed Cycles input in {section} frame {i}')
        sheet=results/'detail_stills/Detail_Contact.jpg'
        if not showcase and section=='rabbit' and render_directory is None:
            stills=read(sheet.with_suffix('.json'))
            if (stills['camera_id']!=shot or stills['sheet_jpg_sha256']!=sha(sheet) or stills['crop_scale']!=1 or
                    [r['frame'] for r in stills['frames']]!=[35,199,250]):
                raise ValueError('Detail sheet is not bound to its three production images')
            for still in stills['frames']:
                i=still['frame']
                row=rows[f'frame_{i:04d}.png']
                if (still['source_png_sha256']!=row['png_sha256'] or still['source_digest']!=row['digest'] or
                        still['display_seconds']!=float((144+i)/DISPLAY_FPS)):
                    raise ValueError(f'Detail still differs from encoded source image {i}')
        hashes[section]=sha(source)
    if proof['input_manifests_sha256']!=hashes:raise ValueError('Returned frame manifests differ from encoding inputs')
    for key,path in [('contact_sha256',cache/'contact.npz'),('entry_water_manifest_sha256',cache/'entry_water/manifest.json'),
                     ('water_manifest_sha256',cache/'water/manifest.json')]:
        if proof[key]!=sha(path):raise ValueError(f'Different cached physical inputs for {key}')
    return dict(sha256=digest,frames=468,dimensions=[WIDTH,HEIGHT],samples=SAMPLES,display_seconds=ref['display_seconds'],
                display_fps=str(DISPLAY_FPS),camera_id=shot,minimum_decoded_psnr_db=min(scores),
                input_manifests_sha256=hashes,mp4_clock=ref['mp4_clock'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--movie-sha256')
    cli.add_argument('--render-directory',type=Path)
    args=cli.parse_args()
    print(json.dumps(verify(HERE,args.movie_sha256,args.render_directory),indent=2))
