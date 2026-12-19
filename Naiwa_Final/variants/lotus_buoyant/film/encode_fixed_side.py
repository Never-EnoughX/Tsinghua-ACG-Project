"""Encode the fixed side view at 4/5 speed; verify every decoded picture in order."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fractions import Fraction
import json
import shutil
import struct

import numpy as np

HERE=Path(__file__).resolve().parents[1]
from rendering.fixed_side_camera import camera_pose
from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED, set_display_clock
from rendering.render_fixed_side import WORK, SECTIONS, WIDTH, inputs, pending, selected
from measurements.immersion_timing import illustration_times

HEIGHT=WIDTH*9//16


def atoms(data):
    offset=0
    while offset<len(data):
        if len(data)-offset<8:raise ValueError('Truncated MP4 box.')
        length,kind=struct.unpack_from('>I4s',data,offset)
        header=8
        if length==1:
            length=struct.unpack_from('>Q',data,offset+8)[0]
            header=16
        elif length==0:length=len(data)-offset
        if length<header or offset+length>len(data):raise ValueError('Invalid MP4 box length.')
        yield kind,data[offset+header:offset+length]
        offset+=length


def child(data,kind):
    return next(value for name,value in atoms(data) if name==kind)


def media_clock(path,count):
    """Verify the actual MP4 sample-time table, independently of decoder FPS rounding."""
    moov=child(memoryview(path.read_bytes()),b'moov')
    tracks=[child(track,b'mdia') for name,track in atoms(moov) if name==b'trak']
    mdia=next(track for track in tracks if child(track,b'hdlr')[8:12]==b'vide')
    mdhd=child(mdia,b'mdhd')
    scale=struct.unpack_from('>I',mdhd,20 if mdhd[0]==1 else 12)[0]
    stbl=child(child(mdia,b'minf'),b'stbl')
    stts=child(stbl,b'stts')
    groups=struct.unpack_from('>I',stts,4)[0]
    samples=[struct.unpack_from('>II',stts,8+i*8) for i in range(groups)]
    if (sum(n for n,_ in samples)!=count or
            any(delta==0 or Fraction(scale,delta)!=DISPLAY_FPS for _,delta in samples)):
        raise ValueError(f'MP4 sample clock disagrees with {DISPLAY_FPS}: {scale}, {samples}')
    return dict(timescale=scale,sample_delta=samples[0][1],frames=count)


def scene_settings(scene):
    scene.view_settings.view_transform='Standard'
    scene.view_settings.look='None'
    scene.render.dither_intensity=0
    scene.render.resolution_x=WIDTH;scene.render.resolution_y=HEIGHT
    scene.render.resolution_percentage=100
    set_display_clock(scene)
    scene.render.use_sequencer=True


def read_back(path,entry_count,tail_count):
    import bpy
    from checks.check_movie import rgb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene_settings(scene)
    strip=scene.sequence_editor_create().strips.new_movie('Encoded fixed side view',str(path),channel=1,frame_start=1)
    count=entry_count+tail_count
    media=strip.elements[0]
    if (strip.frame_duration!=count or abs(strip.fps-float(DISPLAY_FPS))>1e-4
            or (media.orig_width,media.orig_height)!=(WIDTH,HEIGHT)):
        raise ValueError('Decoded movie duration, frame rate or dimensions differ from its sources.')
    output=WORK/'decoded-check.png'
    scene.render.image_settings.media_type='IMAGE'
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_depth='8'
    scene.render.image_settings.compression=0
    scene.render.filepath=str(output)
    comparisons=[]
    for i in range(count):
        scene.frame_set(i+1)
        bpy.ops.render.render(write_still=True)
        section='entry' if i<entry_count else 'rabbit'
        index=i if section=='entry' else i-entry_count
        original=WORK/section/f'frame_{index:04d}.png'
        decoded=rgb(output)
        if np.std(decoded)<.025:raise ValueError(f'Blank decoded frame {i}.')
        mse=float(np.mean((decoded-rgb(original))**2))
        psnr=-10*np.log10(max(mse,1.e-12))
        if psnr<26:raise ValueError(f'Movie frame {i} differs from {original.name}: {psnr:.2f} dB')
        comparisons.append(round(float(psnr),3))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return comparisons


def export_event_stills(entry_count,tail,*,publish=False):
    selected('rabbit',len(tail))
    observation=json.loads((HERE/'results/resurfacing.json').read_text())
    # The preview pass only has the frames nearest the measured gauges.
    # Keep those separate from full-length return-to-surface illustrations.
    directory=HERE/'results/fixed_side_stills' if publish else WORK/'preview_stills'
    directory.mkdir(exist_ok=True,parents=True)
    timing=[]
    for row in observation['bunnies']:
        if not row['passed']:continue
        phases=illustration_times(HERE/'results',row,observation['track_sha256'])
        if not publish:
            phases.pop('afloat')
            phases['gauge_return']=float(row['afloat_from_t_s'])
        for name,stamp in phases.items():
            i=min(round(stamp*PHYSICAL_FPS),len(tail)-1)
            if pending('rabbit',[i],tail):raise ValueError(f'Event still {i} does not verify.')
            source=WORK/'rabbit'/f'frame_{i:04d}.png'
            dest=directory/f'Rabbit_{row["bunny"]:02d}_{name}.png'
            shutil.copyfile(source,dest)
            sample=entry_count+i
            timing.append(dict(bunny=row['bunny'],event=name,physics_event_s=stamp+entry_count/PHYSICAL_FPS,
                film_frame=sample,sample_display_s=float(sample/DISPLAY_FPS),file=dest.name,png_sha256=sha(dest)))
    (directory/'times.json').write_text(json.dumps(timing,indent=2))
    return timing


def run():
    import bpy
    from film.assemble_film import add_sequence
    tables={s:inputs(s) for s in SECTIONS}
    for section,table in tables.items():
        missing=pending(section,table,table)
        if missing:raise ValueError(f'{section}: {len(missing)} missing or stale images, beginning {missing[:5]}')
    entry_count,tail_count=(len(tables[s]) for s in SECTIONS)
    events=export_event_stills(entry_count,tables['rabbit'],publish=True)
    count=entry_count+tail_count
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene_settings(scene)
    strips=scene.sequence_editor_create()
    add_sequence(strips,'Glass-tank entry',WORK/'entry',entry_count,1)
    add_sequence(strips,'Sliding, immersion and resurfacing',WORK/'rabbit',tail_count,entry_count+1)
    scene.frame_start=1;scene.frame_end=count
    scene.render.image_settings.media_type='VIDEO';scene.render.image_settings.file_format='FFMPEG'
    codec=scene.render.ffmpeg
    codec.format='MPEG4';codec.codec='H264'
    codec.constant_rate_factor='HIGH';codec.ffmpeg_preset='GOOD'
    dest=HERE/'Naiwa_Lotus_Buoyant_FixedSide.mp4'
    temporary=WORK/'fixed-side-encoding.mp4'
    scene.render.filepath=str(temporary)
    bpy.ops.render.render(animation=True)
    clock=media_clock(temporary,count)
    psnr=read_back(temporary,entry_count,tail_count)
    digest=sha(temporary)
    temporary.replace(dest)
    proof=dict(file=dest.name,sha256=digest,width=WIDTH,height=HEIGHT,display_fps=str(DISPLAY_FPS),
          physical_fps=PHYSICAL_FPS,playback_speed=str(PLAYBACK_SPEED),frames=count,entry_frames=entry_count,
          rabbit_frames=tail_count,physical_seconds=count/PHYSICAL_FPS,display_seconds=float(count/DISPLAY_FPS),
          camera=camera_pose(),mp4_clock=clock,decoded_frames=len(psnr),minimum_psnr_db=min(psnr),
          psnr_db_by_frame=psnr,events=events)
    out=HERE/'results/fixed_side_playback.json'
    partial=out.with_suffix('.new');partial.write_text(json.dumps(proof,indent=2));partial.replace(out)
    print(f'{dest.name}: {count} verified pictures at {DISPLAY_FPS} fps.',flush=True)


if __name__=='__main__':run()
