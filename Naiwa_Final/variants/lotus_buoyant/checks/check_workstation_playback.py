"""Independently read back a returned H.264 movie in Blender on the receiving computer.

The production encoder compares every source frame against a decoded picture.
This separate pass checks temporal continuity on the returned file at native
size, sampling one pixel out of 16, and rechecks the available source stills.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from tempfile import TemporaryDirectory

import bpy
import numpy as np

HERE=Path(__file__).resolve().parents[1]
from checks.check_movie import rgb
from checks.check_showcase_pixels import pixel_box,motion_estimate
from film.encode_fixed_view import set_scene_size
from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS
from cluster.render_queue import VIEWS
from checks.verify_detail import check_stream


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def gallery(view):
    results=HERE/'results'
    stills=results/(view+'_stills')
    if view=='fixed_side':
        return {r['film_frame']:stills/r['file'] for r in read(stills/'times.json')}
    if view=='showcase':
        photos={}
        for path in stills.glob('*.png'):
            section,n=path.stem.lower().split('_')
            data=read(results/(view+'_inputs')/(section+'.json'))
            if data[f'frame_{n}.png']['png_sha256']!=sha(path):
                raise ValueError('This validation still is not from the encoded sequence')
            photos[int(n)+(144 if section=='rabbit' else 0)]=path
        return photos
    return {}


def run(view,quick=False):
    movie=HERE/f'Naiwa_Lotus_Buoyant_{VIEWS[view]}.mp4'
    results=HERE/'results'
    source=read(results/(view+'_playback.json'))
    w,h=source['width'],source['height']
    n=source['frames']
    if n!=468 or source['sha256']!=sha(movie) or check_stream(movie,(w,h))!=source['mp4_clock']:
        raise ValueError('Returned movie failed checksum or stream checks')
    photos=gallery(view)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    set_scene_size(scene,w,h)
    strip=scene.sequence_editor_create().strips.new_movie('Presentation',str(movie),channel=1,frame_start=1)
    raw=strip.elements[0]
    if strip.frame_duration!=n or abs(strip.fps-float(DISPLAY_FPS))>.0001 or (raw.orig_width,raw.orig_height)!=(w,h):
        raise ValueError('Movie duration, rate or dimensions changed after transfer')
    scene.render.image_settings.media_type='IMAGE'
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.image_settings.color_depth='8'
    scene.render.image_settings.compression=0
    frames=list(range(n))
    if quick:
        frames=sorted(set(photos)|{0,1,34,54,80,102,143,144,145,178,199,225,342,343,344,345,385,386,387,
                                   388,389,390,391,392,393,394,395,396,430,467})
    previous=None
    levels=[]
    motions=[]
    if view=='showcase':
        steps=read(results/'showcase_motion.json')['current']['measurements']
        track={r['first_movie_frame']:r for r in steps}
        if sorted(track)!=list(range(375,467)):
            raise ValueError('Missing camera projections near the reported contact')
        boxes=np.array([pixel_box(r) for r in steps])
        extent=(*boxes[:,:2].min(axis=0),*boxes[:,2:].max(axis=0))
        prior_cut=None
    scene.frame_start=1
    scene.frame_end=n
    with TemporaryDirectory(prefix='readback-',dir=HERE) as folder:
        tmp=Path(folder)/'picture.png'
        scene.render.filepath=str(tmp)
        for i in frames:
            scene.frame_set(i+1)
            bpy.ops.render.render(write_still=True)
            if view=='showcase' and i>=375:
                im,cut=rgb(tmp,native_box=extent)
                if prior_cut is not None and levels[-1]['index']==i-1:
                    event=track[i-1]
                    u,v,right,bottom=pixel_box(event)
                    idx=np.s_[v-extent[1]:bottom-extent[1],u-extent[0]:right-extent[0]]
                    estimate=motion_estimate(prior_cut[idx],cut[idx],event,search=3)
                    motions.append(dict(first_frame=i-1,display_s=event['start_s'],
                                        estimate_px=estimate['estimated_edge_motion_px'],
                                        closest_integer_px=estimate['integer_match_xy_px'],
                                        edges=estimate['edge_pixels']))
                prior_cut=cut
            else:
                im=rgb(tmp)
            if im.shape!=(h//4,w//4,3) or not np.isfinite(im).all() or np.std(im)<.025:
                raise ValueError(f'Blank or malformed picture at {i}')
            # Report luminance changes on stable background areas separately.
            # The three supplementary cameras have different framing, so this
            # specific measure applies only to the locked master.
            y=im@np.array([.2126,.7152,.0722],np.float32)
            row=dict(index=i,luma=float(y.mean()))
            if view=='showcase':
                edge=np.r_[y[:18,:18].ravel(),y[-18:,:18].ravel(),y[:18,-18:].ravel(),y[-18:,-18:].ravel()]
                row['corner_luma']=float(edge.mean())
            if previous is not None and levels[-1]['index']==i-1:
                row['mean_absolute_change']=float(np.abs(im-previous).mean())
                if view=='showcase':
                    row['corner_delta']=abs(row['corner_luma']-levels[-1]['corner_luma'])
            if i in photos:
                err=float(np.mean((rgb(photos[i])-im)**2))
                row['psnr_db']=-10.*np.log10(max(1.e-12,err))
                if row['psnr_db']<26:raise ValueError(f'Frame {i} did not match the returned still')
            levels.append(row)
            previous=im
            if i%48==0:print('Received movie frame',view,i,flush=True)
    if source['sha256']!=sha(movie):raise ValueError('File changed during decoding')
    jumps=[v for v in levels if 'mean_absolute_change' in v]
    summary=dict(sha256=source['sha256'],frames=n,decoded_here=len(frames),dimensions=[w,h],
                 fps=str(DISPLAY_FPS),full_pass=not quick,observations=levels,
                 largest_change_index=max(jumps,key=lambda x:x['mean_absolute_change'])['index'],
                 worst_absolute_change=max(v['mean_absolute_change'] for v in jumps),
                 still_indices=sorted(photos),identical_neighbors=[v['index'] for v in jumps if not v['mean_absolute_change']],
                 scope='Receiving workstation. Zero-based display frames, nonlinear RGB at a four-pixel stride. The encoder separately tested every frame against the matching source.')
    if view=='showcase':
        if not quick and len(motions)!=92:raise ValueError('Incomplete close inspection of the encoded motion')
        summary['late_native_scan_motion']=dict(
            scope='Full-resolution RGB edge translation estimates in a moving analysis rectangle around toy 5. The decoded pictures and the simulation are unchanged.',
            intervals=motions,peak=max(motions,key=lambda e:e['estimate_px']),
            at_20_3125_s=next(e for e in motions if e['first_frame']==390))
        summary['max_corner_luma_step']=max(v['corner_delta'] for v in jumps)
        late=[v for v in jumps if 375<=v['index']<468]
        summary['late_max_mean_absolute_change']=max(v['mean_absolute_change'] for v in late)
        summary['reported_step_mean_absolute_change']=next(v['mean_absolute_change'] for v in jumps if v['index']==391)
    suffix='_quick' if quick else ''
    dest=results/(view+'_workstation_readback'+suffix+'.json')
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print('Readback',view,{k:v for k,v in summary.items() if k!='observations'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--view',choices=VIEWS,default='showcase')
    p.add_argument('--quick',action='store_true')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    run(args.view,args.quick)
