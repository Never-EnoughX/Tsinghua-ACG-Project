"""Quantify the originally reported jolt on the unmodified Cycles stills."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from film.lotus_frame_inputs import sha
from rendering.showcase_camera import WIDTH, HEIGHT, camera_id

HERE=Path(__file__).resolve().parents[1]
RESULTS=HERE/'results'


def pixel_box(motion):
    # Blender and Pillow both supply the native image as a top-left ROI
    # to the estimator. Twelve extra pixels are kept on each side.
    x,y,r,b=np.rint(motion['box_before_xyxy_px']).astype(int)+np.array([-4,-4,4,4])
    if x<12 or y<12 or b>HEIGHT-12 or r>WIDTH-12:raise ValueError('Missing surrounding pixels')
    return tuple(int(v) for v in (x-12,y-12,r+12,b+12))


def motion_estimate(a,c,motion,search=8):
    # A full-pixel translation search detects multi-pixel jolts. A separate
    # brightness-constancy fit estimates the translation of strong edges.
    # Neither measurement is fed back to the animation or renderer.
    u,v,w,h=pixel_box(motion)
    x,y,r,b=u+12,v+12,w-12,h-12
    if a.shape!=c.shape or a.shape!=(h-v,w-u,3) or not 1<=search<=11:
        raise ValueError('Invalid motion patches')
    a,c=np.asarray(a,dtype=np.float64),np.asarray(c,dtype=np.float64)
    patch=a[12:-12,12:-12]
    def distance(i,j):
        return float(np.mean(abs(patch-c[12+j:b-y+12+j,12+i:r-x+12+i])))
    offsets=range(-search,search+1)
    best,ix,iy=min((distance(i,j),i,j) for i in offsets for j in offsets)
    dy,dx=np.gradient((a+c)*.5,axis=(0,1))
    selected=np.zeros(a.shape[:2],bool)
    selected[12:-12,12:-12]=True
    selected&=(dx**2+dy**2).sum(axis=2)>11.
    design=np.stack([dx[selected].ravel(),dy[selected].ravel()],1)
    shift,_,rank,_=np.linalg.lstsq(design,(a-c)[selected].ravel(),rcond=None)
    if rank<2 or selected.sum()<100:
        raise ValueError('Insufficient independent edges')
    magnitude=float(np.linalg.norm(shift))
    return dict(reference_box_xyxy_px=[x,y,r,b],
                integer_match_xy_px=[ix,iy],mean_absolute_rgb_difference_at_match=best,
                mean_absolute_rgb_difference_no_shift=distance(0,0),edge_pixels=int(selected.sum()),
                estimated_edge_motion_xy_px=shift.tolist(),estimated_edge_motion_px=magnitude,
                maximum_projected_vertex_motion_px=motion['maximum_px'],
                passed=bool(ix==iy==0 and magnitude<1. and motion['maximum_px']<1.))


def inspect(before,after,motion):
    from PIL import Image
    def load(p):
        with Image.open(p) as image:
            if image.size!=(WIDTH,HEIGHT):raise ValueError('Non-native input')
            return np.array(image.convert('RGB').crop(pixel_box(motion)),dtype=float)
    return dict(source_sha256=[sha(before),sha(after)],**motion_estimate(load(before),load(after),motion))


def run(folder,manifest,output):
    motion=json.loads((RESULTS/'showcase_motion.json').read_text(encoding='utf8'))
    if motion['camera_id']!=camera_id() or motion['current']['contact_sha256']!=sha(HERE/'cache/contact.npz'):
        raise ValueError('Projected measurements are from a different shot')
    row=motion['current']['reported_interval']
    if row['first_movie_frame']!=390:raise ValueError('Wrong diagnostic interval')
    paths=[folder/f'Rabbit_{i:04d}.png' for i in (246,247)]
    actual=inspect(*paths,row)
    if manifest:
        table=json.loads(manifest.read_text(encoding='utf8'))
        if actual['source_sha256']!=[table[f'frame_{i:04d}.png']['png_sha256'] for i in (246,247)]:
            raise ValueError('Stills differ from the encoded movie sources')
        actual['manifest_sha256']=sha(manifest)
    actual.update(first_frame=390,display_s=row['start_s'],camera_id=camera_id(),
                  scope='Two consecutive unprocessed Cycles sources at native dimensions. Edge shift is a 2D translation estimate, not a per-vertex or mechanical measurement.')
    output.write_text(json.dumps(actual,indent=2,allow_nan=False),encoding='utf8')
    print('Estimated edge shift in pixels',actual['estimated_edge_motion_px'])
    if not actual['passed']:raise ValueError('Investigate a possible image jump near 20.31 s')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=RESULTS/'showcase_stills')
    p.add_argument('--manifest',type=Path)
    p.add_argument('--output',type=Path,default=RESULTS/'showcase_pixels.json')
    args=p.parse_args()
    run(args.folder,args.manifest,args.output)
