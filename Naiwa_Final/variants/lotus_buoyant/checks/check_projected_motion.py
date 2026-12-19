"""Measure visible geometry motion in the locked showcase camera.

Compare the same vertex indices on successive physical samples. No timing,
pose or mesh is changed. The calculation ignores occlusion and refraction,
so it bounds the direct motion of the scan, not movement in the water image.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from dynamics.bunny_contact import matrix
from checks.check_resting_contact import display,START
from film.lotus_frame_inputs import sha
from rendering.showcase_camera import camera_id,camera_pose,WIDTH,HEIGHT

HERE=Path(__file__).resolve().parents[1]


def project(points):
    eye,at,lens=camera_pose()
    f=np.subtract(at,eye)
    f/=np.linalg.norm(f)
    r=np.cross(f,[0.,0.,1.])
    r/=np.linalg.norm(r)
    u=np.cross(r,f)
    d=points-eye
    z=d@f
    if np.min(z)<=0.:raise ValueError('Geometry behind the camera')
    k=WIDTH*lens/36.
    return np.column_stack((.5*WIDTH+k*(d@r)/z,.5*HEIGHT-k*(d@u)/z))


def measure(folder):
    source=folder/'cache/contact.npz'
    mesh=folder/'cache/scan_closed.npz'
    if not mesh.exists():mesh=HERE/'cache/scan_closed.npz'
    with np.load(mesh) as data:
        vertices=data['vertices'][np.unique(data['faces'])].astype(float)
    with np.load(source) as a:
        t=display(a['time'][:-1])
        p=a['bunny_pos'][:,4]
        q=a['bunny_quat'][:,4]
        scan=vertices*float(a['bunny_radius'][4])
        frames=np.flatnonzero(t>=START)
        if len(t)!=324 or not np.all(a['bunny_visible'][frames,4]):
            raise ValueError('Incomplete contact interval')
        if ('rabbit_sub_pos' in a and not np.allclose(a['rabbit_sub_pos'][frames*16,4],p[frames],rtol=0,atol=2.e-6)):
            raise ValueError('Film samples disagree with the mechanical clock')
    prev=None
    intervals=[]
    for i in frames:
        quat=q[i].astype(float)
        screen=project(scan@matrix(quat/np.linalg.norm(quat)).T+p[i])
        if prev is not None:
            movement=screen-prev
            dist=np.linalg.norm(movement,axis=1)
            intervals.append(dict(first_movie_frame=int(144+i-1),start_s=float(t[i-1]),
                                  mean_vertex_shift_xy_px=movement.mean(axis=0).tolist(),
                                  median_px=float(np.median(dist)),maximum_px=float(np.max(dist)),
                                  box_before_xyxy_px=np.r_[prev.min(0),prev.max(0)].tolist()))
        prev=screen
    return dict(contact_sha256=sha(source),scan_sha256=sha(mesh),indexed_vertices=len(vertices),
                peak=max(intervals,key=lambda x:x['maximum_px']),
                reported_interval=next(r for r in intervals if r['first_movie_frame']==390),
                measurements=intervals)


def run(folder,baseline,out):
    current=measure(folder)
    data=dict(camera_id=camera_id(),size=[WIDTH,HEIGHT],bunny=5,
              scope='Direct projection of every indexed vertex between consecutive samples from 19.5 s on. Frame numbers start at zero. Pixel origin at top left. The view is fixed in both calculations.',
              current=current)
    if baseline:
        previous=measure(baseline)
        if current['scan_sha256']!=previous['scan_sha256']:
            raise ValueError('A different scan cannot be used as the earlier reference')
        data['reported_version']=previous
    elif out.is_file():
        old=json.loads(out.read_text(encoding='utf8'))
        ref=old.get('reported_version',{})
        if (old.get('camera_id')==data['camera_id'] and ref.get('scan_sha256')==current['scan_sha256']
                and old.get('current',{}).get('contact_sha256')==current['contact_sha256']):
            data['reported_version']=ref
    for name in ('current','reported_version'):
        if name in data:
            value=data[name]
            print(name,'maximum projected shift at 20.3125 s and over late sequence',
                  value['reported_interval']['maximum_px'],value['peak']['maximum_px'])
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'results/showcase_motion.json')
    a=parser.parse_args()
    run(HERE,a.baseline,a.output)
