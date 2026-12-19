"""Validate each roll-off with direct vertical rays to the connected tank surface."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from checks.check_local_immersion import main as measure
from film.lotus_frame_inputs import sha
from film.playback_timing import PHYSICAL_FPS

HERE=Path(__file__).resolve().parents[1]


def run(track,raw,results):
    # The neighborhood gauge test locates the dive, then the high-resolution
    # surface provides a separate per-vertex test. A gauge alone can report
    # deep water while the tip of an ear sticks out through a local trough.
    proof=json.loads((results/'resurfacing.json').read_text(encoding='utf8'))
    digest=sha(track)
    if proof['track_sha256']!=digest or not proof['passed']:
        raise ValueError('Check the current submergence and resurfacing measurements first')
    with np.load(track) as f:
        n=len(f['time'])
        visibility=f['bunny_visible']
        times=f['time']
    if not np.allclose(times,np.arange(n)/PHYSICAL_FPS,atol=1.e-6,rtol=0):
        raise ValueError('Incorrect pose timestamps')
    accepted=[]
    for row in proof['bunnies']:
        j=row['bunny']
        if not row['passed']:continue
        # Include the interval before the first gauge reading, since the
        # impact's raised water sheet may already cover the animal there.
        milestones=[round(row[k]*PHYSICAL_FPS) for k in ('submerged_t_s','lowest_com_t_s','afloat_from_t_s')]
        first=max(int(np.flatnonzero(visibility[:,j-1])[0]),min(milestones)-20)
        last=min(n-2,max(milestones)+6)
        output=results/f'local_surface_rabbit{j}.json'
        measure(track,raw,j,first,last,output)
        result=json.loads(output.read_text(encoding='utf8'))
        hidden=[s for s in result['frames'] if s['vertices_exposed']==0]
        if hidden:
            accepted.append(j)
            print('Whole scan below the connected surface:',j,len(hidden),'stored movie frames',flush=True)
    if accepted!=[1,2,3,4]:
        raise ValueError(f'Incomplete immersions. Confirmed only {accepted}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--raw',type=Path,default=HERE/'.work/lotus_main')
    p.add_argument('--results',type=Path,default=HERE/'results')
    a=p.parse_args()
    run(a.track,a.raw,a.results)
