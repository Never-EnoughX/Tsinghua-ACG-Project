"""Build the remeshed entrance series and its exact shared wet/dry glass interfaces."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
import os
import shutil
import subprocess

import numpy as np
from fluid.replay_entry_water import HERE
from geometry import water_surface as base
from geometry.wall_surface import reconstruct
from geometry.finite_spray import condition
from checks.check_overflow import validate
from fluid.tank_bounds import BOTTOM


def extract(job):
    base.reconstruct=reconstruct
    return base.extract_one(job)


def clip(job):
    conditioned=job[0]/job[2]['file']
    with np.load(conditioned) as f:
        mask=f['vertices'][:,2]<np.float32(BOTTOM);payload=dict(f) if mask.any() else None
    if payload:
        payload['vertices'][mask,2]=np.float32(BOTTOM)
        base.atomic_npz(conditioned,**payload)
    row=base.clip_one(job);file=job[1]/row['file']
    with np.load(file) as a:
        v=a['vertices'];mask=v[:,2]<np.float32(BOTTOM);data=dict(a) if mask.any() else None
    if data:
        data['vertices'][mask,2]=np.float32(BOTTOM)
        base.atomic_npz(file,**data)
    return row


def build(workers,resume=False):
    src=HERE/'.work/entry_raw';dest=HERE/'cache/entry_water';dest.mkdir(parents=True,exist_ok=True)
    states=json.loads((src/'.density/frames.json').read_text());meta=json.loads((src/'solver.json').read_text())
    unique={r['density']:r for r in reversed(states)}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        conditioned=src/'.conditioned'
        if not resume:
            records=dict(zip(unique,pool.map(extract,[(src,r,meta) for r in unique.values()])))
            meta['frames']=[{**records[r['density']],'index':r['index'],'time':r['time']} for r in states]
            meta['frame_count']=len(states)
            (src/'manifest.json').write_text(json.dumps(meta),encoding='utf8')
            condition(src,conditioned)
        ready=json.loads((conditioned/'manifest.json').read_text())
        with np.load(src/'overflow.npz') as a:overflow=dict(a)
        saved={}
        for row,rec in zip(ready['frames'],states):
            if row['file'] not in saved:saved[row['file']]=pool.submit(clip,(conditioned,dest,row,rec,overflow))
        ready['frames']=[{**saved[row['file']].result(),'index':i,'time':states[i]['time']} for i,row in enumerate(ready['frames'])]
    (dest/'manifest.json').write_text(json.dumps(ready,indent=2),encoding='utf8')
    finish_optics(src,dest)


def finish_optics(src,dest):
    validate(dest,trim=True)
    blender=os.environ.get('LOTUS_BLENDER') or shutil.which('blender') or r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
    subprocess.run([blender,'-b','--python-exit-code','1','-P',
                    str(HERE/'geometry/plant_overflow.py'),'--','--cache',str(dest),'--trim'],check=True)
    subprocess.run([blender,'-b','--python-exit-code','1','-P',
                    str(HERE/'rendering/wall_optics.py'),'--','--cache',str(dest),'--raw',str(src)],check=True)
    ready=json.loads((dest/'manifest.json').read_text())
    for row in ready['frames']:
        target=f"F{row['index']:04d}.npz"
        if row['file']!=target:
            source=dest/row['file'];other=dest/target
            if other.exists():other.unlink()
            try:os.link(source,other)
            except OSError:shutil.copyfile(source,other)
            row['file']=target
    (dest/'manifest.json').write_text(json.dumps(ready,indent=2),encoding='utf8')
    subprocess.run([blender,'-b','--factory-startup','--python-exit-code','1','-P',
                    str(HERE/'geometry/refine_entry_contact.py'),'--','--cache',str(dest)],check=True)
    keys=('lotus.npz','manifest.json','plant_restart.npz','body_coupled.npz','plant_exchange.npz')
    stamp={name:hashlib.sha256((dest/name).read_bytes()).hexdigest() for name in keys}
    (dest/'lotus_ready.json').write_text(json.dumps(stamp,indent=2),encoding='utf8')
    print('Complete 145 entry states with wet/dry glass contact',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--resume-conditioned',action='store_true')
    p.add_argument('--resume-optics',action='store_true')
    a=p.parse_args()
    if a.resume_optics:finish_optics(HERE/'.work/entry_raw',HERE/'cache/entry_water')
    else:build(a.workers,a.resume_conditioned)
