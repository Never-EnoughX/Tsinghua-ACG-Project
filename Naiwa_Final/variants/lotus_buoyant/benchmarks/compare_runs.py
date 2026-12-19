"""Compare isolated CUDA runs, including the full marker restart and pressure feedback.

Arguments point to two lotus_buoyant folders. Compare only numerical data, not
wall-clock timings, temporary folder names or rendered images. No inputs are edited.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import hashlib
import json

import numpy as np

from film.lotus_frame_inputs import sha


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def numerical(root,entry_only):
    files={}
    for name in ('body_coupled','water_gauges','wall_velocity','plant_exchange','plant_restart','lotus','overflow'):
        key='cache/entry_water/'+name+'.npz'
        files[key]=root/key
    restart=root/'.work/restart.npz'
    files['entry_restart.npz']=restart if restart.is_file() else root/'cache/entry_restart.npz'
    stages=[('entry_raw',145)]
    if not entry_only:
        stages.append(('lotus_main',325))
        for name in ('contact','pressure_exchange','lotus','contact_online_fluid'):
            key='cache/'+name+'.npz'
            files[key]=root/key
        for name in ('body_coupled','water_gauges','plant_exchange','wall_velocity','overflow','rabbit_pressure'):
            key='.work/lotus_main/'+name+'.npz'
            files[key]=root/key
    for phase,count in stages:
        folder=root/'.work'/phase/'.density'
        states=read(folder/'frames.json')
        if [s['index'] for s in states]!=list(range(count)):raise ValueError(f'Missing state in {folder}')
        for s in states:
            name=s['density']
            if name!=Path(name).name or not name.endswith('.npz'):raise ValueError('Unexpected density name')
            files[f'{phase}/{name}']=folder/name
    return files


def first_changes(left,right,fname,fields):
    with np.load(left/'cache'/fname) as a,np.load(right/'cache'/fname) as b:
        rows={}
        for k in fields:
            x,y=a[k],b[k]
            if x.shape!=y.shape:raise ValueError(f'Different shapes for {k}')
            if not (np.isfinite(x).all() and np.isfinite(y).all()):raise ValueError(f'Invalid values {k}')
            step=np.max(abs(x.astype(float)-y).reshape(len(x),-1),axis=1)
            ids=np.flatnonzero(step)
            rows[k]=dict(samples=len(x),first_changed=int(ids[0]) if len(ids) else None,
                         maximum_component_difference=float(step.max()))
        return rows


def compare(left,right,entry_only):
    if left.resolve()==right.resolve():raise ValueError('Provide two distinct run directories')
    runs=[numerical(r,entry_only) for r in (left,right)]
    if set(runs[0])!=set(runs[1]):raise ValueError('Incompatible data sets')
    measurements=[]
    by_group=Counter()
    for root,files in zip((left,right),runs):
        digest={k:sha(v) for k,v in sorted(files.items())}
        data=json.dumps(digest,sort_keys=True,separators=(',',':')).encode()
        totals=hashlib.sha256(data).hexdigest()
        header=read(root/'.work/entry_raw/solver.json')
        grids=[header]
        if not entry_only:grids.append(read(root/'.work/lotus_main/solver.json'))
        measurements.append(dict(file_set_sha256=totals,sha256=digest,
            sums=[h.get('scatter_sum','FP32 atomic addition') for h in grids],
            devices=[h['gpu'] for h in grids],particles=[h['particles'] for h in grids]))
    changed=[]
    for key in sorted(runs[0]):
        by_group[key.split('/')[0]]+=1
        if measurements[0]['sha256'][key]!=measurements[1]['sha256'][key]:changed.append(key)
    checks={
        'height':first_changes(left,right,'entry_water/water_gauges.npz',['height']),
        'body':first_changes(left,right,'entry_water/body_coupled.npz',['position','quaternion','incident_plane']),
        'plant':first_changes(left,right,'entry_water/plant_exchange.npz',['body_impulse','hits'])}
    if not entry_only:
        checks['mechanics']=first_changes(left,right,'contact.npz',
            ['bunny_com','bunny_quat','rabbit_sub_com','rabbit_sub_pos','rabbit_sub_quat','rabbit_sub_omega',
             'rabbit_sub_velocity','belly_delta','substep_normal_impulse','position','quaternion'])
        checks['pressure']=first_changes(left,right,'pressure_exchange.npz',
            ['measured_impulse','measured_angular_impulse','applied_impulse','applied_angular_impulse'])
    equal=not changed and not any(r['first_changed'] is not None for group in checks.values() for r in group.values())
    return dict(numerical_archives=len(runs[0]),by_group=dict(by_group),entry_only=entry_only,identical=equal,
                differing_archives=changed,arrays=checks,runs=measurements,
                scope='Numerical files and selected per-step arrays only. The two solves run on the same host. No portable bitwise guarantee is implied. Index zero is the first stored sample of each array.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('left',type=Path)
    cli.add_argument('right',type=Path)
    cli.add_argument('--entry-only',action='store_true')
    cli.add_argument('--out',required=True,type=Path)
    a=cli.parse_args()
    result=compare(a.left,a.right,a.entry_only)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('Compared',result['numerical_archives'],'archives. Differences:',len(result['differing_archives']))
    if not result['identical']:raise SystemExit(1)
