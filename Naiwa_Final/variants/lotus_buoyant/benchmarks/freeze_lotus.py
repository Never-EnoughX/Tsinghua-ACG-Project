"""Publish one live checkpoint, with independently verified water force and trajectory provenance."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import pickle
import shutil
import numpy as np
from fluid.replay_entry_water import HERE,atomic_npz
from fluid.bunny_water import save_json

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze(raw,old,exchange,restart):
    staged=HERE/'.work/archived_12s';staged.mkdir(exist_ok=True)
    with (restart/'mechanics.pkl').open('rb') as stream:state=pickle.load(stream)
    target=staged/'contact.npz';state.save(target)
    with np.load(target) as fresh,np.load(old) as original:
        if fresh.files!=original.files:raise ValueError('Motion archive schema changed')
        for key in fresh:
            if key=='departure':continue
            value=fresh[key]
            if not np.array_equal(value,original[key],equal_nan=value.dtype.kind in 'fc'):raise ValueError(f'Different archived physics in {key}')
        if not np.array_equal(fresh['departure'],state.spawn):raise ValueError('Wrong leaf release metadata')
    digest=sha(target);before=sha(old)
    with np.load(exchange) as f:
        values=dict(f)
        if str(values['contact_sha256'])!=before:raise ValueError('Mismatched original water pressure exchange')
    cache=HERE/'cache'
    for name in ('contact.npz','lotus.npz','support_queries.npz','contact_online_fluid.npz'):
        source=staged/name
        if source.exists():shutil.copyfile(source,cache/name)
    with np.load(cache/'lotus.npz') as f:
        if str(f['contact_sha256'])!=digest:raise ValueError('Mismatched physical leaf archive')
    shutil.copyfile(staged/'contact.json',HERE/'results/contact.json')
    values['contact_sha256']=digest;atomic_npz(cache/'pressure_exchange.npz',True,**values)
    for target in (raw/'solver.json',raw/'.density/run.json'):
        meta=json.loads(target.read_text())
        if meta['contact_sha256'] not in (before,digest):raise ValueError('Mismatched FLIP provenance')
        meta['initial_track_sha256']=before;meta['contact_sha256']=digest
        save_json(target,meta)
    report=dict(original_contact_sha256=before,contact_sha256=digest,exchange_sha256=sha(cache/'pressure_exchange.npz'),
                source='Checkpoint saved immediately after final coupled FLIP/rigid/leaf step',
                corrected_metadata='departure now contains configured gravity-release times. All other stored motion, deformation, geometry and force arrays compared identical.')
    save_json(HERE/'results/lotus_freeze.json',report);print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--track',type=Path,required=True)
    p.add_argument('--exchange',type=Path,required=True);p.add_argument('--restart',type=Path,required=True)
    a=p.parse_args();freeze(a.raw,a.track,a.exchange,a.restart)
