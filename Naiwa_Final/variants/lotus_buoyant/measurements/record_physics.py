"""Bind the live physical release and optical surfaces without modifying them."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np

from film.lotus_frame_inputs import sha

HERE=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def record(raw, checkpoints):
    cache=HERE/'cache'
    results=HERE/'results'
    track=cache/'contact.npz'
    digest=sha(track)
    optics=cache/'water/manifest.json'
    stamp=sha(optics)
    header=read(raw/'solver.json')
    meta=read(optics)
    audit=read(results/'exact_water_contact.json')
    report=read(results/'contact.json')
    with np.load(track) as bodies, np.load(cache/'lotus.npz') as leaf, np.load(cache/'pressure_exchange.npz') as forces:
        n=len(bodies['time'])
        if not (n==325 and len(bodies['rabbit_sub_com'])==5185 and len(forces['time'])==2591 and
                np.allclose(bodies['departure'],leaf['spawn_time'],atol=1.e-6,rtol=0) and
                np.allclose(bodies['time'],leaf['time'],atol=1.e-6,rtol=0)):
            raise ValueError('Unexpected clocks or release schedule')
        stamps=[str(leaf['contact_sha256']),str(forces['contact_sha256']),report['contact_archive_sha256'],
                header['contact_sha256'],meta['contact_sha256'],audit['driving_contact_sha256']]
        if set(stamps)!={digest} or stamp!=audit['water_manifest_sha256'] or len(meta['frames'])!=n:
            raise ValueError('Solver, leaf, optical or pressure data use a different mechanical trajectory')
        if report['incident_sha256']!=sha(cache/'contact_online_fluid.npz') or report['mesh_sha256']!=sha(cache/'scan_closed.npz'):
            raise ValueError('Pressure history or solid mesh mismatch')
    if checkpoints!=sorted(set(checkpoints)) or any(i<=0 or i>=n-1 for i in checkpoints):
        raise ValueError('Record checkpoints in the order of the forward simulation')
    start=header.get('timed_physical_interval_seconds',[0.,13.5])[0]
    if abs(start-(checkpoints[-1] if checkpoints else 0)/24.)>1.e-6:
        raise ValueError('Resume time does not match the measured solver interval')
    for file,key in read(cache/'entry_water/lotus_ready.json').items():
        if sha(cache/'entry_water'/file)!=key:
            raise ValueError(f'Changed entry cache {file}')
    if sha(cache/'entry_water/F0144.npz')!=sha(cache/'water/F0000.npz'):
        raise ValueError('The release does not share its seam mesh')
    # Keep the small solver metadata with the repository. The raw marker
    # history itself is an intermediate that can be regenerated on CUDA.
    dest=cache/'water/solver.json'
    dest.write_bytes((raw/'solver.json').read_bytes())
    manifest={}
    for section,count in [('entry_water',145),('water',325)]:
        water=cache/section
        rows=read(water/'manifest.json')['frames']
        if len(rows)!=count:
            raise ValueError(f'Unexpected frame count in {water}')
        manifest[section]={}
        for i,row in enumerate(rows):
            name=f'F{i:04d}.npz'
            if row['file']!=name or row['index']!=i or abs(row['time']-i/24.)>2.e-5:
                raise ValueError(f'Nonconsecutive mesh sequence in {water}')
            manifest[section][name]=sha(water/name)
    hashes=results/'optical_hashes.json'
    hashes.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    data=dict(contact_sha256=digest,exchange_sha256=sha(cache/'pressure_exchange.npz'),
              leaf_sha256=sha(cache/'lotus.npz'),water_manifest_sha256=stamp,
              entry_manifest_sha256=sha(cache/'entry_water/manifest.json'),solver_sha256=sha(dest),
              optical_hashes_sha256=sha(hashes),particles=header['particles'],
              resumed_at_rabbit_samples=checkpoints,
              final_solver_timing_interval_s=header.get('timed_physical_interval_seconds',[0.,13.5]),
              source='Forward coupled solve with 384 Hz mechanics and 192 Hz fluid exchange. Each image comes from one 24 Hz physical sample.',
              physical_states=dict(entry=145,rabbit=325,shared=1,unique=469,encoded=468))
    (results/'lotus_freeze.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    print('Verified physics and meshes',digest,stamp)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=HERE/'.work/lotus_main')
    p.add_argument('--resumed-at',nargs='+',type=int,default=[])
    a=p.parse_args()
    record(a.raw,a.resumed_at)
