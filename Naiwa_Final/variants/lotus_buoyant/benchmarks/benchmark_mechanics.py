"""Compare the complete CPU mechanics advance using frozen, measured water inputs."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import pickle
from time import perf_counter
import numpy as np
from dynamics.online_bunnies import OnlineBunnies
from dynamics.support_search import HERE,library


def run(source,start,steps,repeats,out,body,track):
    library(build=True)
    if start<0 or steps<1 or repeats<1:
        raise ValueError('Select positive iteration counts and a nonnegative first step')
    with np.load(source,allow_pickle=False) as f:
        if str(f['contact_sha256'])!=hashlib.sha256(track.read_bytes()).hexdigest():
            raise ValueError('Pressure measurements and reference motion disagree')
        J=np.concatenate((np.zeros((1,5,3)),f['measured_impulse']))
        T=np.concatenate((np.zeros((1,5,3)),f['measured_angular_impulse']))
    # The mechanical archive stores the plane that *preceded* each pose.
    # The fluid-side archive stores the measurement used for the next 8 steps.
    with np.load(body,allow_pickle=False) as f:
        planes=f['incident_plane']
    with np.load(track,allow_pickle=False) as f:
        reference=f['rabbit_sub_com']
    if start+steps>len(J) or len(planes)*8<len(J) or len(reference)!=2*len(J)+1:
        raise ValueError('Selected window exceeds the measured pressure history')
    state=OnlineBunnies()
    def advance(s,i):
        s.advance(planes[i//8],J[i],T[i])
    for i in range(start):advance(state,i)
    initial=pickle.dumps(state,protocol=5)
    timings={'brute':[],'bvh':[]};outputs={};errors={};reference_error=0.
    for r in range(repeats+1):
        for method in (('brute','bvh') if r%2==0 else ('bvh','brute')):
            current=pickle.loads(initial);current.support_method=method
            # Rebuild derived BVHs outside timing as in the ongoing scene.
            from dynamics.support_search import SurfaceBounds
            field=SurfaceBounds(current.skin.height,current.skin.origin,current.skin.dx)
            for tree in current.scan_trees:tree.query(field,np.eye(3),np.zeros(3),.75,method)
            begin=perf_counter()
            for i in range(start,start+steps):advance(current,i)
            elapsed=perf_counter()-begin
            replayed=np.stack(current.model.micro_samples['com'][-2*steps:])
            err=float(np.max(abs(replayed-reference[2*start+1:2*(start+steps)+1])))
            if not err<=1.e-6:raise ValueError(f'Incorrect reference replay for {method}: {err}')
            reference_error=max(reference_error,err)
            if r:timings[method].append(elapsed)
            p=current.pose()
            outputs[method]={k:p[k] for k in ('position','quaternion','velocity','bunny_pos','bunny_quat',
                                               'bunny_velocity','leaf_vertices','belly_grid_delta')}
        errors={k:float(np.max(abs(v-outputs['brute'][k]))) for k,v in outputs['bvh'].items()}
        if max(errors.values())>1e-9:raise ValueError(f'Changed physical solution: {errors}')
    med={k:float(np.median(v)) for k,v in timings.items()}
    info=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),start_step=start,fluid_steps=steps,
              body_sha256=hashlib.sha256(body.read_bytes()).hexdigest(),track_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
              maximum_reference_com_error_m=reference_error,
              mechanical_steps=2*steps,seconds_by_repeat=timings,median_seconds=med,maximum_abs_error=errors,
              speedup=med['brute']/med['bvh'],scope='CPU only. Body, five scans, nonlinear skin, reduced shell, contacts, water impulse application, and capture all timed. Measured water impulses and incident plane are held constant for both branches. One warmup per method. GPU fluid projection, rendering and disk excluded.')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=HERE/'cache/pressure_exchange.npz')
    p.add_argument('--body',type=Path,default=HERE/'cache/water/body_coupled.npz')
    p.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--start',type=int,default=1536);p.add_argument('--steps',type=int,default=96)
    p.add_argument('--repeat',type=int,default=5);p.add_argument('--output',type=Path,default=HERE/'results/mechanics_acceleration.json')
    a=p.parse_args();run(a.source,a.start,a.steps,a.repeat,a.output,a.body,a.track)
