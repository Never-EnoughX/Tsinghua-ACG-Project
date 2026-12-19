"""Benchmark identical production support queries with or without scan-tree pruning."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import platform
from time import perf_counter
import numpy as np
from dynamics.support_search import HERE,ScanTree,SurfaceBounds,library


def run(source,out,repeat):
    library(build=True)
    with np.load(source) as archive:
        d=dict(archive)
    with np.load(HERE/'cache/scan_closed.npz') as geo:
        points=geo['vertices'][np.unique(geo['faces'])].astype(float)
    if len(d['frame'])<1:raise ValueError('Need at least one full-scan contact query')
    builds=perf_counter()
    trees=[ScanTree(points*r) for r in d['radius']]
    first=SurfaceBounds(d['heights'][0],d['origin'],float(d['dx']))
    for tree in trees:tree.query(first,np.eye(3),np.zeros(3),.75)
    construction=perf_counter()-builds
    rows=[np.flatnonzero(d['frame']==i) for i in range(len(d['heights']))]
    def sample(method):
        result=[]
        start=perf_counter()
        for i,idx in enumerate(rows):
            field=SurfaceBounds(d['heights'][i],d['origin'],float(d['dx']),make_tiles=method=='bvh')
            for k in idx:
                result.append(trees[d['bunny'][k]].query(field,d['rotation'][k],d['center'][k],float(d['cap'][k]),method))
        return perf_counter()-start,np.asarray(result)
    _,reference=sample('numpy')
    samples={name:[] for name in ('bvh','brute','numpy')}
    scores={}
    for i in range(repeat):
        order=list(samples);j=i%len(order);order=order[j:]+order[:j]
        for method in order:
            elapsed,measured=sample(method);samples[method].append(elapsed)
            finite=np.isfinite(measured[:,0])&np.isfinite(reference[:,0])
            error=float(np.abs(reference[finite,0]-measured[finite,0]).max(initial=0.))
            if not np.array_equal(np.isfinite(measured[:,0]),np.isfinite(reference[:,0])) or error>5e-11:
                raise AssertionError(f'{method} disagrees with the full scan: {error}')
            if not np.array_equal(measured[:,1:4],reference[:,1:4]):
                raise AssertionError(f'{method} returned a different support vertex or belly cell')
            scores[method]=dict(error_m=error,exact_vertex_and_cell=True,vertices_tested=int(measured[:,4].sum()))
    totals={name:float(np.median(times)) for name,times in samples.items()}
    info=dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),contact_sha256=str(d['contact_sha256']),
              hardware=platform.processor(),queries=len(reference),surface_states=len(rows),compiler_options='-O3 -ffp-contract=off',
              one_time_tree_build_seconds=construction,seconds_by_repeat=samples,median_seconds=totals,
              results=scores,speedup_compiled_brute_over_bvh=totals['brute']/totals['bvh'],
              speedup_numpy_over_bvh=totals['numpy']/totals['bvh'],vertices_per_full_scan=len(points),
              timing_scope='All selected production queries including fresh per-state tile bounds for BVH; identical compiled scalar leaf test for both native methods. Tree creation is reported separately. Python dispatch included; JIT, disk, rendering excluded.')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps({k:info[k] for k in ('queries','surface_states','median_seconds','speedup_compiled_brute_over_bvh','results')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=HERE/'cache/support_queries.npz')
    p.add_argument('--output',type=Path,default=HERE/'results/support_acceleration.json')
    p.add_argument('--repeat',type=int,default=9)
    args=p.parse_args();run(args.source,args.output,args.repeat)
