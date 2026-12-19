"""Matched CPU and CUDA timing of production liquid kernels from one immutable water state."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import os
import platform
import subprocess
import time
import json
import numpy as np
import taichi as ti
from fluid.replay_entry_water import HERE,Tank,finish_cuda
from fluid.bunny_water import restore,body_at_end

GROUPS=('particle_to_grid','grid_forces','pressure_52','projection','grid_to_particle')

def run_mode(a):
    threads=1 if a.mode=='cpu1' else min(12,os.cpu_count() or 1)
    ti.init(arch=ti.cuda if a.mode=='cuda' else ti.cpu,default_fp=ti.f32,
            cpu_max_num_threads=threads,enable_fallback=False,offline_cache=True,
            offline_cache_file_path=str(HERE/'.work/bench_taichi'),kernel_profiler=True)
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as geom:sim=Tank(.045,dict(geom),2.16,4.5)
    b,_=body_at_end();sim.set_pose(b)
    sim.sim_time[None]=1/192
    def stage(i,fn,profile):
        if profile:ti.sync();start=time.perf_counter()
        fn()
        if profile:ti.sync();return time.perf_counter()-start
    def step(profile):
        times=[]
        times.append(stage(0,lambda:(sim.reset_grid(),sim.scatter_markers()),profile))
        times.append(stage(1,lambda:(sim.classify(),sim.grid_forces(1/192,b.gravity),
                                     sim.extend_slip_velocity(),sim.divergence()),profile))
        times.append(stage(2,lambda:sim.pressure_solve(52),profile))
        times.append(stage(3,lambda:(sim.project(sim.pressure),sim.extend_slip_velocity()),profile))
        times.append(stage(4,lambda:sim.advect(1/192),profile))
        return times
    result={'backend':a.mode,'threads':threads if a.mode!='cuda' else None,'device':ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
            'taichi':list(ti.__version__),'platform':platform.platform(),'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            'markers':sim.n,'shape':sim.shape,'dt':1/192,'dtype':'float32','pressure_iterations':52,'stage_order':GROUPS,'measurements':{}}
    if a.mode!='cuda':result['device']=os.environ.get('PROCESSOR_IDENTIFIER',platform.processor())
    for variant in ('dense','blocks'):
        sim.fast_pressure=variant=='blocks'
        restore(sim,a.checkpoint);step(False);ti.sync()
        records=[]
        for rep in range(a.samples):
            restore(sim,a.checkpoint);ti.sync();t=time.perf_counter();step(False);ti.sync()
            records.append(time.perf_counter()-t)
        restore(sim,a.checkpoint);stats=step(True)
        v=sim.v.to_numpy();p=sim.p.to_numpy();P=sim.pressure.to_numpy()
        np.savez_compressed(a.out/f'{a.mode}_{variant}.npz',p=p[::61],v=v[::61],pressure=P,height=sim.surface_gauge())
        result['measurements'][variant]={'warmup':1,'seconds':records,'median':float(np.median(records)),
                                      'profile_seconds':{k:v for k,v in zip(GROUPS,stats)}}
        print(a.mode,variant,records,flush=True)
    (a.out/f'{a.mode}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    finish_cuda()

def summarize(a):
    data={x:json.loads((a.out/f'{x}.json').read_text()) for x in ('cpu1','cpuN','cuda')}
    assert len({r['checkpoint_sha256'] for r in data.values()})==1
    numeric={}
    for m in data:
        for v in ('dense','blocks'):
            for ref in (f'{m}_dense','cpu1_dense'):
                with np.load(a.out/f'{m}_{v}.npz') as src,np.load(a.out/f'{ref}.npz') as target:
                    errors={}
                    for k in src:
                        d=src[k].astype(float)-target[k]
                        errors[k]={'max_abs':float(abs(d).max()),'rmse':float(np.sqrt(np.mean(d*d)))}
                numeric[f'{m}_{v} vs {ref}']=errors
    med=lambda m,v:data[m]['measurements'][v]['median']
    report={'scope':'Identical full-resolution 3D glass tank, floating frog frozen for one 1/192s step at the start of the rabbit shot; FP32, exact 52 iterations, same marker positions, velocities and pressure. I/O, JIT, rendering and mechanical CPU work excluded. Stage profile collected separately. Particle comparisons use every 61st marker; all gauge and pressure cells are compared.',
            'algorithm':'Classify solid/free-surface neighbors and cache the pressure diagonal once per physical step. Clear exterior pressure buffers once. All 52 Jacobi sweeps then accumulate neighboring floating point pressures in the original order, with the same boundary conditions.',
            'archive_labels':{'dense':'reference six neighbor reclassifications per pressure cell per sweep',
                              'blocks':'production cached stencil and zeroed nonfluid buffers'},'runs':data,'errors':numeric,'cuda_dense_to_blocks_step':med('cuda','dense')/med('cuda','blocks'),
            'cpu1_to_cuda_optimized':med('cpu1','blocks')/med('cuda','blocks'),'cpuN_to_cuda_optimized':med('cpuN','blocks')/med('cuda','blocks'),
            'cpu1_to_cpuN_optimized':med('cpu1','blocks')/med('cpuN','blocks')}
    (HERE/'results/water_benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print({k:v for k,v in report.items() if isinstance(v,float)},flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode',choices=['all','cpu1','cpuN','cuda','summary'],default='all')
    cli.add_argument('--out',type=Path,default=HERE/'.work/bench_results')
    cli.add_argument('--checkpoint',type=Path,default=HERE/'.work/restart.npz')
    cli.add_argument('--samples',type=int,default=5)
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='all':
        for m in ('cuda','cpu1','cpuN'):
            subprocess.run([sys.executable,__file__,'--mode',m,'--out',str(a.out),'--checkpoint',str(a.checkpoint),'--samples',str(a.samples)],check=True)
        summarize(a)
    elif a.mode=='summary':summarize(a)
    else:run_mode(a)
