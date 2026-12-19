"""Restore FLIP marker velocities, pressure and overflow from the six-second entry film.

The entry release stores the exact incident plane and body per output sample. Reapply
the incident plane between the same eight substeps that drove the floating body in
the original. Particle-grid atomics on CUDA may vary in last bits between runs.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import time

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parents[1]
from dynamics.body_deep import TankBody
from fluid.slip_tank import SlipTank as Tank


def cuda():
    cache=HERE/".work/taichi_kernels"
    cache.mkdir(parents=True,exist_ok=True)
    ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False,
            offline_cache=True,offline_cache_file_path=str(cache),kernel_profiler=True)


def make_tank(cls=Tank):
    with np.load(HERE/"cache/geometry/skin_sdf.npz") as mesh:
        return cls(.045, mesh, 2.16, 9.)


def atomic_npz(path, compress=False, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".incoming")
    with partial.open("wb") as stream:
        (np.savez_compressed if compress else np.savez)(stream, **values)
    partial.replace(path)


def replay(path):
    cuda()
    sim = make_tank()
    body = TankBody()
    dt = 1 / 192
    with np.load(HERE/"cache/entry_water/body_coupled.npz") as saved:
        poses = dict(saved)
    with np.load(HERE/"cache/entry_water/water_gauges.npz") as saved:
        original_gauge = saved["height"][-1]
    z = sim.lo[2]+(np.arange(sim.shape[2])+.5)*sim.dx
    initial = np.ascontiguousarray(np.broadcast_to(np.maximum(-z/sim.dx,0)*body.gravity*dt,sim.shape),dtype=np.float32)
    sim.pressure.from_numpy(initial)
    sim.scratch.from_numpy(initial)
    active = False
    max_pose_error = 0.
    start = time.monotonic()
    for frame in range(1,len(poses["time"])):
        plane = poses["incident_plane"][frame-1]
        def surface(xy):
            return plane[0]+xy@plane[1:]
        for s in range(8):
            body.step(dt, surface_height=surface)
            if not active and body.hull_bottom()<.16:
                active = True
            if active:
                sim.set_pose(body)
                sim.sim_time[None]=(frame-1)/24+(s+1)*dt
                sim.advance(dt,body.gravity,52)
        p,q=body.pose()
        max_pose_error=max(max_pose_error, float(np.max(np.abs(p-poses["position"][frame]))),
                           float(np.max(np.abs(q-poses["quaternion"][frame]))))
        if frame % 24 == 0:
            print(f"Replay {frame}/144, {time.monotonic()-start:.1f}s",flush=True)
    if max_pose_error > 1e-5:
        raise RuntimeError(f"Replay body drift {max_pose_error}")
    gauge = sim.surface_gauge()
    outer = ((sim.x[:,None]-p[0])/1.)**2+((sim.y[None,:]-p[1])/1.50)**2 > 1.
    delta = gauge[outer]-original_gauge[outer]
    exit_side=sim.exit_side.to_numpy()
    ids=np.flatnonzero(exit_side)
    events=sim.exit_state.to_numpy()[ids]
    atomic_npz(path, particles=sim.p.to_numpy(), velocities=sim.v.to_numpy(),
               pressure=sim.pressure.to_numpy(), scratch=sim.scratch.to_numpy(),
               exit_side=exit_side, exit_ids=ids, exit_events=events, gauge=gauge)
    metadata=dict(seconds=time.monotonic()-start, device=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
                  particle_count=sim.n, max_pose_error=max_pose_error,
                  outer_gauge_mean_absolute_error=float(np.abs(delta).mean()),
                  outer_gauge_rmse=float(np.mean(delta*delta)**.5),
                  outer_gauge_bias=float(delta.mean()), escaped=len(ids))
    (HERE/"results").mkdir(exist_ok=True)
    (HERE/"results/water_replay.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    print(json.dumps(metadata),flush=True)


def finish_cuda():
    # The Windows driver can emit localized bytes that Taichi's exit handler
    # incorrectly decodes; the caller has already synchronized and saved data.
    try:
        ti.reset()
    except UnicodeDecodeError:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=HERE/".work/restart.npz")
    replay(cli.parse_args().output)
    finish_cuda()
