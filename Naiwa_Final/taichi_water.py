"""Taichi kernels for the primary staggered-grid water solve.

The three parallel passes have separate grid domains. All face velocities
must be updated before their flux divergence changes the cell heights.
The host retains the same arrays for body coupling and frame export.
"""
import os
from pathlib import Path

import taichi as ti


def runtime_info():
    if ti.lang.impl.get_runtime().prog is None:
        requested = os.environ.get("NAIWA_TAICHI_ARCH", "cuda").lower()
        backends = {"cpu": ti.cpu, "cuda": ti.cuda}
        if requested not in backends:
            raise ValueError("NAIWA_TAICHI_ARCH must be cpu or cuda")
        cache_dir = Path(os.environ.get("NAIWA_TI_CACHE", Path(__file__).resolve().parent / ".taichi-cache"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        ti.init(arch=backends[requested], default_fp=ti.f64, offline_cache=False,
                offline_cache_file_path=str(cache_dir),
                kernel_profiler=requested=="cuda",device_memory_GB=.35,
                cpu_max_num_threads=min(8, os.cpu_count() or 1), enable_fallback=False)
    arch=ti.lang.impl.current_cfg().arch
    record={"version": ".".join(map(str,ti.__version__)),"arch":arch.name}
    if arch==ti.cuda and ti.lang.impl.current_cfg().kernel_profiler:
        record["device"]=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name()
    return record


@ti.kernel
def _water_step(h: ti.types.ndarray(dtype=ti.f64, ndim=2),
                u: ti.types.ndarray(dtype=ti.f64, ndim=2),
                v: ti.types.ndarray(dtype=ti.f64, ndim=2),
                damp_u: ti.types.ndarray(dtype=ti.f64, ndim=2),
                damp_v: ti.types.ndarray(dtype=ti.f64, ndim=2),
                pressure: ti.f64, flux: ti.f64):
    for j, i in damp_u:
        u[j, i+1] = damp_u[j,i] * (u[j,i+1] - pressure*(h[j,i+1]-h[j,i]))
    for j, i in damp_v:
        v[j+1, i] = damp_v[j,i] * (v[j+1,i] - pressure*(h[j+1,i]-h[j,i]))
    for j, i in h:
        divergence = u[j,i+1] - u[j,i] + v[j+1,i] - v[j,i]
        h[j,i] -= flux * divergence


class StaggeredGrid:
    def __init__(self, shape):
        runtime_info()
        rows,cols=shape
        self.u=ti.ndarray(ti.f64,shape=(rows,cols+1))
        self.v=ti.ndarray(ti.f64,shape=(rows+1,cols))
        self.damp_u=ti.ndarray(ti.f64,shape=(rows,cols-1))
        self.damp_v=ti.ndarray(ti.f64,shape=(rows-1,cols))
        self.u.fill(0.);self.v.fill(0.)

    def set_damping(self,u,v):
        self.damp_u.from_numpy(u)
        self.damp_v.from_numpy(v)

    def advance(self, height, pressure, flux):
        # Only the scalar height is exchanged with host-side body contacts.
        # Face velocities and damping remain on the simulation device.
        _water_step(height,self.u,self.v,self.damp_u,self.damp_v,pressure,flux)
