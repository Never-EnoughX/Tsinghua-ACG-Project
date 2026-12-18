"""Order-independent scatter for repeat runs of the coupled simulation.

A binary scale is exact on the original FP32 products. Round *each* term
once, add signed integers, then recover the FP32 grid. Never round a growing
partial sum. This does not constrain trajectories or change the time step.
"""
import os
import math
from pathlib import Path
import sys

import taichi as ti
ENTRY=str(Path(__file__).resolve().parent.parent/'tank_entry_v3')
if ENTRY not in sys.path:sys.path.insert(0,ENTRY)
from water_deep import ReconstructionGrid as BaseDensity

SCALE=4294967296.0
UNIT=1./SCALE
METHOD='FP32 inputs, per-term round to nearest 2^-32, signed int64 atomic sums, FP32 grid'


def enabled():
    flag=os.getenv('NAIWA_STABLE_SUMS','0')
    if flag not in ('0','1'):raise ValueError('NAIWA_STABLE_SUMS must be 0 or 1')
    return flag=='1'


def check_bound(terms,peak):
    if int(terms)*(int(peak*SCALE)+1)>=1<<63:
        raise OverflowError('Increase the accumulator width or reduce the fixed-point scale')


@ti.func
def fixed(value):
    return ti.cast(ti.round(value*SCALE),ti.i64)


@ti.func
def unpack(value):
    return ti.cast(value,ti.f32)*UNIT


@ti.data_oriented
class StableTransfer:
    def __init__(self,tank):
        self.tank=tank
        check_bound(tank.n,256.)
        check_bound(6*math.prod(tank.shape),64.)
        self.weight=ti.Vector.field(3,ti.i64,shape=tank.shape)
        self.momentum=ti.Vector.field(3,ti.i64,shape=tank.shape)
        self.error=ti.field(ti.i32,shape=())

    @ti.kernel
    def scatter(self):
        for I in ti.grouped(self.weight):
            self.weight[I]=ti.Vector.zero(ti.i64,3)
            self.momentum[I]=ti.Vector.zero(ti.i64,3)
        for j in self.tank.p:
            if self.tank.exit_side[j]:continue
            q=(self.tank.p[j]-self.tank.dx_origin)/self.tank.dx
            velocity=self.tank.v[j]
            if not (ti.abs(velocity).max()<=256.):
                self.error[None]=1
                continue
            cell=ti.cast(ti.floor(q),ti.i32)
            if self.tank.inside(cell):self.tank.cell[cell]=1
            for d in ti.static(range(3)):
                g=q-self.tank.face_offset(d)
                base=ti.cast(ti.floor(g),ti.i32)
                f=g-base
                for a,b,c in ti.static(ti.ndrange(2,2,2)):
                    I=base+ti.Vector([a,b,c])
                    if self.tank.inside(I):
                        w=(f[0] if a else 1.-f[0])*(f[1] if b else 1.-f[1])*(f[2] if c else 1.-f[2])
                        ti.atomic_add(self.weight[I][d],fixed(w))
                        ti.atomic_add(self.momentum[I][d],fixed(w*velocity[d]))
        for I in ti.grouped(self.weight):
            self.tank.weight[I]=unpack(self.weight[I])
            self.tank.vel[I]=unpack(self.momentum[I])

    def check(self):
        if self.error[None]:raise FloatingPointError('Unsafe contribution to a fixed-point reduction')


@ti.data_oriented
class StableDensity(BaseDensity):
    def __init__(self,sim):
        super().__init__(sim)
        check_bound(sim.n,1.)
        self.count=ti.field(ti.i64,shape=self.grid.shape)

    @ti.kernel
    def splat(self):
        for I in ti.grouped(self.count):self.count[I]=0
        for j in self.sim.p:
            if self.sim.exit_side[j]:continue
            g=(self.sim.p[j]-self.start)/self.step
            base=ti.cast(ti.floor(g),ti.i32)
            f=g-base
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                I=base+ti.Vector([a,b,c])
                if (I>=0).all() and (I<self.dims).all():
                    w=(f[0] if a else 1.-f[0])*(f[1] if b else 1.-f[1])*(f[2] if c else 1.-f[2])
                    ti.atomic_add(self.count[I],fixed(w))
        for I in ti.grouped(self.count):self.grid[I]=unpack(self.count[I])


def reconstruction(sim):
    return StableDensity(sim) if sim.stable else BaseDensity(sim)

