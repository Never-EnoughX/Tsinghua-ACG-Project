"""Pressure impulses from the liquid side of each moving MAC boundary face."""
import numpy as np
import taichi as ti

from fluid.stable_sums import check_bound, fixed, UNIT
from fluid.water_deep import Tank as FrogGeometry

FROG = 5                       # 0..4 are the five scanned rabbit bodies
RHO = 1000.0
DT = 1.0 / 192
SWEEPS = 52


@ti.data_oriented
class PressureFaces:
    """One pressure field, one owner per wet face, world-space impulses in N s."""
    def __init__(self, sim, *, online=False):
        self.sim = sim
        self.online = online
        check_bound(6 * int(np.prod(sim.shape)), 64.)
        self.sums = ti.Vector.field(6, ti.i64, shape=6)
        self.wet = ti.field(ti.i32, shape=6)
        self.invalid = ti.field(ti.i32, shape=())
        if online:
            self.skin = ti.field(ti.i64, shape=sim.top.shape)

    @ti.func
    def owner(self, p):
        j = FROG
        if ti.static(self.online):
            b, _, candidate = self.sim.nearest_rabbit(p)
            if candidate >= 0 and b <= 0.:
                d, _ = FrogGeometry.body_sdf(self.sim, p)
                if b < d:
                    j = candidate
        return j

    @ti.func
    def tissue(self, face, impulse):
        # Transpose of BellyTank.solid_velocity. This is virtual work on
        # internal coordinates, not a second impulse on the centre of mass.
        R = self.sim.rotation[None]
        local = R.transpose() @ (face - self.sim.origin[None])
        normal_j = (R.transpose() @ impulse)[2]
        uv = (local - self.sim.sdf_origin) / self.sim.spacing_sdf
        i, j = ti.cast(ti.floor(uv[0]), ti.i32), ti.cast(ti.floor(uv[1]), ti.i32)
        if 0 <= i < self.sim.sdf_shape[0]-1 and 0 <= j < self.sim.sdf_shape[1]-1:
            x, y = uv[0]-i, uv[1]-j
            for a, b in ti.static(ti.ndrange(2, 2)):
                w = (x if a else 1.-x) * (y if b else 1.-y)
                frac = (local[2] - self.sim.top[i+a,j+b] + self.sim.layer) / (self.sim.layer + self.sim.local_delta[i+a,j+b])
                ti.atomic_add(self.skin[i+a,j+b], fixed(normal_j * w * ti.min(1.,ti.max(0.,frac))))

    @ti.kernel
    def integrate(self, pressure: ti.template(), gdt: ti.f32):
        for I in ti.grouped(self.sim.cell):
            if self.sim.cell[I] != 2:   # solid only, never glass (3), air (0) or fluid (1)
                continue
            p = self.sim.dx_origin + (I + .5)*self.sim.dx
            owner = self.owner(p)
            com = self.sim.com[None]
            if ti.static(self.online):
                if owner != FROG:
                    com = self.sim.rcenter[owner]
            for axis in ti.static(range(3)):
                e = ti.Vector.unit(3, axis)
                for direction in range(2):
                    side = 2*direction-1
                    J = I + side*e
                    if self.sim.kind(J) == 1:
                        K = J + side*e
                        value = pressure[J]
                        if self.sim.kind(K) == 1:
                            value += .5*(pressure[J] - pressure[K])
                        elif ti.static(axis == 2):
                            value += .5*side*gdt
                        # stored P = p * dt / (rho * dx), so p dA dt = rho dx^3 P
                        impulse = -side*e*value*(RHO*self.sim.dx**3)
                        face = p + .5*self.sim.dx*side*e
                        torque = (face - com).cross(impulse)
                        load = ti.Vector([impulse[0],impulse[1],impulse[2],torque[0],torque[1],torque[2]])
                        if ti.abs(load).max() <= 64. and (load == load).all():
                            ti.atomic_add(self.sums[owner], fixed(load))
                            ti.atomic_add(self.wet[owner], 1)
                            if ti.static(self.online):
                                if owner == FROG:
                                    self.tissue(face, impulse)
                        else:
                            self.invalid[None] = 1

    def read(self, gravity, *, sweeps=SWEEPS):
        self.invalid.fill(0)
        self.sums.fill(0)
        self.wet.fill(0)
        if self.online:
            self.skin.fill(0)
        # SlipTank.pressure_solve ping-pongs between these two fields.
        field = self.sim.pressure if sweeps % 2 == 0 else self.sim.scratch
        self.integrate(field, gravity*DT)
        if self.invalid[None]:
            raise FloatingPointError("Nonfinite or unsafe boundary pressure impulse")
        return self.sums.to_numpy()*UNIT, self.wet.to_numpy()
