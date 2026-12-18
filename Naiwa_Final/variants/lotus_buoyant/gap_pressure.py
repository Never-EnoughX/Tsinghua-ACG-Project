"""Separate trapped sub-grid films from the free-surface pressure projection.

A droplet squeezed between moving solids can round to several liquid cells
with *only* prescribed solid velocities around them. Such a component has
a Neumann nullspace, and a moving wall can give it nonzero net divergence.
Ordinary Jacobi sweeps then amplify an arbitrary pressure offset. Keep
the particles, gravity, advection and both SDF contacts, but do not assign an
incompressible pressure to an isolated film with no resolved interior.
"""
import taichi as ti


@ti.data_oriented
class TrappedFilms:
    def __init__(self, tank):
        self.tank = tank
        self.front = ti.field(ti.i32, shape=tank.shape)
        self.back = ti.field(ti.i32, shape=tank.shape)
        self.last_cells = 0
        self.total_cell_steps = 0

    @ti.kernel
    def _seed(self):
        for I in ti.grouped(self.tank.cell):
            candidate = 0
            if self.tank.cell[I] == 1:
                touches_body = 0
                touches_air = 0
                for axis in ti.static(range(3)):
                    for sign in ti.static((-1, 1)):
                        neighbor = self.tank.kind(I + sign * ti.Vector.unit(3, axis))
                        touches_air |= ti.cast(neighbor == 0, ti.i32)
                        touches_body |= ti.cast(neighbor == 2, ti.i32)
                candidate = touches_body * (1 - touches_air)
            self.front[I] = candidate

    @ti.kernel
    def _peel(self, src: ti.template(), dst: ti.template()) -> ti.i32:
        changed = 0
        for I in ti.grouped(self.tank.cell):
            film = src[I]
            if film != 0:
                for axis in ti.static(range(3)):
                    for sign in ti.static((-1, 1)):
                        J = I + sign * ti.Vector.unit(3, axis)
                        if self.tank.inside(J):
                            if self.tank.cell[J] == 1 and src[J] == 0:
                                film = 0
            dst[I] = film
            changed += src[I] - film
        return changed

    @ti.kernel
    def _exclude(self, mask: ti.template()) -> ti.i32:
        count = 0
        for I in ti.grouped(self.tank.cell):
            if mask[I] != 0:
                self.tank.cell[I] = 0
                self.tank.pressure[I] = 0.0
                self.tank.scratch[I] = 0.0
                count += 1
        return count

    def separate(self):
        # A face path to ANY air-exposed or interior liquid cell preserves
        # pressure throughout the component. Use the MAC operator's exact
        # stencil and double buffering, including for long narrow channels.
        self._seed()
        src, dst = self.front, self.back
        while self._peel(src, dst):
            src, dst = dst, src
        self.last_cells = self._exclude(src)
        self.total_cell_steps += self.last_cells
        return self.last_cells

