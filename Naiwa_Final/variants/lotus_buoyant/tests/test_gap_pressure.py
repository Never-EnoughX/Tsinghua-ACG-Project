"""CPU regression for the pressure mask and transfer kernels used on CUDA.

Run with python tests/test_gap_pressure.py. No geometry or movie assets are required.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import subprocess
import unittest

import numpy as np
import taichi as ti

from fluid.gap_pressure import TrappedFilms
from fluid.replay_entry_water import Tank
from fluid.stable_sums import StableTransfer,check_bound


class _PressureCases:
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, offline_cache=False, cpu_max_num_threads=2)
        # Only allocate fields used by Tank.kind/inside and the projection.
        g = object.__new__(Tank)
        g.shape = (16, 10, 8)
        g.size = ti.Vector(list(g.shape))
        g.dx = .045
        g.dx_origin = ti.Vector([-.3, -.2, -.1])
        g.cell = ti.field(ti.i32, shape=g.shape)
        g.pressure = ti.field(ti.f32, shape=g.shape)
        g.scratch = ti.field(ti.f32, shape=g.shape)
        cls.grid = g
        cls.films = TrappedFilms(g)

    def setUp(self):
        self.cells = np.full(self.grid.shape, 2, np.int32)  # moving solid

    def check(self, removed=()):
        expected = self.cells.copy()
        for pos in removed:
            expected[pos] = 0
        self.grid.cell.from_numpy(self.cells)
        self.grid.pressure.fill(9.)
        self.grid.scratch.fill(-3.)
        total = self.films.total_cell_steps
        self.assertEqual(self.films.separate(), len(removed))
        self.assertEqual(self.films.total_cell_steps, total + len(removed))
        np.testing.assert_array_equal(self.grid.cell.to_numpy(), expected)
        for field, val in ((self.grid.pressure, 9.), (self.grid.scratch, -3.)):
            np.testing.assert_array_equal(field.to_numpy(), np.where(expected != self.cells, 0., val))

    def test_sealed_and_open_components(self):
        trapped = [(4, 3, 2), (5, 3, 2), (5, 4, 2)]
        for pos in trapped:
            self.cells[pos] = 1
        # Diagonal proximity does not connect pressure across MAC faces.
        self.cells[6:14, 5, 2] = 1
        self.cells[14, 5, 2] = 0
        self.check(trapped)
        # A newly opened face must restore projection in the entire film.
        self.cells[6, 4, 2] = 1
        self.check()

    def test_neck_connected_to_resolved_bulk(self):
        self.cells[1:4, 3:6, 2:5] = 1
        self.cells[4:15, 4, 3] = 1
        self.check()

    def test_fixed_walls_and_free_surface(self):
        self.cells[1:6, 1:6, 1:6] = 3
        self.cells[3, 3, 3] = 1  # only fixed walls, no moving solid
        self.cells[10, 4, -1] = 1  # top opens to air beyond the grid
        self.check()

    def test_single_cell_and_repeated_projection(self):
        self.cells[3, 3, 3] = 1
        self.check([(3, 3, 3)])
        self.assertEqual(self.films.separate(), 0)

    def test_fixed_sum_particle_permutation(self):
        tank=object.__new__(Tank)
        tank.n=1024
        tank.dx=.125
        tank.dx_origin=ti.Vector([0.,0.,0.])
        tank.shape=(8,8,8)
        tank.size=ti.Vector(list(tank.shape))
        tank.cell=ti.field(ti.i32,shape=tank.shape)
        tank.p=ti.Vector.field(3,ti.f32,shape=tank.n)
        tank.v=ti.Vector.field(3,ti.f32,shape=tank.n)
        tank.exit_side=ti.field(ti.i32,shape=tank.n)
        tank.vel=ti.Vector.field(3,ti.f32,shape=tank.shape)
        tank.weight=ti.Vector.field(3,ti.f32,shape=tank.shape)
        tank.reductions=StableTransfer(tank)
        rng=np.random.default_rng(192)
        p=rng.uniform(.27,.73,size=(tank.n,3)).astype('f')
        v=rng.uniform(-6,6,size=p.shape).astype('f')
        away=np.zeros(tank.n,np.int32)
        away[::11]=1
        def measure(index,stable):
            tank.stable=stable
            tank.p.from_numpy(p[index])
            tank.v.from_numpy(v[index])
            tank.exit_side.from_numpy(away[index])
            tank.reset_grid()
            tank.scatter_markers()
            tank.reductions.check()
            return tank.weight.to_numpy(),tank.vel.to_numpy(),tank.cell.to_numpy()
        reference=measure(np.arange(tank.n),False)
        a=measure(np.arange(tank.n),True)
        b=measure(rng.permutation(tank.n),True)
        for value,again,baseline in zip(a,b,reference):
            np.testing.assert_array_equal(value,again)
            np.testing.assert_allclose(value,baseline,atol=2e-5,rtol=2e-6)
        np.testing.assert_allclose(a[0].sum(axis=(0,1,2),dtype=float),(away==0).sum(),atol=.0002)
        np.testing.assert_allclose(a[1].sum(axis=(0,1,2),dtype=float),v[away==0].sum(0,dtype=float),atol=.0002)
        with self.assertRaises(OverflowError):
            check_bound(1<<31,2.)


if os.name=='nt' and __name__!='__main__':
    class TestPressureProcess(unittest.TestCase):
        def test_pressure_cases_in_isolated_runtime(self):
            # On localized Windows a failed Taichi 1.7.4 native shutdown
            # cannot safely be retried in the test runner's exit handler.
            subprocess.run([sys.executable,'-u',os.path.abspath(__file__),'-v'],check=True)
else:
    class TestTrappedFilms(_PressureCases,unittest.TestCase):
        pass


if __name__ == '__main__':
    status = int(not unittest.main(exit=False).result.wasSuccessful())
    ti.sync()
    try:
        ti.reset()
    except UnicodeDecodeError as exc:
        if os.name!='nt':raise
        print(f'Localized Taichi cleanup error on Windows after synchronization ({exc.reason}).',file=sys.stderr)
        # Same localized Taichi shutdown error as replay_entry_water.finish_cuda.
        # Preserve the actual test outcome, including assertion failures.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)
    sys.exit(status)
