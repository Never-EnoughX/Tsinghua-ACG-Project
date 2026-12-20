"""Analytic checks for the production MAC pressure kernel and rigid integrator.

Run with python -B tests/test_pressure_faces.py. Set NAIWA_TEST_CUDA=1 to
run the same small grid on a CUDA device instead of the default CPU.
"""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import taichi as ti

from dynamics.pressure_body import advance_body
from fluid.pressure_faces import PressureFaces, FROG

# These are physical test inputs, independent of the solver constants.
DX, GRAVITY, DT, DENSITY = .045, 9.81, 1 / 192, 1000.
ORIGIN = np.array([-.26, -.22, -.45])
BOX = np.s_[3:8, 3:7, 3:6]
CENTROID = ORIGIN + DX * np.array([5.5, 5., 4.5])
BOX_J = DENSITY * GRAVITY * (5 * 4 * 3 * DX**3) * DT
BOX_FACES = 2 * (5 * 4 + 4 * 3 + 5 * 3)


@ti.data_oriented
class TinyTank:
    """Fluid 1, moving solid 2, glass 3, air 0. No marker cloud required."""
    def __init__(self):
        self.shape = (12, 11, 10)
        self.size = ti.Vector(list(self.shape))
        self.dx = DX
        self.dx_origin = ti.Vector(ORIGIN.tolist())
        self.cell = ti.field(ti.i32, shape=self.shape)
        self.pressure = ti.field(ti.f32, shape=self.shape)
        self.scratch = ti.field(ti.f32, shape=self.shape)
        self.com = ti.Vector.field(3, ti.f32, shape=())

        # The online kernel compares the two SDF values before assigning faces.
        self.rcenter = ti.Vector.field(3, ti.f32, shape=5)
        self.rotation = ti.Matrix.field(3, 3, ti.f32, shape=())
        self.origin = ti.Vector.field(3, ti.f32, shape=())
        self.sdf_origin = self.dx_origin
        self.sdf_shape = self.size
        self.spacing_sdf = DX
        self.sdf = ti.field(ti.f32, shape=self.shape)
        self.top = ti.field(ti.f32, shape=self.shape[:2])
        self.local_delta = ti.field(ti.f32, shape=self.shape[:2])
        self.layer = .84
        self.rotation[None] = np.eye(3)
        self.sdf.fill(-.02)

    @ti.func
    def kind(self, index):
        value = 3
        if (index >= 0).all() and (index < self.size).all():
            value = self.cell[index]
        return value

    @ti.func
    def nearest_rabbit(self, p):
        # Neither candidate is outside. Only the right one wins the SDF tie-break.
        depth = -.03 if p[0] > 0. else -.01
        return depth, ti.Vector([0., 0., 1.]), 3


class TestPressureFaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cuda = os.environ.get('NAIWA_TEST_CUDA') == '1'
        ti.init(arch=ti.cuda if cuda else ti.cpu, enable_fallback=False,
                offline_cache=False, cpu_max_num_threads=2)
        cls.tank = TinyTank()
        cls.entry = PressureFaces(cls.tank)
        cls.online = PressureFaces(cls.tank, online=True)

    def setUp(self):
        g = self.tank
        self.cells = np.ones(g.shape, dtype=np.int32)
        self.cells[BOX] = 2
        g.cell.from_numpy(self.cells)
        g.com[None] = CENTROID
        z = ORIGIN[2] + (np.arange(g.shape[2]) + .5) * DX
        physical_pressure = DENSITY * GRAVITY * (-z)
        grid = physical_pressure * DT / (DENSITY * DX)
        g.pressure.from_numpy(np.broadcast_to(grid, g.shape).astype(np.float32))
        g.scratch.fill(0.)

    def test_hydrostatic_box_and_buffer_parity(self):
        loads, wet = self.entry.read(GRAVITY)
        self.assertEqual(wet[FROG], BOX_FACES)
        self.assertEqual(wet.sum(), BOX_FACES)
        np.testing.assert_allclose(loads[FROG], [0, 0, BOX_J, 0, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(loads[:FROG], 0)
        self.tank.scratch.copy_from(self.tank.pressure)
        self.tank.pressure.fill(0.)
        odd, counts = self.entry.read(GRAVITY, sweeps=51)
        np.testing.assert_array_equal(odd, loads)
        np.testing.assert_array_equal(counts, wet)

    def test_off_center_pressure_torque(self):
        offset = np.array([.073, -.041, .09])
        self.tank.com[None] = CENTROID + offset
        loads, _ = self.entry.read(GRAVITY)
        expected = np.cross(-offset, [0., 0., BOX_J])
        np.testing.assert_allclose(loads[FROG, 3:], expected, atol=1e-6)

    def test_constant_pressure_cancels(self):
        self.tank.com[None] = CENTROID + np.array([.06, .02, -.03])
        self.tank.pressure.fill(1.75)
        loads, wet = self.entry.read(0.)
        self.assertEqual(wet[FROG], BOX_FACES)
        np.testing.assert_allclose(loads, 0., atol=1e-6)

    def test_dry_resets_previous_load_and_ignores_glass(self):
        self.entry.read(GRAVITY)
        self.cells.fill(0)
        self.cells[BOX] = 2
        self.cells[:3] = 3
        self.cells[0] = 1  # liquid touches glass only
        self.tank.cell.from_numpy(self.cells)
        self.tank.pressure.fill(2.)
        loads, wet = self.entry.read(GRAVITY)
        np.testing.assert_array_equal(wet, 0)
        np.testing.assert_array_equal(loads, 0)

    def test_one_owner_per_wet_face(self):
        self.cells.fill(1)
        a, b = (3, 4, 4), (7, 4, 4)
        self.cells[a] = self.cells[b] = 2
        self.tank.cell.from_numpy(self.cells)
        self.tank.com[None] = ORIGIN + DX * (np.array(a) + .5)
        self.tank.rcenter[3] = ORIGIN + DX * (np.array(b) + .5)
        loads, wet = self.online.read(GRAVITY)
        np.testing.assert_array_equal(wet, [0, 0, 0, 6, 0, 6])
        expected = np.zeros((6, 6))
        expected[[3, FROG], 2] = DENSITY * GRAVITY * DX**3 * DT
        np.testing.assert_allclose(loads, expected, atol=1e-7)

    def test_one_pressure_kick_and_one_gravity_step(self):
        # Two 384 Hz solid substeps consume a single 192 Hz fluid impulse.
        body = SimpleNamespace(mass=4., gravity=GRAVITY,
                               center_of_mass=np.array([.2, .3, .4]),
                               velocity=np.array([1., -2., 3.]),
                               angular_momentum=np.zeros(3),
                               quaternion=np.array([1., 0., 0., 0.]),
                               inverse_inertia=.5 * np.eye(3))
        x0, v0 = body.center_of_mass.copy(), body.velocity.copy()
        impulse = np.array([.8, -.2, 1.5, .31, .2, -.07])
        delta_v = impulse[:3] / body.mass - np.array([0., 0., GRAVITY * DT])
        actual = sum(advance_body(body, DT / 2, impulse / 2) for _ in range(2))
        np.testing.assert_allclose(actual, impulse, atol=1e-12)
        np.testing.assert_allclose(body.velocity, v0 + delta_v, atol=1e-12)
        np.testing.assert_allclose(body.center_of_mass, x0 + DT * (v0 + .5 * delta_v))
        np.testing.assert_allclose(body.angular_momentum, impulse[3:])
        np.testing.assert_allclose(body.omega, .5 * impulse[3:])
        np.testing.assert_allclose(body.last_water_force, impulse[:3] / DT)
        np.testing.assert_allclose(body.last_water_torque, impulse[3:] / DT)
        self.assertAlmostEqual(np.linalg.norm(body.quaternion), 1.)
        v1 = body.velocity.copy()
        advance_body(body, DT, np.zeros(6))
        np.testing.assert_allclose(body.velocity, v1 - [0., 0., GRAVITY * DT])
        np.testing.assert_array_equal(body.last_water_force, 0.)


if __name__ == '__main__':
    unittest.main()
