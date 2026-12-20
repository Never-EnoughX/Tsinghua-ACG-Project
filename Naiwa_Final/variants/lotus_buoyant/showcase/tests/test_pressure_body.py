"""Independent virtual work, tank contact, and pressure-ledger regression tests."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from checks.check_frog_pressure import stage
from dynamics.pressure_body import GlassContact, SkinTransfer, apply_skin, RecordedPressure
from fluid.belly_fluid import BellyMap
from fluid.tank_bounds import HALF_X, RIM_HEIGHT


class BodyTests(unittest.TestCase):
    def test_belly_virtual_work(self):
        from dynamics.rotating_contact import RigidSimulation, configure_scene
        from dynamics.bunny_contact import MODAL_MASS
        configure_scene()
        skin = RigidSimulation().belly()
        with np.load(HERE/'cache/geometry/skin_sdf.npz') as f:
            geom = dict(f)
        sampling = BellyMap(HERE/'cache/pressure_predictor.npz', geom)
        pose = dict(belly_grid_x=skin.x[::2], belly_grid_y=skin.y[::2])
        transfer = SkinTransfer(pose, geom)
        rng = np.random.default_rng(11)
        nodal = rng.normal(size=sampling.height.shape)
        v = rng.normal(size=skin.v.shape)
        dv = rng.normal(size=skin.dv.shape)
        smooth = np.einsum('ijk,k->ij',skin.grid_basis[::2,::2],v)
        grid = smooth + (skin.Bx[::2] @ dv @ skin.By[::2].T)*skin.weight[::2,::2]
        work = np.sum(nodal * sampling.sample(grid) * sampling.live_support)
        modes, local = transfer.generalized(skin, nodal)
        self.assertAlmostEqual(float(v@modes + (dv*local).sum()), float(work), delta=2.e-5)
        for _ in range(2):
            apply_skin(skin, MODAL_MASS, modes, local, .5)
        np.testing.assert_allclose(skin.v * MODAL_MASS, modes, atol=1e-12)
        np.testing.assert_allclose(skin.dv * skin.mass, local, atol=1e-12)

    def test_frictionless_wall_and_open_rim(self):
        points = np.array([[.1,0.,0.],[-.1,0.,0.]])
        glass = GlassContact(points)
        body = SimpleNamespace(quaternion=np.array([1.,0.,0.,0.]),local_com=np.zeros(3),
                               center_of_mass=np.array([HALF_X-.09,0.,RIM_HEIGHT+.4]),
                               velocity=np.array([1.,.8,0.]),omega=np.zeros(3),mass=2.,
                               inverse_inertia=np.eye(3),angular_momentum=np.zeros(3))
        glass.solve(body)
        self.assertEqual(glass.contacts,0)
        body.center_of_mass[2] = 0.
        glass.solve(body)
        self.assertEqual(glass.contacts,1)
        self.assertLess(body.center_of_mass[0]+.1,HALF_X)
        np.testing.assert_allclose(body.velocity,[0.,.8,0.],atol=1e-12)

    def test_recorded_body_and_belly_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            initial = np.arange(6,dtype=float)
            measured = np.arange(18,dtype=float).reshape(3,6)
            modes = 1 + measured
            nodes = measured.reshape(3,3,2)
            J = np.ones((2,5,3))
            np.savez(cache/'pressure_exchange_frog.npz',initial=initial,measured=measured,
                     modal_impulse=modes,tissue_impulse=nodes,contact_sha256='same')
            np.savez(cache/'pressure_exchange.npz',measured_impulse=J,
                     measured_angular_impulse=-J,contact_sha256='same')
            replay = RecordedPressure(cache)
            np.testing.assert_array_equal(replay.get(0,J[0]*0,J[0]*0)[0],initial)
            for actual, ref in zip(replay.get(2,J[1],-J[1]),(measured[1],modes[1],nodes[1])):
                np.testing.assert_array_equal(actual,ref)
            with self.assertRaises(ValueError):
                replay.get(1,J[0],J[0])

    def test_missing_or_repeated_restart_is_detected(self):
        initial = np.arange(6,dtype=float)
        measured = np.arange(18,dtype=float).reshape(3,6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.npz'
            def save(a):
                np.savez(path, time=np.arange(1,4)/192, initial=initial, wet_faces=[10,9,11],
                         applied=a, measured=measured)
            correct = np.vstack((initial, measured[:-1]))
            save(correct)
            last, _ = stage(path,initial,3)
            np.testing.assert_array_equal(last,measured[-1])
            for error in (np.zeros(6),2*initial):
                correct[0] = error
                save(correct)
                with self.assertRaises(ValueError):
                    stage(path,initial,3)


if __name__ == '__main__':
    unittest.main()
