"""Six-DOF pressure dynamics. Surface samples are diagnostics only."""
import numpy as np
from dynamics.body_deep import matrix, quat_product, spin
from fluid.tank_bounds import HALF_X, HALF_Y, BOTTOM, RIM_HEIGHT


class GlassContact:
    """Unilateral frictionless wall contact on the frog's measured hull."""
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)
        low, high = self.points.min(0), self.points.max(0)
        self.mid = .5*(low+high)
        self.half = .5*(high-low)
        self.normals = np.array([[0,0,1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]],dtype=float)
        self.limits = np.array([BOTTOM,-HALF_X,-HALF_X,-HALF_Y,-HALF_Y])
        self.contacts = 0
        self.max_correction = 0.

    def solve(self, body):
        # Broad phase uses an oriented bound. Narrow phase uses the actual
        # exterior samples, never a sphere or the unfolded box.
        margin = .001
        R = matrix(body.quaternion)
        p = body.center_of_mass - R @ body.local_com
        center, extent = p + R @ self.mid, np.abs(R) @ self.half
        gaps = self.normals @ center - np.abs(self.normals) @ extent - self.limits
        if min(gaps) > margin or center[2]-extent[2] > RIM_HEIGHT:
            return
        world = self.points @ R.T + p
        under = world[:,2] <= RIM_HEIGHT
        if not under.any():
            return
        inv = R @ body.inverse_inertia @ R.T
        for axis in np.flatnonzero(gaps <= margin):
            n = self.normals[axis]
            d = world @ n
            if axis:
                d[~under] = np.inf
            k = d.argmin()
            depth = self.limits[axis] + margin - d[k]
            if depth <= 0.:
                continue
            self.contacts += 1
            self.max_correction = max(self.max_correction, float(depth))
            arm = world[k] - body.center_of_mass
            vn = n @ (body.velocity + np.cross(body.omega, arm))
            if vn < 0.:
                a = np.cross(arm,n)
                impulse = -vn / (1./body.mass + a @ inv @ a)
                body.velocity += n * (impulse/body.mass)
                body.angular_momentum += a * impulse
                body.omega = inv @ body.angular_momentum
            body.center_of_mass += depth*n
            world += depth*n


def advance_body(body, dt, impulse):
    """Integrate one mechanical step of gravity and the supplied pressure impulse."""
    impulse = np.asarray(impulse, dtype=float)
    if impulse.shape != (6,) or not np.isfinite(impulse).all() or not dt > 0:
        raise ValueError("Expected a finite pressure impulse and angular impulse")
    old_v = body.velocity.copy()
    old_L = body.angular_momentum.copy()
    body.last_water_force = impulse[:3] / dt
    body.last_water_torque = impulse[3:] / dt
    dv = impulse[:3] / body.mass
    dv[2] -= dt * body.gravity
    body.center_of_mass += dt * (body.velocity + .5 * dv)
    body.velocity += dv
    body.angular_momentum += impulse[3:]
    R = matrix(body.quaternion)
    omega = R @ body.inverse_inertia @ R.T @ body.angular_momentum
    body.quaternion = quat_product(spin(dt * omega), body.quaternion)
    body.quaternion /= np.linalg.norm(body.quaternion)
    R = matrix(body.quaternion)
    body.omega = R @ body.inverse_inertia @ R.T @ body.angular_momentum
    # Measure the actual change independently for the transfer audit.
    applied = (body.velocity - old_v) * body.mass
    applied[2] += body.mass * body.gravity * dt
    result = np.r_[applied, body.angular_momentum - old_L]
    if hasattr(body, 'glass'):
        body.glass.solve(body)
    return result


def report_volume(body, plane):
    pos = body.center_of_mass + body.arms @ matrix(body.quaternion).T
    h = plane[0] + pos[:, :2] @ plane[1:]
    wet = np.clip(.5 + (h - pos[:, 2])/body.spacing, 0., 1.)
    body.immersed_volume = float(body.point_volume @ wet)


class SkinTransfer:
    """Adjoint of the mechanical-grid to SDF texture interpolation."""
    def __init__(self, pose, geometry):
        def weights(axis, knots):
            coord = geometry['origin'][axis] + float(geometry['spacing'])*np.arange(geometry['sdf'].shape[axis])
            return np.stack([np.interp(coord, knots, row, left=0., right=0.)
                             for row in np.eye(len(knots))], axis=1)
        self.X = weights(0,pose['belly_grid_x'])
        self.Y = weights(1,pose['belly_grid_y'])

    def generalized(self, skin, nodal):
        if not np.any(nodal):
            return np.zeros_like(skin.v), np.zeros_like(skin.dv)
        # Match OnlineBunnies.pose, including the 2:1 sampling and the seam mask.
        grid = self.X.T @ nodal @ self.Y
        modes = np.einsum('ij,ijk->k', grid, skin.grid_basis[::2,::2])
        tissue = skin.Bx[::2].T @ (grid * skin.weight[::2,::2]) @ skin.By[::2]
        return modes, tissue


def apply_skin(skin, modal_mass, modes, tissue, fraction):
    if not np.isfinite(modes).all() or not np.isfinite(tissue).all():
        raise FloatingPointError('Invalid pressure on the elastic belly')
    skin.v += fraction * modes / modal_mass
    skin.dv += fraction * tissue / skin.mass


class RecordedPressure:
    """Replay the exact measured loads for the mechanical audits and benchmarks."""
    def __init__(self, cache):
        with np.load(cache/'pressure_exchange_frog.npz') as f:
            stamp = str(f['contact_sha256'])
            self.initial = f['initial']
            self.body, self.modes, self.nodes = f['measured'], f['modal_impulse'], f['tissue_impulse']
        with np.load(cache/'pressure_exchange.npz') as f:
            if str(f['contact_sha256']) != stamp:
                raise ValueError('Frog and rabbit pressure tracks belong to different runs')
            self.J, self.T = f['measured_impulse'], f['measured_angular_impulse']

    def get(self, index, J, T):
        if index == 0:
            if np.any(J) or np.any(T):
                raise ValueError('Nonzero initial rabbit impulse')
            return self.initial, np.zeros_like(self.modes[0]), np.zeros_like(self.nodes[0])
        k = index - 1
        if not np.array_equal(self.J[k], J) or not np.array_equal(self.T[k], T):
            raise ValueError('Replay inputs differ from this scene. Supply the matching frog_load.')
        return self.body[k], self.modes[k], self.nodes[k]
