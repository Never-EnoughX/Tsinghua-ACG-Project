"""Skinned character with half-emerged static flotation in fresh water.

The dry geometry, submerged quadrature, solid FLIP obstacle and visible mesh
share the supplied OBJ's belly-up frame: local=(x,height-1.585,forward).
Quaternions use w,x,y,z; position is the translated OBJ origin, not the COM.
"""

from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]


def quat_product(q, p):
    w, v = q[0], q[1:]
    a, b = p[0], p[1:]
    return np.r_[w*a-v@b, w*b+a*v+np.cross(v, b)]


def spin(rotvec):
    angle = np.linalg.norm(rotvec)
    return np.r_[np.cos(angle/2), np.asarray(rotvec) * (.5*np.sinc(angle/(2*np.pi)))]


def matrix(q):
    w,x,y,z = q
    return np.array([[1.-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1.-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1.-2*(x*x+y*y)]])



def read_field():
    with np.load(HERE / "cache/geometry/skin_sdf.npz") as f:
        return f["sdf"], f["origin"], float(f["spacing"])


def skin_distance(points, sdf, origin, dx):
    loc = np.clip((points - origin) / dx, 0, np.array(sdf.shape) - 1.000001)
    base = loc.astype(np.int64)
    frac = loc - base
    result = np.zeros(len(points))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                a = frac[:, 0] if i else 1 - frac[:, 0]
                b = frac[:, 1] if j else 1 - frac[:, 1]
                c = frac[:, 2] if k else 1 - frac[:, 2]
                result += (
                    a * b * c * sdf[base[:, 0] + i, base[:, 1] + j, base[:, 2] + k]
                )
    return result


def quadrature(stride=4):
    """Aggregate true occupied voxels; volume and centroid survive coarsening."""
    sdf, origin, dx = read_field()
    indices = np.argwhere(sdf < 0)
    bins = indices // stride
    _, inv = np.unique(bins, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    points = origin + dx * np.stack(
        [np.bincount(inv, weights=indices[:, i]) / counts for i in range(3)], axis=1
    )
    return points, counts * dx**3, dx


def hull_support(points):
    # Exact original-surface support vertices for hundreds of view directions.
    # Only used to activate water sampling. The final floor QA checks all verts.
    dirs = []
    for i in range(176):
        z = 1.0 - 2 * (i + 0.5) / 176
        ang = i * 2.39996323
        dirs.append(
            [np.sqrt(1 - z * z) * np.cos(ang), np.sqrt(1 - z * z) * np.sin(ang), z]
        )
    ids = []
    for first in range(0, len(dirs), 8):
        ids.extend((points @ np.asarray(dirs[first : first + 8]).T).argmin(axis=0))
    return points[np.unique(ids)]


class TankBody:
    def __init__(self):
        self.local_points, self.point_volume, dx = quadrature()
        self.volume = float(self.point_volume.sum())
        with np.load(HERE / "cache/geometry/skin_surface.npz") as f:
            self.support = hull_support(f["points"])
        self.density = 1000.0
        self.density_ratio = 0.54
        self.mass = self.density_ratio * self.density * self.volume
        self.gravity = 9.81
        # Slightly lighter ventral tissue and denser dorsal core. Normalize
        # once, including the actual hand/foot/leg volumes, to exactly 0.54.
        rel = self.local_points - np.array([0.0, 0.20, 0.29])
        core = self.local_points - np.array([0.0, 0.13, -0.24])
        material = (
            1.0
            + 0.24 * np.exp(-0.5 * ((core / [0.56, 0.80, 0.23]) ** 2).sum(axis=1))
            - 0.40 * np.exp(-0.5 * ((rel / [0.49, 0.63, 0.24]) ** 2).sum(axis=1))
        )
        lump = (
            self.mass
            * material
            * self.point_volume
            / np.sum(material * self.point_volume)
        )
        self.local_com = lump @ self.local_points / self.mass
        self.arms = self.local_points - self.local_com
        second = (self.arms * lump[:, None]).T @ self.arms
        self.inertia = np.eye(3) * (np.trace(second) + self.mass * dx**2 / 6) - second
        self.inverse_inertia = np.linalg.inv(self.inertia)
        self.center_of_mass = np.array([0.40, 0.0, 3.95])
        self.velocity = np.zeros(3)
        self.quaternion = quat_product(
            spin([0.0, np.deg2rad(53), 0.0]), spin([np.deg2rad(10), 0.0, 0.0])
        )
        self.omega = np.zeros(3)
        self.angular_momentum = np.zeros(3)
        self.immersed_volume = 0.0
        self.last_water_force = np.zeros(3)
        self.last_water_torque = np.zeros(3)
        self.last_drag_power = 0.0
        self.spacing = 4 * dx
        # Linear decay captures low-speed return-flow resistance; quadratic
        # pressure drag dissipates the fast initial dive. Both remove energy.
        self.linear_drag = 2.55
        self.quadratic_drag = 0.33
        self.rotational_drag = 2.7

    def pose(self):
        return self.center_of_mass - matrix(
            self.quaternion
        ) @ self.local_com, self.quaternion.copy()

    def tilt(self):
        n = matrix(self.quaternion)[:, 2]
        return np.degrees(
            [np.arctan2(n[0], n[2]), -np.arcsin(np.clip(n[1], -1.0, 1.0))]
        )

    def hull_bottom(self):
        p, q = self.pose()
        return float(p[2] + np.min(self.support @ matrix(q)[2]))

    @property
    def angular_velocity(self):
        return self.omega

    def step(self, dt, surface_height=None, water_velocity=None, dry=False):
        r = matrix(self.quaternion)
        arms = self.arms @ r.T
        pos = self.center_of_mass + arms
        h = surface_height(pos[:, :2]) if callable(surface_height) else surface_height
        if h is None:
            h = 0.0
        wet = (
            np.zeros(len(arms))
            if dry
            else np.clip(0.5 + (h - pos[:, 2]) / self.spacing, 0.0, 1.0)
        )
        wet_v = self.point_volume * wet
        self.immersed_volume = float(wet_v.sum())
        vel = self.velocity + np.cross(self.omega, arms)
        flow = water_velocity(pos) if callable(water_velocity) else water_velocity
        if flow is not None:
            vel -= flow
        drag = (
            -self.density
            * (
                wet_v
                * (self.linear_drag + self.quadratic_drag * np.linalg.norm(vel, axis=1))
            )[:, None]
            * vel
        )
        torque_d = np.zeros(3)
        if self.immersed_volume > 0:
            centered = arms - wet_v @ arms / self.immersed_volume
            omega_v = np.cross(self.omega, centered)
            torque_d = np.cross(
                centered,
                -self.density * self.rotational_drag * wet_v[:, None] * omega_v,
            ).sum(axis=0)
        self.last_drag_power = float((drag * vel).sum() + torque_d @ self.omega)
        forces = drag.copy()
        forces[:, 2] += self.density * self.gravity * wet_v
        self.last_water_force = forces.sum(axis=0)
        self.last_water_torque = np.cross(arms, forces).sum(axis=0) + torque_d
        a = self.last_water_force / self.mass - np.array([0.0, 0.0, self.gravity])
        dv = dt * a
        self.center_of_mass += dt * (self.velocity + 0.5 * dv)
        self.velocity += dv
        self.angular_momentum += dt * self.last_water_torque
        self.omega = r @ self.inverse_inertia @ r.T @ self.angular_momentum
        self.quaternion = quat_product(spin(dt * self.omega), self.quaternion)
        self.quaternion /= np.linalg.norm(self.quaternion)
        r = matrix(self.quaternion)
        self.omega = r @ self.inverse_inertia @ r.T @ self.angular_momentum
