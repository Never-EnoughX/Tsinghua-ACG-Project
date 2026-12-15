"""Reduced vertical elasticity for a deformable torso in a shallow pond.

The fifteen material coordinates carry independent masses. Bilinear shape
functions transfer point forces and displacements in opposite directions.
Curvature and mixed-derivative energies preserve the hull's smooth shape
while a freely tilting plane has zero elastic bending energy.
"""

import numpy as np

X = np.array([-0.54, 0.0, 0.54])
Y = np.linspace(-0.82, 0.82, 5)
NODE_XY = np.stack(np.meshgrid(X, Y), axis=-1).reshape(-1, 2)


def weights_for(xy):
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    uv = np.clip((xy - [X[0], Y[0]]) / [X[1] - X[0], Y[1] - Y[0]], [0, 0], [2, 4])
    ij = np.minimum(uv.astype(int), [1, 3])
    u, v = (uv - ij).T
    idx = 3 * ij[:, 1] + ij[:, 0]
    result = np.zeros((len(xy), len(NODE_XY)))
    result[np.arange(len(xy))[:, None], idx[:, None] + [0, 1, 3, 4]] = np.column_stack(
        ((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v)
    )
    return result


def curvatures():
    modes = []

    def add(nodes, factors):
        row = np.zeros(15)
        row[nodes] = factors
        modes.append(row)

    for y in range(5):
        add([3 * y, 3 * y + 1, 3 * y + 2], np.array([1, -2, 1]) / 0.54**2)
    for y in range(3):
        for x in range(3):
            p = 3 * y + x
            add([p, p + 3, p + 6], np.array([1, -2, 1]) / 0.41**2)
    for y in range(4):
        for x in range(2):
            p = 3 * y + x
            add([p, p + 1, p + 3, p + 4], np.array([1, -1, -1, 1]) / (0.54 * 0.41))
    return np.asarray(modes)


def slopes_for(xy, heights):
    xy = np.asarray(xy).reshape(-1, 2)
    lo = np.array([X[0], Y[0]])
    spacing = np.array([X[1] - X[0], Y[1] - Y[0]])
    unclipped = (xy - lo) / spacing
    uv = np.clip(unclipped, [0, 0], [2, 4])
    ij = np.minimum(uv.astype(int), [1, 3])
    u, v = (uv - ij).T
    i = 3 * ij[:, 1] + ij[:, 0]
    sx = ((1 - v) * (heights[i + 1] - heights[i]) + v * (heights[i + 4] - heights[i + 3])) / spacing[0]
    sy = ((1 - u) * (heights[i + 3] - heights[i]) + u * (heights[i + 4] - heights[i + 1])) / spacing[1]
    return np.column_stack((sx, sy)) * ((unclipped >= 0) & (unclipped <= [2, 4]))


class FloatBody:
    def __init__(self, cfg, mass_fraction, z0):
        self.fraction = np.asarray(mass_fraction)
        self.mass = cfg["torso_mass"] * self.fraction
        self.inv = 1 / self.mass
        self.q = np.full(15, z0, dtype=float)
        self.v = np.zeros(15)
        D = curvatures()
        self.K = cfg.get("hull_bending_stiffness", 2.2) * (0.54 * 0.41) * (D.T @ D)
        self.C = cfg.get("hull_internal_damping", 0.12) * self.K
        self.dt = None

    def advance(self, dt, forces, gravity):
        if self.dt != dt:
            self.dt = dt
            self.effective = np.linalg.inv(np.diag(self.mass) + dt * self.C + dt**2 * self.K)
        rhs = self.mass * self.v + dt * (forces - self.mass * gravity - self.K @ self.q)
        self.v = self.effective @ rhs
        self.q += dt * self.v

    def mode_heights(self):
        return self.q - self.fraction @ self.q
