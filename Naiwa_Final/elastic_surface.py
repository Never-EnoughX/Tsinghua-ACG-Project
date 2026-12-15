"""A deformable rectangular textile swatch with two held edges.

All coefficients are dimensionless scene parameters. The sample load can
translate along a prescribed guide normal. The optional artist handle acts
only while a target is supplied; removing it leaves the sheet unconstrained
except for its two fixed rows and its own stretching and bending elasticity.
"""

import numpy as np


class ElasticSurface:
    def __init__(self, rest, normal, gravity=(0.0, 0.0, -6.0), iterations=4):
        grid = np.asarray(rest, dtype=float)
        if grid.ndim != 3 or grid.shape[2] != 3 or min(grid.shape[:2]) < 3:
            raise ValueError("Expected a rectangular grid of at least 3 by 3 vertices")
        self.rows, self.cols = grid.shape[:2]
        self.rest = grid.reshape(-1, 3).copy()
        self.x = self.rest.copy()
        self.v = np.zeros_like(self.x)
        self.normal = np.asarray(normal, dtype=float)
        if not np.isfinite(self.normal).all() or np.linalg.norm(self.normal) < 1.0e-9:
            raise ValueError("The guide direction must be a finite nonzero vector")
        self.normal = self.normal / np.linalg.norm(self.normal)
        self.gravity = np.asarray(gravity, dtype=float)
        self.iterations = int(iterations)
        if self.iterations < 1:
            raise ValueError("Use at least one projection iteration")
        ids = np.arange(len(self.x)).reshape(self.rows, self.cols)
        self.w = np.full(len(self.x), 1.0 / 0.019)
        self.w[ids[[0, -1]]] = 0.0
        self.free = self.w > 0.0
        self.center = int(ids[self.rows // 2, self.cols // 2])
        self.origin = self.rest[self.center].copy()
        # A finite-width grasp patch permits a smooth fold around the handle.
        self.handle = ids[self.rows // 2, [0, -1]]
        self.handle_rest = self.rest[self.handle].mean(axis=0)
        a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
        self.tri = np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3)
        pairs = [(ids[:-1], ids[1:]), (ids[:, :-1], ids[:, 1:]), (a, d), (b, c)]
        self.edge = np.concatenate(
            [np.stack((i, j), axis=-1).reshape(-1, 2) for i, j in pairs]
        )
        self.edge_len = np.linalg.norm(
            self.x[self.edge[:, 1]] - self.x[self.edge[:, 0]], axis=1
        )
        if not np.isfinite(self.edge_len).all() or np.min(self.edge_len) <= 1.0e-8:
            raise ValueError("The rest mesh contains collapsed or nonfinite edges")
        structural = pairs[0][0].size + pairs[1][0].size
        self.stretch = np.full(len(self.edge), 0.00060)
        self.stretch[:structural] = 0.000085
        self.edge_w = self.w[self.edge]
        self.hinge = self._hinges()
        self.hinge_w = self.w[self.hinge]
        self.rest_angles, _ = self._angles(self.rest)
        self.sites = np.vstack((np.repeat(ids.reshape(-1, 1), 3, axis=1), self.tri))
        self.stencil = np.zeros(self.sites.shape)
        self.stencil[: len(self.x), 0] = 1.0
        self.stencil[len(self.x) :] = 1.0 / 3
        self.mass = None
        self.radius = 0.0
        self.load_q = self.load_v = 0.0
        self.support_impulse = 0.0

    def _hinges(self):
        """Each internal transition between two triangles gives one hinge."""
        opposite, hinges = {}, []
        for i, j, k in self.tri:
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                edge = (min(a, b), max(a, b))
                if edge in opposite:
                    hinges.append((*edge, opposite.pop(edge), c))
                else:
                    opposite[edge] = c
        return np.asarray(hinges, dtype=int)

    def _angles(self, x):
        a, b, c, d = x[self.hinge].transpose(1, 0, 2)
        axis = b - a
        length = np.maximum(np.linalg.norm(axis, axis=1), 1.0e-10)
        axis = axis / length[:, None]
        ac, ad = c - a, d - a
        uc, ud = (ac * axis).sum(axis=1), (ad * axis).sum(axis=1)
        nc, nd = ac - uc[:, None] * axis, ad - ud[:, None] * axis
        angles = np.arctan2(
            -(np.cross(nc, nd) * axis).sum(axis=1), -(nc * nd).sum(axis=1)
        )
        gc = -np.cross(axis, nc) / np.maximum((nc * nc).sum(axis=1), 1.0e-12)[:, None]
        gd = np.cross(axis, nd) / np.maximum((nd * nd).sum(axis=1), 1.0e-12)[:, None]
        gb = -(uc[:, None] * gc + ud[:, None] * gd) / length[:, None]
        return angles, np.stack((-gb - gc - gd, gb, gc, gd), axis=1)

    def _accumulate(self, indices, delta):
        for axis in range(3):
            self.x[:, axis] += np.bincount(
                indices.ravel(), delta[:, :, axis].ravel(), minlength=len(self.x)
            )

    def _sites_xyz(self):
        return np.einsum("nki,nk->ni", self.x[self.sites], self.stencil)

    def seat_position(self, radius):
        """Find the sphere center tangent to the highest support sample."""
        diff = self._sites_xyz() - self.origin
        height = diff @ self.normal
        tangent = diff - height[:, None] * self.normal
        cap = radius**2 - (tangent * tangent).sum(axis=1)
        inside = cap >= 0.0
        level = np.max(height[inside] + np.sqrt(cap[inside])) if inside.any() else 0.0
        return self.origin + self.normal * level

    @property
    def support_position(self):
        return self.origin + self.normal * self.load_q

    def set_load(self, mass, radius):
        """Place a guided ball on the current swatch, without initial velocity."""
        if min(mass, radius) <= 0:
            raise ValueError("Load mass and radius must be positive")
        self.mass, self.radius = mass, radius
        self.load_q = (self.seat_position(radius) - self.origin) @ self.normal + 0.004
        self.load_v = 0.0

    def remove_load(self):
        self.mass = None
        self.load_v = 0.0

    def _contact(self, dt):
        # Closest among actual vertices and triangle centroids; the sphere
        # exchanges a compressive correction with that sample's three nodes.
        delta = self.support_position - self._sites_xyz()
        distance2 = (delta * delta).sum(axis=1)
        k = int(np.argmin(distance2))
        distance = np.sqrt(distance2[k])
        if distance >= self.radius:
            return
        normal = delta[k] / max(distance, 1.0e-10)
        guide = normal @ self.normal
        nodes, bary = self.sites[k], self.stencil[k]
        denom = guide**2 / self.mass + np.sum(self.w[nodes] * bary**2)
        if denom <= 1.0e-12:
            return
        lam = (self.radius - distance) / denom
        self.load_q += lam * guide / self.mass
        # Stencils for a vertex repeat its index but assign weight to it once.
        active = bary > 0
        self.x[nodes[active]] -= (lam * self.w[nodes[active]] * bary[active])[
            :, None
        ] * normal
        self.support_impulse += lam / dt

    def step(self, dt, target=None):
        """Advance one substep. Target is the world position of the grasp patch.

        Typical display usage divides a frame into substeps of 1/144 s or less.
        Returns the magnitude of the sampled compressive load impulse.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("The substep duration must be positive and finite")
        old = self.x.copy()
        self.support_impulse = 0.0
        damping = np.exp(-4.2 * dt)
        self.v[self.free] = damping * self.v[self.free] + dt * self.gravity
        self.x[self.free] += dt * self.v[self.free]
        if self.mass is not None:
            old_q = self.load_q
            self.load_v = damping * self.load_v + dt * (self.gravity @ self.normal)
            self.load_q += dt * self.load_v
        le, lh = np.zeros(len(self.edge)), np.zeros(len(self.hinge))
        alpha_e, alpha_h = self.stretch / dt**2, 0.013 / dt**2
        alpha_grasp = 0.000012 / dt**2
        l_grasp = np.zeros(3)
        for _ in range(self.iterations):
            e = self.x[self.edge[:, 1]] - self.x[self.edge[:, 0]]
            length = np.maximum(np.linalg.norm(e, axis=1), 1.0e-10)
            dl = (
                -0.40
                * (length - self.edge_len + alpha_e * le)
                / (self.edge_w.sum(axis=1) + alpha_e)
            )
            le += dl
            move = dl[:, None] * e / length[:, None]
            self._accumulate(
                self.edge,
                np.stack(
                    (-self.edge_w[:, 0, None] * move, self.edge_w[:, 1, None] * move),
                    axis=1,
                ),
            )
            angles, gradients = self._angles(self.x)
            error = (angles - self.rest_angles + np.pi) % (2 * np.pi) - np.pi
            denom = (
                np.sum(self.hinge_w * (gradients * gradients).sum(axis=2), axis=1)
                + alpha_h
            )
            dl = -0.14 * (error + alpha_h * lh) / denom
            lh += dl
            self._accumulate(
                self.hinge, (dl[:, None] * self.hinge_w)[:, :, None] * gradients
            )
            if target is not None:
                err = self.x[self.handle].mean(axis=0) - target
                dl_grasp = -(err + alpha_grasp * l_grasp) / (
                    self.w[self.handle].sum() / 4 + alpha_grasp
                )
                l_grasp += dl_grasp
                self.x[self.handle] += 0.5 * self.w[self.handle, None] * dl_grasp
            if self.mass is not None:
                self._contact(dt)
        self.v = (self.x - old) / dt
        if self.mass is not None:
            self.load_v = (self.load_q - old_q) / dt
        return self.support_impulse
