"""Belly-up flotation, staggered-grid surface waves and a tetrahedral XPBD insert.

Native coordinates are X right, Y toward the head, Z upward. The source OBJ is
Y-up; an upright OBJ vertex (x, height, forward) maps to (x,height-1.585,forward)
relative to the floating torso, without rotating the cache a second time.
"""

from itertools import combinations
from math import pi

import numpy as np
from taichi_water import StaggeredGrid
from float_body import FloatBody, NODE_XY, weights_for


class Pond:
    def __init__(self, cfg):
        n = cfg["water_cells"]
        half = cfg["pond_half_width"]
        self.axis = np.linspace(-half, half, n)
        self.dx = self.axis[1] - self.axis[0]
        self.x, self.y = np.meshgrid(self.axis, self.axis)
        self.eta = np.zeros((n, n))
        self.grid = StaggeredGrid(self.eta.shape)
        self.cached_dt = None
        r2 = (self.x / 0.76) ** 2 + (self.y / 1.10) ** 2
        self.mask = r2 < 1.0
        radius = r2[self.mask]
        self.cover = np.clip((1 - radius) / 0.24, 0, 1)
        self.bottom = -0.49 + 0.29 * radius
        self.thickness = 0.94 - 0.36 * radius
        # Sample the waterline on a thin ring outside the submerged footprint.
        self.ring = (r2 > 1.0) & (r2 < 1.70)
        footprint = np.column_stack((self.x[self.mask], self.y[self.mask]))
        self.hull_weights = weights_for(footprint)
        ring_xy = np.column_stack((self.x[self.ring], self.y[self.ring]))
        distance_squared = ((NODE_XY[:, None, :] - ring_xy[None, :, :]) ** 2).sum(axis=2)
        kernels = np.exp(-distance_squared / (2 * 0.37**2))
        self.ring_weights = kernels / kernels.sum(axis=1)[:, None]
        support = self.hull_weights.T @ self.columns(0.14, 0.0)
        self.mass_fraction = support / support.sum()
        self.last_height = np.zeros(len(NODE_XY))
        self.flow_height_rate = np.zeros(len(NODE_XY))
        self.previous = np.zeros_like(radius)
        self.toy_columns = np.zeros_like(self.eta)
        boundary = np.maximum(abs(self.x), abs(self.y)) / half
        self.sponge = cfg["surface_drag"] + 3.5 * np.maximum(0, (boundary - 0.73) / 0.27) ** 2
        self.depth = cfg["pond_depth"]
        self.g = cfg["gravity"]
        self.rho = cfg["fluid_density"]
        self.drag = cfg["float_drag"]
        probe = cfg["probe_xy"]
        pu, pv = (np.asarray(probe) - self.axis[0]) / self.dx
        i, j = int(pu), int(pv)
        a, b = pu - i, pv - j
        self.probe = (slice(j, j + 2), slice(i, i + 2))
        self.probe_weights = np.array([[(1 - b) * (1 - a), (1 - b) * a], [b * (1 - a), b * a]])

    def columns(self, z, level):
        return self.cover * np.clip(level - z - self.bottom, 0, self.thickness)

    def level_at(self, xy):
        uv = np.clip((xy - self.axis[0]) / self.dx, 0, len(self.axis) - 1.000001)
        i, j = uv.astype(int)
        a, b = uv - [i, j]
        return (
            (1 - a) * (1 - b) * self.eta[j, i]
            + a * (1 - b) * self.eta[j, i + 1]
            + (1 - a) * b * self.eta[j + 1, i]
            + a * b * self.eta[j + 1, i + 1]
        )

    def buoyancy(self, hull, dt):
        level = self.ring_weights @ self.eta[self.ring]
        self.flow_height_rate += min(1.0, 12 * dt) * (
            (level - self.last_height) / dt - self.flow_height_rate
        )
        self.last_height = level
        columns = self.columns(self.hull_weights @ hull.q, self.hull_weights @ level)
        volume = (self.hull_weights.T @ columns) * self.dx**2
        wet = np.minimum(1.0, volume / (0.10 * hull.fraction))
        return self.rho * self.g * volume - self.drag * hull.fraction * wet * (
            hull.v - 0.12 * self.flow_height_rate
        )

    def step(self, hull, dt, rabbits=()):
        if self.g * self.depth * (dt / self.dx) ** 2 >= 0.5:
            raise ValueError("Shallow-water CFL limit exceeded; increase substeps or coarsen the grid")
        if dt != self.cached_dt:
            damp_u = np.ascontiguousarray(np.exp(-dt * (self.sponge[:, 1:] + self.sponge[:, :-1]) / 2))
            damp_v = np.ascontiguousarray(np.exp(-dt * (self.sponge[1:] + self.sponge[:-1]) / 2))
            self.grid.set_damping(damp_u, damp_v)
            self.cached_dt = dt
        self.grid.advance(
            self.eta,
            dt * self.g / self.dx,
            dt * self.depth / self.dx,
        )
        # Linearize the moving-obstacle water source about the still-water
        # plane. The buoyant force still samples the independently evolved pond.
        current = self.columns(self.hull_weights @ hull.q, 0.0)
        self.eta[self.mask] += current - self.previous
        self.previous = current
        if any(toy.p[2] - toy.radius < toy.water_level for toy in rabbits) or getattr(
            self, "last_toy_wet", False
        ):
            displaced = np.zeros_like(self.eta)
            for toy in rabbits:
                r = toy.radius
                px, py, pz = toy.p
                volume = toy.submerged_volume()
                if not volume or max(abs(px), abs(py)) > self.axis[-1]:
                    continue
                i, j = np.clip(
                    np.rint((np.array([px, py]) - self.axis[0]) / self.dx).astype(int),
                    0,
                    len(self.axis) - 1,
                )
                a = slice(max(0, j - 2), min(len(self.axis), j + 3))
                b = slice(max(0, i - 2), min(len(self.axis), i + 3))
                w = np.exp(
                    -((self.x[a, b] - px) ** 2 + (self.y[a, b] - py) ** 2)
                    / (2 * max(0.5 * self.dx, 0.52 * r) ** 2)
                )
                displaced[a, b] += volume * w / (w.sum() * self.dx**2)
            self.eta += displaced - self.toy_columns
            self.toy_columns = displaced
            self.last_toy_wet = bool(displaced.any())


def abdominal_proxy(obj_path, rings=4, sides=16):
    """Fit a triangulated elliptical disk to the supplied Belly group's surface."""
    skin = []
    active = False
    with open(obj_path, encoding="utf8") as handle:
        for line in handle:
            if line.startswith("o "):
                active = line.strip() == "o Belly"
            elif active and line.startswith("v "):
                x, height, forward = map(float, line.split()[1:])
                skin.append((x, height - 1.585, forward))
    if not skin:
        raise ValueError("Naiwa.obj must contain the separate Belly object")
    skin = np.array(skin)
    xy = [(0.0, 0.16)]
    faces = []
    for i in range(1, rings + 1):
        for j in range(sides):
            a = 2 * pi * j / sides
            xy.append((0.57 * i / rings * np.cos(a), 0.16 + 0.39 * i / rings * np.sin(a)))
            outer = 1 + (i - 1) * sides
            a1, b1 = outer + j, outer + (j + 1) % sides
            if i == 1:
                faces.append((0, a1, b1))
            else:
                faces.extend(((a1 - sides, a1, b1), (a1 - sides, b1, b1 - sides)))
    xy = np.asarray(xy)
    heights = []
    for x, y in xy:
        d2 = (skin[:, 0] - x) ** 2 + (skin[:, 1] - y) ** 2
        near = np.argpartition(d2, 6)[:6]
        heights.append(np.average(skin[near, 2], weights=1.0 / np.maximum(d2[near], 1e-8)))
    return np.column_stack((xy, heights)), np.asarray(faces, dtype=int), sides


def signed_volumes(x, tets):
    p = x[tets]
    a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6


def scan_sole_points(path, radius):
    """Lower-envelope contact samples from the same uniformly scaled Stanford scan as the renderer."""
    with open(path, encoding="ascii") as f:
        for line in f:
            if line.startswith("element vertex "):
                count = int(line.split()[2])
            if line.strip() == "end_header":
                break
        xyz = np.loadtxt(f, max_rows=count, usecols=(0, 1, 2))
    p = np.column_stack((xyz[:, 0], -xyz[:, 2], xyz[:, 1]))
    p[:, 2] -= p[:, 2].min()
    h = p[:, 2].max()
    sole = p[p[:, 2] < 0.07 * h, :2].mean(axis=0)
    head = p[(p[:, 2] > 0.55 * h) & (p[:, 2] < 0.72 * h), :2].mean(axis=0)
    hips = p[(p[:, 2] > 0.18 * h) & (p[:, 2] < 0.39 * h), :2].mean(axis=0)
    ang = -pi / 2 - np.arctan2(*(head - hips)[::-1])
    p[:, :2] = (p[:, :2] - sole) @ np.array(((np.cos(ang), np.sin(ang)), (-np.sin(ang), np.cos(ang))))
    p *= 2.8 * radius / h
    p[:, 2] -= radius
    low = p[p[:, 2] < -0.48 * radius]
    cell = np.floor((low[:, :2] - low[:, :2].min(axis=0)) / (0.47 * radius)).astype(int)
    _, inverse = np.unique(cell, axis=0, return_inverse=True)
    return np.asarray(
        [low[inverse == i][np.argmin(low[inverse == i, 2])] for i in range(inverse.max() + 1)]
    )


class Abdomen:
    def __init__(self, proxy, cfg, z, mass_fraction):
        surface, faces, sides = proxy
        self.surface = surface
        self.faces = faces
        self.n = len(surface)
        self.rest = np.vstack((surface, surface - [0, 0, 0.22]))
        tets = []
        for triangle in faces:
            a, b, c = sorted(triangle)
            A, B, C = a + self.n, b + self.n, c + self.n
            tets.extend(((a, b, c, C), (a, b, B, C), (a, A, B, C)))
        self.tets = np.asarray(tets)
        self.edges = np.asarray(sorted({tuple(sorted(e)) for tet in tets for e in combinations(tet, 2)}))
        self.length = np.linalg.norm(self.rest[self.edges[:, 1]] - self.rest[self.edges[:, 0]], axis=1)
        self.volume = signed_volumes(self.rest, self.tets)
        self.free = self.n - sides
        self.mass = cfg["belly_mass"]
        self.w = np.zeros(2 * self.n)
        self.w[: self.free] = self.free / self.mass
        # Relaxation per constraint accounts for Jacobi accumulation at a
        # high-valence center vertex. Using one constant can excite a spurious
        # center-node vibration even while a character is floating at rest.
        self.edge_relaxation = self.relaxation(self.edges)
        self.volume_relaxation = self.relaxation(self.tets)
        self.hull = FloatBody(cfg, mass_fraction, z)
        self.material = weights_for(self.rest[:, :2])
        self.attachment = self.material.copy()
        self.attachment[: self.free] = 0.0
        self.pinned_gradients = {id(ids): self.attachment[ids] for ids in (self.edges, self.tets)}
        self.x = self.rest + [0, 0, z]
        self.v = np.zeros_like(self.x)
        self.gravity = cfg["gravity"]
        self.edge_alpha = cfg["edge_compliance"]
        self.volume_alpha = cfg["volume_compliance"]
        self.iterations = cfg["belly_iterations"]

    def relaxation(self, ids):
        degree = np.bincount(ids.ravel(), minlength=len(self.w))
        degree[self.free :] = 1
        return np.minimum(0.65, 1.45 / degree[ids].max(axis=1))

    def sync_pins(self):
        self.x[self.free :] = self.rest[self.free :]
        self.x[self.free :, 2] += self.attachment[self.free :] @ self.hull.q

    @property
    def z(self):
        return self.hull.fraction @ self.hull.q

    @property
    def vz(self):
        return self.hull.fraction @ self.hull.v

    def project(self, ids, gradients, error, lagrange, alpha, relaxation):
        w = self.w[ids]
        body_gradient = np.einsum("ck,ckj->cj", gradients[:, :, 2], self.pinned_gradients[id(ids)])
        denom = (w * np.einsum("nki,nki->nk", gradients, gradients)).sum(axis=1)
        denom += np.einsum("ci,i,ci->c", body_gradient, self.hull.inv, body_gradient) + alpha
        dl = -relaxation * (error + alpha * lagrange) / np.maximum(denom, 1e-14)
        lagrange += dl
        offsets = (dl[:, None] * w)[:, :, None] * gradients
        for axis in range(3):
            self.x[:, axis] += np.bincount(
                ids.ravel(), offsets[:, :, axis].ravel(), minlength=len(self.x)
            )
        self.hull.q += self.hull.inv * (body_gradient.T @ dl)
        self.sync_pins()

    def step(self, dt, water_force, rabbits):
        old = self.x.copy()
        old_q = self.hull.q.copy()
        self.before_x = old
        self.before_q = old_q
        self.hull.advance(dt, water_force, self.gravity)
        self.v[: self.free, 2] -= dt * self.gravity
        self.x[: self.free] += dt * self.v[: self.free]
        self.sync_pins()
        le = np.zeros(len(self.edges))
        lv = np.zeros(len(self.tets))
        for bunny in rabbits:
            bunny.predict(dt, self.gravity)
        for _ in range(self.iterations):
            diff = self.x[self.edges[:, 1]] - self.x[self.edges[:, 0]]
            length = np.linalg.norm(diff, axis=1)
            g = diff / np.maximum(1e-12, length[:, None])
            self.project(
                self.edges,
                np.stack((-g, g), axis=1),
                length - self.length,
                le,
                self.edge_alpha / dt**2,
                self.edge_relaxation,
            )
            p = self.x[self.tets]
            a, b, c = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
            gb, gc, gd = np.cross(b, c) / 6, np.cross(c, a) / 6, np.cross(a, b) / 6
            volume = np.einsum("ij,ij->i", a, gb)
            gradients = np.stack((-gb - gc - gd, gb, gc, gd), axis=1)
            self.project(
                self.tets,
                gradients,
                volume - self.volume,
                lv,
                self.volume_alpha / dt**2,
                self.volume_relaxation,
            )
            for bunny in rabbits:
                bunny.contact(self, dt)
            for i, bunny in enumerate(rabbits):
                for other in rabbits[:i]:
                    bunny.stack_contact(other)
        self.hull.v = (self.hull.q - old_q) / dt
        self.v = (self.x - old) / dt
        # Internal damping measured relative to the torso; transfer the lost
        # relative vertical momentum to the shared torso heave coordinate.
        skin = self.material[: self.free]
        anchor_speed = np.zeros((self.free, 3))
        anchor_speed[:, 2] = skin @ self.hull.v
        change = (1 - np.exp(-2.8 * dt)) * (self.v[: self.free] - anchor_speed)
        self.v[: self.free] -= change
        self.hull.v += self.hull.inv * (skin.T @ change[:, 2]) * self.mass / self.free
        for bunny in rabbits:
            bunny.finish(self, dt)
