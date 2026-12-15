"""Free six-degree-of-freedom toy dynamics and contact with a moving abdomen.

The stage cue supplies an initial state in animation units. This module knows
only force, state and nearby geometry. It has no arrival time or landing target.
"""

import numpy as np
from float_body import weights_for, slopes_for


LOBE_CENTERS = np.array(
    [
        [0.0, 0.06, -0.06],
        [0.0, -0.48, 0.58],
        [-0.37, 0.36, -0.19],
        [0.37, 0.36, -0.19],
        [0.0, -0.36, 1.20],
    ]
)
LOBE_RADII = np.array([0.93, 0.66, 0.67, 0.67, 0.34])


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def product(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array(
        [
            w * v - x * i - y * j - z * k,
            w * i + x * v + y * k - z * j,
            w * j - x * k + y * v + z * i,
            w * k + x * j - y * i + z * v,
        ]
    )


def with_rotation(q, theta):
    theta = np.asarray(theta)
    angle = np.linalg.norm(theta)
    if angle < 1e-12:
        return q
    dq = np.r_[np.cos(0.5 * angle), theta * (np.sin(0.5 * angle) / angle)]
    result = product(dq, q)
    return result / np.linalg.norm(result)


def scan_collision_sites(sole, r):
    # Actual lower-envelope samples carry the toy on its irregular scanned
    # sole. Additional hull probes cover a figure that tips onto its flank.
    sites = [*sole]
    for z, rx, ry, cy in (
        (-0.36, 0.99, 1.12, 0.02),
        (0.15, 1.02, 0.97, 0.05),
        (0.70, 0.59, 0.64, -0.28),
    ):
        for a in np.arange(8) * np.pi / 4:
            sites.append(r * np.array([rx * np.cos(a), cy + ry * np.sin(a), z]))
    sites.append(r * np.array([0.0, -0.15, 1.68]))
    return np.asarray(sites)


class TorsoSurface:
    """Topmost rigid render vertices binned in XY, for shoulders and flanks."""

    def __init__(self, path, dx=0.045):
        rows = []
        active = False
        with open(path, encoding="utf8") as file:
            for line in file:
                if line.startswith("o "):
                    active = line.strip() in ("o Body", "o Belly")
                elif active and line.startswith("v "):
                    x, h, y = map(float, line.split()[1:])
                    rows.append((x, h - 1.585, y))
        p = np.array(rows)
        self.base = np.array([-1.10, -1.71])
        self.dx = dx
        ij = np.rint((p[:, :2] - self.base) / dx).astype(int)
        h = np.full((80, 52), -2.0)
        np.maximum.at(h, (ij[:, 1], ij[:, 0]), p[:, 2])
        self.h = h

    def height(self, xy):
        u = (xy - self.base) / self.dx
        ij = np.clip(np.floor(u).astype(int), 0, [self.h.shape[1] - 2, self.h.shape[0] - 2])
        x, y = ij.T
        a, b = np.clip(u - ij, 0, 1).T
        h00, h10, h01, h11 = self.h[y, x], self.h[y, x + 1], self.h[y + 1, x], self.h[y + 1, x + 1]
        height = (1 - a) * (1 - b) * h00 + a * (1 - b) * h10 + (1 - a) * b * h01 + a * b * h11
        gx = ((1 - b) * (h10 - h00) + b * (h11 - h01)) / self.dx
        gy = ((1 - a) * (h01 - h00) + a * (h11 - h10)) / self.dx
        normal = np.column_stack((-gx, -gy, np.ones(len(x))))
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        valid = np.all(
            (u >= 0) & (u <= np.array([self.h.shape[1] - 1, self.h.shape[0] - 1])), axis=1
        ) & (height > -0.6)
        return np.where(valid, height, -3.0), normal


class FreeToy:
    def __init__(self, position, velocity, q, omega, mass, radius, sites, torso_surface, friction):
        self.p = np.array(position, dtype=float)
        self.v = np.array(velocity, dtype=float)
        self.q = np.array(q, dtype=float)
        self.omega = np.array(omega, dtype=float)
        self.w = 1 / mass
        self.radius = radius
        self.Iinv = np.diag(self.w / (radius**2 * np.array([0.74, 0.68, 0.61])))
        self.sites = sites
        self.torso_surface = torso_surface
        self.friction = friction
        self.lobes = radius * LOBE_CENTERS
        self.lobe_radii = radius * LOBE_RADII
        self.first_contact = None
        self.first_kind = None
        self.first_pos = None
        self.first_belly = None
        self.first_water = None
        self.last_support = None
        self.total_impulse = 0.0
        self.max_penetration = 0.0
        self.hit_belly = False
        self.clock = 0.0
        self.water_level = 0.0
        self.bottom = -1.4
        self.gravity_scale = 1.0

    def submerged_volume(self):
        height = np.clip(self.water_level - self.p[2] + self.radius, 0.0, 2 * self.radius)
        return np.pi * height**2 * (self.radius - height / 3)

    def predict(self, dt, gravity):
        gravity *= self.gravity_scale
        self.old_p = self.p.copy()
        self.old_q = self.q.copy()
        self.angular_correction = np.zeros(3)
        self.impulse = 0.0
        self.pair_impulse = 0.0
        self.last_dt = dt
        self.normal_load = 0.0
        self.last_support = None
        self.mean_normal = np.zeros(3)
        self.touched = set()
        self.bias_delta = np.zeros(3)
        # Exactly gravity for a free toy. Outside the character, submerged
        # volume and drag act only once it intersects the actual pond level.
        if self.p[2] - self.radius < self.water_level:
            submerged = np.clip((self.water_level - self.p[2] + self.radius) / (2 * self.radius), 0, 1)
            self.v *= np.exp(-2.8 * submerged * dt)
            self.omega *= np.exp(-2.0 * submerged * dt)
            self.v[2] += dt * gravity * self.fluid_density * self.submerged_volume() * self.w
            self.track("water")
        self.v[2] -= dt * gravity
        self.p += dt * self.v
        prior_rot = rotation(self.q)
        angular_momentum = prior_rot @ (np.diag(1 / np.diag(self.Iinv)) @ (prior_rot.T @ self.omega))
        self.q = with_rotation(self.q, self.omega * dt)
        next_rot = rotation(self.q)
        self.omega = next_rot @ (self.Iinv @ (next_rot.T @ angular_momentum))
        self.bound = False
        self.xy_ids = None

    def track(self, kind):
        if self.first_contact is None:
            self.first_contact = float(self.clock)
            self.first_kind = kind
            self.first_pos = self.p.copy()
        if kind == "belly":
            self.hit_belly = True
            if self.first_belly is None:
                self.first_belly = float(self.clock)
        if kind == "water" and self.first_water is None:
            self.first_water = float(self.clock)
        self.last_support = kind

    def locate(self, body, xy):
        triangles = body.x[body.faces]
        a = triangles[:, 0, :2]
        ab = triangles[:, 1, :2] - a
        ac = triangles[:, 2, :2] - a
        q = xy[:, None, :] - a[None, :, :]
        d = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        d = np.where(abs(d) > 1e-10, d, 1.0)
        u = (q[:, :, 0] * ac[:, 1] - q[:, :, 1] * ac[:, 0]) / d
        v = (ab[:, 0] * q[:, :, 1] - ab[:, 1] * q[:, :, 0]) / d
        least = np.minimum(np.minimum(u, v), 1 - u - v)
        i = np.argmax(least, axis=1)
        j = np.arange(len(xy))
        weights = np.column_stack((1 - u[j, i] - v[j, i], u[j, i], v[j, i]))
        return body.faces[i], weights, least[j, i] >= -1e-6

    def contact(self, body, dt):
        if (
            self.p[2] - 2 * self.radius > body.hull.q.max() + 0.75
            or abs(self.p[0]) > 1.22
            or abs(self.p[1]) > 1.89
        ):
            return
        rot = rotation(self.q)
        arm = self.sites @ rot.T
        pts = arm + self.p
        # Re-evaluate the projected material coordinates on the current mesh
        # every substep. The friction solve follows each site's own binding
        # for the handful of iterations within this same substep.
        if self.xy_ids is None:
            self.xy_ids, self.bary, self.soft = self.locate(body, pts[:, :2])
            self.prev_site = self.old_p + self.sites @ rotation(self.old_q).T
            self.ground_h, self.ground_n = self.torso_surface.height(pts[:, :2])
            self.ground_weights = weights_for(pts[:, :2])
            self.ground_n[:, :2] -= self.ground_n[:, 2, None] * slopes_for(pts[:, :2], body.hull.q)
            self.ground_n /= np.linalg.norm(self.ground_n, axis=1)[:, None]
        ids, bary, soft = self.xy_ids, self.bary, self.soft
        tris = body.x[ids]
        surf = np.einsum("ij,ijk->ik", bary, tris)
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1))[:, None]
        rigid = (~soft) & (self.ground_h > -0.60)
        surf[rigid, :2] = pts[rigid, :2]
        surf[rigid, 2] = self.ground_h[rigid] + self.ground_weights[rigid] @ body.hull.q
        normals[rigid] = self.ground_n[rigid]
        gap = ((pts - surf) * normals).sum(axis=1)
        ix = np.flatnonzero((gap < 0) & (soft | rigid))
        if not len(ix):
            return
        idx = ids[ix]
        b = bary[ix].copy()
        b[~soft[ix]] = 0.0
        n = normals[ix]
        r = arm[ix]
        # Choose the actually touching sites, not a preassigned landing patch.
        support = np.einsum("ij,ijk->ik", b, body.attachment[idx])
        support[~soft[ix]] = self.ground_weights[ix][~soft[ix]]
        support_inverse = np.einsum("ki,i,ki->k", support, body.hull.inv, support)
        inv_surface = (body.w[idx] * b * b).sum(axis=1)
        inertia = rot @ self.Iinv @ rot.T
        cross = np.cross(r, n)
        wn = (
            self.w
            + np.einsum("ij,ij->i", cross @ inertia, cross)
            + inv_surface
            + support_inverse * n[:, 2] ** 2
        )
        # Jacobi averaging controls the shared rigid DOFs across a broad sole.
        mag = -gap[ix] / np.maximum(wn, 1e-9) / max(1.0, len(ix) * 0.72)
        dnormal = n * mag[:, None]
        oldsurf = np.einsum("ij,ijk->ik", b, body.before_x[idx])
        current = np.einsum("ij,ijk->ik", b, body.x[idx])
        surface_shift = current - oldsurf
        surface_shift[:, 2] += (~soft[ix]) * (self.ground_weights[ix] @ (body.hull.q - body.before_q))
        rel = pts[ix] - self.prev_site[ix] - surface_shift
        tang = rel - (rel * n).sum(axis=1)[:, None] * n
        slip = np.linalg.norm(tang, axis=1)
        t = tang / np.maximum(slip, 1e-10)[:, None]
        rt = np.cross(r, t)
        wt = (
            self.w
            + np.einsum("ij,ij->i", rt @ inertia, rt)
            + inv_surface
            + support_inverse * t[:, 2] ** 2
        )
        friction = (
            -t
            * np.minimum(self.friction * mag, slip / np.maximum(wt, 1e-9) / max(1.0, len(ix) * 0.72))[
                :, None
            ]
        )
        dp = dnormal + friction
        self.p += self.w * dp.sum(axis=0)
        turn = inertia @ np.cross(r, dp).sum(axis=0)
        self.angular_correction += turn
        self.q = with_rotation(self.q, turn)
        for k in range(3):
            np.add.at(body.x, idx[:, k], -(body.w[idx[:, k]] * b[:, k])[:, None] * dp)
        body.hull.q -= body.hull.inv * (support.T @ dp[:, 2])
        body.sync_pins()
        scalar = float(mag.sum() / dt)
        self.normal_load += scalar
        self.mean_normal += (mag[:, None] * n).sum(axis=0) / dt
        if np.any(soft[ix]):
            self.impulse += float(mag[soft[ix]].sum() / dt)
            self.touched.update(idx[soft[ix]].ravel().tolist())
        self.track("belly" if np.any(soft[ix]) else "torso")

    def stack_contact(self, other):
        if np.dot(self.p - other.p, self.p - other.p) > (1.65 * (self.radius + other.radius)) ** 2:
            return
        ra, rb = rotation(self.q), rotation(other.q)
        ac = self.lobes @ ra.T
        bc = other.lobes @ rb.T
        diff = (self.p + ac)[:, None, :] - (other.p + bc)[None, :, :]
        length = np.linalg.norm(diff, axis=2)
        depths = self.lobe_radii[:, None] + other.lobe_radii[None, :] - length
        i, j = np.unravel_index(int(np.argmax(depths)), depths.shape)
        if depths[i, j] <= 0 or length[i, j] < 1e-9:
            return
        n = diff[i, j] / length[i, j]
        a = ac[i] - n * self.lobe_radii[i]
        b = bc[j] + n * other.lobe_radii[j]
        ia = ra @ self.Iinv @ ra.T
        ib = rb @ other.Iinv @ rb.T
        an, bn = np.cross(a, n), np.cross(b, n)
        dl = depths[i, j] / (self.w + other.w + an @ ia @ an + bn @ ib @ bn)
        rel = (
            (self.p - self.old_p)
            - (other.p - other.old_p)
            + (np.cross(self.omega, a) - np.cross(other.omega, b)) * self.last_dt
        )
        tang = rel - n * np.dot(rel, n)
        slip = np.linalg.norm(tang)
        t = tang / max(1e-10, slip)
        at, bt = np.cross(a, t), np.cross(b, t)
        friction = min(0.65 * dl, slip / (self.w + other.w + at @ ia @ at + bt @ ib @ bt))
        dp = dl * n - friction * t
        self.p += self.w * dp
        other.p -= other.w * dp
        aa = ia @ np.cross(a, dp)
        bb = -ib @ np.cross(b, dp)
        self.q = with_rotation(self.q, aa)
        other.q = with_rotation(other.q, bb)
        self.angular_correction += aa
        other.angular_correction += bb
        self.pair_impulse += dl / self.last_dt
        other.pair_impulse += dl / self.last_dt
        self.track("rabbit")
        other.track("rabbit")

    def finish(self, body, dt):
        # Resolve geometric drift along the actual contact normal. This split
        # correction does not add artificial rebound velocity. No in-plane
        # coordinate or resting height is assigned to a rigid toy.
        if self.xy_ids is not None and self.normal_load > 0:
            for _ in range(5):
                xyz = self.p + self.sites @ rotation(self.q).T
                ids, b, soft = self.locate(body, xyz[:, :2])
                tris = body.x[ids]
                h = np.einsum("ij,ij->i", b, tris[:, :, 2])
                h0, ns = self.torso_surface.height(xyz[:, :2])
                sites_w = weights_for(xyz[:, :2])
                height = np.where(soft, h, sites_w @ body.hull.q + h0)
                gap = height - xyz[:, 2]
                k = int(np.argmax(gap))
                if gap[k] < 2e-4:
                    break
                normal = (
                    np.cross(tris[k, 1] - tris[k, 0], tris[k, 2] - tris[k, 0])
                    if soft[k]
                    else ns[k].copy()
                )
                if not soft[k]:
                    normal[:2] -= normal[2] * slopes_for(xyz[k : k + 1, :2], body.hull.q)[0]
                normal /= max(1e-12, np.linalg.norm(normal))
                nz = max(0.1, normal[2])
                sw = sites_w[k]
                wbody = np.dot(sw * body.hull.inv, sw)
                dl = gap[k] * nz / (self.w + wbody * nz * nz)
                shift = self.w * dl * normal
                self.p += shift
                self.bias_delta += shift
                dq = -body.hull.inv * sw * dl * nz
                body.hull.q += dq
                body.x[:, 2] += body.material @ dq
            xyz = self.p + self.sites @ rotation(self.q).T
            ids, b, soft = self.locate(body, xyz[:, :2])
            h = np.einsum("ij,ij->i", b, body.x[ids, 2])
            h0, _ = self.torso_surface.height(xyz[:, :2])
            self.max_penetration = max(
                self.max_penetration,
                float(
                    np.maximum(
                        0.0, np.where(soft, h, weights_for(xyz[:, :2]) @ body.hull.q + h0) - xyz[:, 2]
                    ).max()
                ),
            )
        ground = self.bottom - np.min((self.sites @ rotation(self.q).T)[:, 2])
        floor_contact = self.p[2] < ground
        if floor_contact:
            self.p[2] = ground
            self.track("pond_floor")
        self.v = (self.p - self.old_p - self.bias_delta) / dt
        self.omega += self.angular_correction / dt
        if floor_contact:
            self.v[:2] *= np.exp(-6.0 * dt)
            self.omega *= np.exp(-5.0 * dt)
        if self.normal_load > 0:
            n = self.mean_normal / max(np.linalg.norm(self.mean_normal), 1e-10)
            sw = weights_for(self.p[None, :2])[0]
            relative = self.v - [0.0, 0.0, sw @ body.hull.v]
            vn = np.dot(relative, n)
            t = relative - vn * n
            normal_j = -np.sign(vn) * min(
                0.80 * self.normal_load,
                abs(vn) * (1 - np.exp(-48 * dt)) / (self.w + np.dot(sw * body.hull.inv, sw) * n[2] ** 2),
            )
            # A compressed viscoelastic sole transfers drag to its support.
            # Bound tangential dissipation by the measured normal impulse.
            length = np.linalg.norm(t)
            jt = min(self.friction * self.normal_load, length * (1 - np.exp(-84 * dt)) / self.w)
            impulse = n * normal_j - t * (jt / max(1e-12, length))
            self.v += self.w * impulse
            body.hull.v -= body.hull.inv * sw * impulse[2]
            if self.touched:
                vs = np.array([i for i in self.touched if i < body.free], dtype=int)
                if len(vs):
                    relative = body.v[vs].copy()
                    relative[:, 2] -= body.material[vs] @ body.hull.v
                    delta = relative * (1 - np.exp(-50 * dt))
                    body.v[vs] -= delta
                    body.hull.v += (
                        body.hull.inv * (body.material[vs].T @ delta[:, 2]) * body.mass / body.free
                    )
        # Rolling resistance only acts while contact transfers actual load.
        # This dissipative torque is proportional to accumulated normal impulse.
        self.omega *= np.exp(-7.0 * self.w * self.normal_load)
        self.total_impulse += self.impulse
