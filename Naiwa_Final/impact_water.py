"""A particle/MAC FLIP free-surface patch driven by the cached water entry.

The pond supplies the outer water levels. The floating body's fifteen nodal
heights and speeds drive its submerged surface. Near-field pressure stays
local, and returning markers seed the pond's detail waves. Reconstructed
surfaces use Blender world coordinates.
"""

import argparse
import hashlib
import json
import time as clock
from pathlib import Path

import numpy as np
import taichi as ti

from impact_mesh import surface_mesh, sample_height, crest_skin


@ti.data_oriented
class LocalWater:
    def __init__(self, dx, node_xy, seed=29):
        self.dx = dx
        self.shape = tuple(np.ceil(np.array([3.75, 4.45, 2.65]) / dx).astype(int))
        self.lo = np.array(
            [-0.5 * self.shape[0] * dx, -0.5 * self.shape[1] * dx, -0.76]
        )
        nx, ny, nz = self.shape
        self.dx_origin = ti.Vector(self.lo.tolist())
        self.size = ti.Vector([int(nx), int(ny), int(nz)])
        self.cell = ti.field(ti.i32, shape=self.shape)  # 0 air, 1 water, 2 hull, 3 wall
        self.vel = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.old = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.weight = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.div = ti.field(ti.f32, shape=self.shape)
        self.pressure = ti.field(ti.f32, shape=self.shape)
        self.scratch = ti.field(ti.f32, shape=self.shape)
        self.boundary = ti.Vector.field(2, ti.f32, shape=(nx, ny))
        self.hull_enable = ti.field(ti.i32, shape=())
        xs, ys = np.unique(node_xy[:, 0]), np.unique(node_xy[:, 1])
        self.hcols, self.hrows = len(xs), len(ys)
        regular = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        if self.hcols < 2 or self.hrows < 2 or not np.allclose(regular, node_xy):
            raise ValueError(
                "The submerged body requires a regular row-major XY node grid"
            )
        self.hstart = ti.Vector([float(xs[0]), float(ys[0])])
        self.hstep = ti.Vector([float(xs[1] - xs[0]), float(ys[1] - ys[0])])
        self.node = ti.Vector.field(2, ti.f32, shape=len(node_xy))
        self.spacing = dx / 1.78
        # End exactly one half-spacing below zero for a repeatable free surface.
        coords = [
            np.arange(
                self.lo[d] + 1.32 * dx,
                self.lo[d] + (self.shape[d] - 1.15) * dx,
                self.spacing,
            )
            for d in (0, 1)
        ]
        coords.append(
            -np.arange(0.5 * self.spacing, 0.76 - 1.15 * dx, self.spacing)[::-1]
        )
        lattice = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1).reshape(-1, 3)
        rng = np.random.default_rng(seed)
        lattice += rng.uniform(-0.11, 0.11, lattice.shape) * self.spacing
        self.n = len(lattice)
        self.p = ti.Vector.field(3, ti.f32, shape=self.n)
        self.v = ti.Vector.field(3, ti.f32, shape=self.n)
        self.z_rest = ti.field(ti.f32, shape=self.n)
        self.p.from_numpy(lattice.astype(np.float32))
        self.z_rest.from_numpy(lattice[:, 2].astype(np.float32))
        self.x = self.lo[0] + (np.arange(nx) + 0.5) * dx
        self.y = self.lo[1] + (np.arange(ny) + 0.5) * dx

    @ti.func
    def inside(self, I):
        return (I >= 0).all() and (I < self.size).all()

    @ti.func
    def kind(self, I):
        result = 3
        if self.inside(I):
            result = self.cell[I]
        return result

    @ti.func
    def hull_motion(self, x):
        raw = (ti.Vector([x[0], x[1]]) - self.hstart) / self.hstep
        uv = ti.min(ti.max(raw, 0.0), ti.Vector([self.hcols - 1.0, self.hrows - 1.0]))
        ij = ti.min(
            ti.cast(ti.floor(uv), ti.i32), ti.Vector([self.hcols - 2, self.hrows - 2])
        )
        u, v = uv[0] - ij[0], uv[1] - ij[1]
        idx = ij[0] + ij[1] * self.hcols
        a = self.node[idx]
        b = self.node[idx + 1]
        c = self.node[idx + self.hcols]
        d = self.node[idx + self.hcols + 1]
        value = (1.0 - v) * ((1.0 - u) * a + u * b) + v * ((1.0 - u) * c + u * d)
        gx = ((1.0 - v) * (b[0] - a[0]) + v * (d[0] - c[0])) / self.hstep[0]
        gy = ((1.0 - u) * (c[0] - a[0]) + u * (d[0] - b[0])) / self.hstep[1]
        if raw[0] < 0.0 or raw[0] > self.hcols - 1.0:
            gx = 0.0
        if raw[1] < 0.0 or raw[1] > self.hrows - 1.0:
            gy = 0.0
        return value, ti.Vector([gx, gy])

    @ti.func
    def hull(self, x):
        # Same projected lower and upper profiles as the shallow-water
        # displaced columns, translated locally by the fifteen moving nodes.
        movement, grad = self.hull_motion(x)
        lateral = ti.Vector([x[0] / (0.76 * 0.76), x[1] / (1.10 * 1.10)])
        r2 = lateral.dot(ti.Vector([x[0], x[1]]))
        lower = movement[0] - 0.49 + 0.29 * r2
        upper = movement[0] + 0.45 - 0.07 * r2
        bottom_grad = grad + 0.58 * lateral
        top_grad = grad - 0.14 * lateral
        n = ti.Vector([bottom_grad[0], bottom_grad[1], -1.0]).normalized()
        dist = (lower - x[2]) * (-n[2])
        ntop = ti.Vector([-top_grad[0], -top_grad[1], 1.0]).normalized()
        dtop = (x[2] - upper) * ntop[2]
        if dtop > dist:
            dist = dtop
            n = ntop
        dr = (r2 - 1.0) / (2.0 * ti.max(lateral.norm(), 0.001))
        if dr > dist:
            dist = dr
            n = ti.Vector([lateral[0], lateral[1], 0.0]).normalized()
        return dist, n, movement[1]

    @ti.func
    def face_offset(self, axis: ti.template()):
        shift = ti.Vector([0.5, 0.5, 0.5])
        shift[axis] = 0.0
        return shift

    @ti.kernel
    def reset_grid(self):
        for I in ti.grouped(self.cell):
            self.cell[I] = 0
            self.vel[I] = ti.Vector.zero(ti.f32, 3)
            self.weight[I] = ti.Vector.zero(ti.f32, 3)

    @ti.kernel
    def transfer_to_grid(self):
        for p in self.p:
            q = (self.p[p] - self.dx_origin) / self.dx
            cell = ti.cast(ti.floor(q), ti.i32)
            if self.inside(cell):
                self.cell[cell] = 1
            for d in ti.static(range(3)):
                g = q - self.face_offset(d)
                base = ti.cast(ti.floor(g), ti.i32)
                f = g - base
                for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
                    bit = ti.Vector([i, j, k])
                    I = base + bit
                    if self.inside(I):
                        w = (
                            (1 - f[0] if i == 0 else f[0])
                            * (1 - f[1] if j == 0 else f[1])
                            * (1 - f[2] if k == 0 else f[2])
                        )
                        ti.atomic_add(self.weight[I][d], w)
                        ti.atomic_add(self.vel[I][d], w * self.v[p][d])

    @ti.kernel
    def classify(self):
        for I in ti.grouped(self.cell):
            center = self.dx_origin + (I + 0.5) * self.dx
            if self.hull_enable[None]:
                dist, n, vz = self.hull(center)
                if dist < 0.0:
                    self.cell[I] = 2
            if (
                I[0] < 1
                or I[1] < 1
                or I[2] < 1
                or I[0] >= self.size[0] - 1
                or I[1] >= self.size[1] - 1
            ):
                self.cell[I] = 3

    @ti.kernel
    def grid_forces(self, dt: ti.f32, gravity: ti.f32):
        for I in ti.grouped(self.cell):
            for d in ti.static(range(3)):
                v = self.vel[I][d] / ti.max(1.0e-9, self.weight[I][d])
                self.old[I][d] = v
                left = self.kind(I - ti.Vector.unit(3, d))
                right = self.cell[I]
                if d == 2 and (left == 1 or right == 1):
                    v -= gravity * dt
                if left >= 2 or right >= 2:
                    v = 0.0
                    if d == 2 and (left == 2 or right == 2):
                        mv, grad = self.hull_motion(
                            self.dx_origin + (I + self.face_offset(d)) * self.dx
                        )
                        v = mv[1]
                self.vel[I][d] = v

    @ti.kernel
    def divergence(self):
        for I in ti.grouped(self.cell):
            self.div[I] = 0.0
            if self.cell[I] == 1:
                for d in ti.static(range(3)):
                    J = I + ti.Vector.unit(3, d)
                    if self.inside(J):
                        self.div[I] += self.vel[J][d] - self.vel[I][d]

    @ti.kernel
    def jacobi(self, src: ti.template(), dst: ti.template()):
        for I in ti.grouped(self.cell):
            value = 0.0
            if self.cell[I] == 1:
                diag = 0.0
                total = 0.0
                for d in ti.static(range(3)):
                    for sign in ti.static((-1, 1)):
                        J = I + sign * ti.Vector.unit(3, d)
                        kind = self.kind(J)
                        if kind < 2:
                            diag += 1.0
                            if kind == 1:
                                total += src[J]
                value = (total - self.div[I]) / ti.max(1.0, diag)
            dst[I] = value

    @ti.kernel
    def project(self, p: ti.template()):
        for I in ti.grouped(self.cell):
            for d in ti.static(range(3)):
                J = I - ti.Vector.unit(3, d)
                left = self.kind(J)
                right = self.cell[I]
                if left < 2 and right < 2 and (left == 1 or right == 1):
                    self.vel[I][d] -= p[I] - p[J]

    @ti.kernel
    def advect(self, dt: ti.f32):
        for p in self.p:
            x = self.p[p]
            q = (x - self.dx_origin) / self.dx
            pic = ti.Vector.zero(ti.f32, 3)
            change = ti.Vector.zero(ti.f32, 3)
            for d in ti.static(range(3)):
                g = q - self.face_offset(d)
                base = ti.cast(ti.floor(g), ti.i32)
                f = g - base
                total = 0.0
                for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
                    I = base + ti.Vector([i, j, k])
                    if self.inside(I) and self.weight[I][d] > 0.0001:
                        w = (
                            (1 - f[0] if i == 0 else f[0])
                            * (1 - f[1] if j == 0 else f[1])
                            * (1 - f[2] if k == 0 else f[2])
                        )
                        total += w
                        pic[d] += w * self.vel[I][d]
                        change[d] += w * (self.vel[I][d] - self.old[I][d])
                pic[d] /= ti.max(total, 1.0e-8)
                change[d] /= ti.max(total, 1.0e-8)
            v = 0.94 * (self.v[p] + change) + 0.06 * pic
            # The outer annulus is driven towards the main pond's local level.
            cells = ti.cast(q, ti.i32)
            freq = ti.max(
                0.0,
                1.0
                - ti.min(
                    ti.min(q[0] - 1.0, self.size[0] - 1.0 - q[0]),
                    ti.min(q[1] - 1.0, self.size[1] - 1.0 - q[1]),
                )
                / 4.0,
            )
            if freq > 0.0 and self.inside(cells):
                b = self.boundary[cells[0], cells[1]]
                guide = ti.Vector(
                    [0.0, 0.0, b[1] + 5.0 * (self.z_rest[p] + b[0] - x[2])]
                )
                v += (guide - v) * ti.min(1.0, dt * 12.0 * freq * freq)
            x += dt * v
            if self.hull_enable[None]:
                for _ in ti.static(range(2)):
                    dist, n, vz = self.hull(x)
                    if dist < 0.0:
                        x -= dist * n
                        v -= ti.min(0.0, (v - ti.Vector([0.0, 0.0, vz])).dot(n)) * n
            for d in ti.static(range(3)):
                floor = self.dx_origin[d] + 1.05 * self.dx
                ceil = self.dx_origin[d] + (self.size[d] - 1.05) * self.dx
                if x[d] < floor:
                    x[d] = floor
                    v[d] = ti.max(0.0, v[d])
                if x[d] > ceil:
                    x[d] = ceil
                    v[d] = ti.min(0.0, v[d])
            self.p[p] = x
            self.v[p] = v

    def step(self, dt, nodes, speeds, g, iterations, with_body):
        self.node.from_numpy(np.stack((nodes, speeds), axis=-1).astype(np.float32))
        self.hull_enable[None] = int(with_body)
        self.advance(dt, g, iterations)

    def advance(self, dt, g, iterations):
        """Advance resident particle and MAC-grid fields with current boundary data."""
        self.reset_grid()
        self.transfer_to_grid()
        self.classify()
        self.grid_forces(dt, g)
        self.divergence()
        a, b = self.pressure, self.scratch
        for _ in range(iterations):
            self.jacobi(a, b)
            a, b = b, a
        self.project(a)
        self.advect(dt)


def driving_data(source, seconds):
    with np.load(source) as cache:
        n = np.searchsorted(cache["time"], seconds, side="right")
        body = cache["torso_z"][:n]
        if "body_node_z" in cache and "body_node_xy" in cache:
            nodes = cache["body_node_z"][:n]
            xy = cache["body_node_xy"]
        else:
            xy = np.stack(
                np.meshgrid([-0.54, 0.0, 0.54], [-0.82, -0.41, 0.0, 0.41, 0.82]),
                axis=-1,
            ).reshape(-1, 2)
            nodes = np.broadcast_to(body[:, None], (n, len(xy))).copy()
        return (
            cache["time"][:n],
            body,
            cache["water_x"],
            cache["water_y"],
            cache["water_z"][:n],
            xy,
            nodes,
            np.asarray(
                cache["gravity"] if "gravity" in cache else 6.0, dtype=np.float64
            ),
        )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def driving_digest(inputs):
    digest = hashlib.sha256()
    for arr in inputs:
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def detached_markers(particles, rel, spacing, origin):
    """Find elevated droplets separated from the continuous wet voxel component."""
    high = rel > 2.0 * spacing
    selected = np.flatnonzero(rel > -0.8 * spacing)
    result = np.zeros(len(particles), bool)
    if not high.any() or not len(selected):
        return result
    vox = np.floor((particles[selected] - origin) / (1.13 * spacing)).astype(np.int32)
    lower = vox.min(axis=0) - 1
    vox -= lower
    shape = tuple((vox.max(axis=0) + 2).tolist())
    occupied = np.zeros(shape, dtype=bool)
    occupied[tuple(vox.T)] = True
    connected = np.zeros_like(occupied)
    seeds = vox[rel[selected] < 1.1 * spacing]
    connected[tuple(seeds.T)] = True
    for _ in range(sum(shape)):
        grown = connected.copy()
        for d in range(3):
            low, hi = [slice(None)] * 3, [slice(None)] * 3
            low[d], hi[d] = slice(None, -1), slice(1, None)
            previous = grown.copy()
            grown[tuple(low)] |= previous[tuple(hi)]
            grown[tuple(hi)] |= previous[tuple(low)]
        grown &= occupied
        if np.array_equal(grown, connected):
            break
        connected = grown
    result[selected] = ~connected[tuple(vox.T)]
    return result & high


def verify_meshes(output, manifest):
    """Check each native triangle file and the frame-to-surface handoff."""
    last = -np.inf
    total = 0
    largest_blend = 0.0
    for row in manifest["frames"]:
        with np.load(output / row["file"]) as data:
            v, f, b = data["vertices"], data["faces"], data["blend"]
        if (
            v.shape != (row["vertices"], 3)
            or f.shape != (row["triangles"], 3)
            or b.shape != (len(v),)
            or not np.isfinite(v).all()
            or not np.isfinite(b).all()
            or not (0 <= f.min() <= f.max() < len(v))
            or b.min() < 0
            or b.max() > 1
            or row["time"] <= last
        ):
            raise ValueError(f"Invalid near-field mesh {row['file']}")
        if np.max((v[:, 0] / 1.29) ** 2 + (v[:, 1] / 1.64) ** 2) > 1.34:
            raise ValueError(f"Rectangular patch boundary visible in {row['file']}")
        last = row["time"]
        total += len(f)
        largest_blend = max(largest_blend, float(b.max()))
    with np.load(output / "drop_impacts.npz") as data:
        events = data["events"]
    if (
        events.shape != (manifest["returned_markers"], 5)
        or not np.isfinite(events).all()
        or (
            len(events)
            and (np.min(events[:, 3:]) <= 0 or (np.diff(events[:, 0]) < 0).any())
        )
    ):
        raise ValueError("Invalid returning water markers")
    if total != manifest["exported_faces"]:
        raise ValueError("Triangle count differs from manifest")
    return dict(
        valid_frames=len(manifest["frames"]),
        triangles=total,
        maximum_optical_blend=largest_blend,
        finite_time_ordered_impacts=len(events),
    )


def bake(
    source,
    output,
    *,
    dx=0.055,
    seconds=2.10,
    arch="cuda",
    with_body=True,
    measure_only=False,
):
    ti.init(
        arch={"cuda": ti.cuda, "cpu": ti.cpu, "vulkan": ti.vulkan}[arch],
        default_fp=ti.f32,
        offline_cache=False,
        enable_fallback=False,
        offline_cache_file_path=str(Path(__file__).resolve().parent / ".taichi-cache"),
        log_level=ti.WARN,
    )
    output.mkdir(parents=True, exist_ok=True)
    inputs = driving_data(source, seconds)
    times, body, axis, water_y, levels, node_xy, nodes, gravity = inputs
    gravity = float(np.asarray(gravity).reshape(()))
    sim = LocalWater(dx, node_xy)
    xx, yy = np.meshgrid(sim.x, sim.y, indexing="ij")
    main = np.asarray(
        [sample_height(xx, yy, axis, water_y, s) for s in levels], dtype=np.float32
    )
    frames = []
    started = clock.monotonic()
    max_z = -np.inf
    max_speed = 0.0
    output_faces = 0
    airborne = np.zeros(sim.n, dtype=bool)
    events = []
    previous = None
    last_rel = None
    pressure_trials = []
    entry = None
    heights = []
    for f, t in enumerate(times):
        if f:
            length = t - times[f - 1]
            sub = max(1, int(np.ceil(length * 144 - 1.0e-7)))
            dt = length / sub
            rate = (main[f] - main[f - 1]) / length
            speeds = (nodes[f] - nodes[f - 1]) / length
            for k in range(1, sub + 1):
                mix = k / sub
                sim.boundary.from_numpy(
                    np.stack((main[f - 1] + mix * length * rate, rate), axis=-1).astype(
                        np.float32
                    )
                )
                sim.step(
                    dt,
                    nodes[f - 1] + mix * (nodes[f] - nodes[f - 1]),
                    speeds,
                    gravity,
                    32,
                    with_body,
                )
            if 0.58 < t < 1.17 and f % 3 == 0:
                wet = sim.cell.to_numpy() == 1
                before = sim.div.to_numpy()[wet]
                sim.divergence()
                after = sim.div.to_numpy()[wet]
                pressure_trials.append(
                    [
                        float(t),
                        float(np.sqrt((before**2).mean())),
                        float(np.sqrt((after**2).mean())),
                    ]
                )
        particles = sim.p.to_numpy()
        if not np.isfinite(particles).all():
            raise ValueError("Nonfinite local fluid state")
        rel = particles[:, 2] - sample_height(
            particles[:, 0], particles[:, 1], axis, water_y, levels[f]
        )
        if previous is not None:
            crossed = airborne & (last_rel > 0.0) & (rel <= 0.0)
            if crossed.any():
                frac = last_rel[crossed] / (last_rel[crossed] - rel[crossed])
                xy = previous[crossed, :2] + frac[:, None] * (
                    particles[crossed, :2] - previous[crossed, :2]
                )
                speed = (last_rel[crossed] - rel[crossed]) / (t - times[f - 1])
                radius = sim.spacing * (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
                events.extend([[f, x, y, radius, s] for (x, y), s in zip(xy, speed)])
            airborne[rel <= 0.0] = False
        airborne |= detached_markers(particles, rel, sim.spacing, sim.lo)
        previous, last_rel = particles, rel
        max_z = max(max_z, float(particles[:, 2].max()))
        interior = (abs(particles[:, 0]) < 1.35) & (abs(particles[:, 1]) < 1.60)
        heights.append(float(particles[interior, 2].max()))
        max_speed = max(
            max_speed, float(np.linalg.norm(sim.v.to_numpy(), axis=1).max())
        )
        if entry is None and body[f] - 0.49 < 0.03:
            entry = t
        fade = min(
            1.0,
            max(0.0, (times[-1] - t) / 0.27),
            max(0.0, (t - (entry if entry is not None else t)) / 0.12),
        )
        verts, faces = (
            surface_mesh(
                particles,
                sim.spacing,
                sim.lo,
                np.asarray(sim.shape) * dx,
                axis,
                water_y,
                levels[f],
                fade,
            )
            if fade > 0 and not measure_only
            else ([], [])
        )
        verts, faces, blend = crest_skin(verts, faces, axis, water_y, levels[f])
        if len(faces):
            name = f"F{f:04d}.npz"
            np.savez_compressed(output / name, vertices=verts, faces=faces, blend=blend)
            if verts[:, 2].max() > particles[:, 2].max() + 1.5 * sim.spacing:
                raise ValueError(
                    "Reconstructed surface exceeded the markers' density support"
                )
            frames.append(
                dict(
                    index=f,
                    time=float(t),
                    file=name,
                    vertices=len(verts),
                    triangles=len(faces),
                    highest_marker=float(particles[:, 2].max()),
                )
            )
            output_faces += len(faces)
        if f % 8 == 0:
            print(
                f"{f + 1}/{len(times)}  highest marker {particles[:, 2].max():.3f}  faces {len(faces)}",
                flush=True,
            )
    if measure_only:
        return dict(n=sim.n, heights=heights, highest_marker=max_z, returns=len(events))
    event_data = np.asarray(events, dtype=np.float32).reshape(-1, 5)
    np.savez_compressed(output / "drop_impacts.npz", events=event_data)
    manifest = dict(
        method="3D PIC/FLIP with staggered MAC pressure projection and particle density reconstruction",
        boundary="One-way deformed submerged body columns and water levels from main cache. Smooth height/optical blend at crest rim.",
        body_nodes=len(node_xy),
        peak_local_body_difference=float(np.max(np.ptp(nodes, axis=1))),
        coordinates="Blender world XYZ; Z up",
        blend="Vertex scalar: transparent (0) to pond material (1)",
        frames=frames,
        first_frame=float(times[0]),
        last_frame=float(times[-1]),
        grid=list(map(int, sim.shape)),
        cell_size=dx,
        particles=sim.n,
        pressure_iterations=32,
        gravity=gravity,
        runtime={
            "version": ".".join(map(str, ti.__version__)),
            "arch": ti.lang.impl.current_cfg().arch.name,
        },
        highest_marker=max_z,
        maximum_marker_speed=max_speed,
        exported_faces=output_faces,
        with_body=with_body,
        returned_markers=len(events),
        source_cache_sha256=file_digest(source),
        driving_inputs_sha256=driving_digest(inputs),
        peak_central_height=max(heights),
        divergence_rms_before_after=pressure_trials,
        wall_seconds=round(clock.monotonic() - started, 2),
    )
    manifest["mesh_checks"] = verify_meshes(output, manifest)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    return manifest, heights


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=here / "results/scene.npz")
    p.add_argument("--output", type=Path, default=here / "results/impact_water")
    p.add_argument("--dx", type=float, default=0.055)
    p.add_argument("--seconds", type=float, default=2.10)
    p.add_argument("--arch", choices=("cuda", "cpu", "vulkan"), default="cuda")
    p.add_argument("--no-body", action="store_true")
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also solve without the hull, keeping the same boundary data",
    )
    p.add_argument(
        "--rebind-source",
        action="store_true",
        help="Update an archive hash after verifying identical driving arrays",
    )
    a = p.parse_args()
    target = a.output / "manifest.json"
    if a.rebind_source:
        manifest = json.loads(target.read_text(encoding="utf8"))
        inputs = driving_data(a.cache, manifest["last_frame"] + 1.0e-7)
        if driving_digest(inputs) != manifest["driving_inputs_sha256"]:
            raise ValueError(
                "The near-field driving data changed; regenerate the patch."
            )
        manifest["source_cache_sha256"] = file_digest(a.cache)
        manifest["mesh_checks"] = verify_meshes(a.output, manifest)
        target.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    else:
        manifest, heights = bake(
            a.cache,
            a.output,
            dx=a.dx,
            seconds=a.seconds,
            arch=a.arch,
            with_body=not a.no_body,
        )
        if a.compare:
            control = bake(
                a.cache,
                a.output,
                dx=a.dx,
                seconds=a.seconds,
                arch=a.arch,
                with_body=False,
                measure_only=True,
            )
            manifest["control"] = dict(
                description="Same boundary levels, gravity, particles and steps, with the hull removed.",
                central_peak_with_body=max(heights),
                central_peak_without_body=max(control["heights"]),
                max_paired_central_height_difference=float(
                    np.max(np.asarray(heights) - control["heights"])
                ),
                returns_without_body=control["returns"],
            )
            target.write_text(json.dumps(manifest, indent=2), encoding="utf8")
