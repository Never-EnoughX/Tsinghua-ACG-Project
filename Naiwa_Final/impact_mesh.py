"""NumPy particle-density reconstruction and trimming against the main pond."""

import numpy as np


def sample_height(x, y, axis_x, axis_y, eta):
    gx = np.clip((x - axis_x[0]) / (axis_x[1] - axis_x[0]), 0, len(axis_x) - 1.0001)
    gy = np.clip((y - axis_y[0]) / (axis_y[1] - axis_y[0]), 0, len(axis_y) - 1.0001)
    i, j = gx.astype(int), gy.astype(int)
    u, v = gx - i, gy - j
    return (1 - v) * ((1 - u) * eta[j, i] + u * eta[j, i + 1]) + v * (
        (1 - u) * eta[j + 1, i] + u * eta[j + 1, i + 1]
    )


def _density(points, origin, step, shape):
    pos = (points - origin) / step
    base = np.floor(pos).astype(np.int32)
    frac = pos - base
    grid = np.zeros(np.prod(shape), dtype=np.float32)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                idx = base + [i, j, k]
                inside = ((idx >= 0) & (idx < shape)).all(axis=1)
                indices = idx[inside] @ np.array([shape[1] * shape[2], shape[2], 1])
                factors = np.where(
                    np.array([i, j, k]), frac[inside], 1.0 - frac[inside]
                )
                grid += np.bincount(
                    indices, weights=factors.prod(axis=1), minlength=len(grid)
                )
    grid = grid.reshape(shape)
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        buffered = np.pad(grid, pad, mode="constant")
        lower = [slice(None)] * 3
        upper = lower.copy()
        lower[axis] = slice(None, -2)
        upper[axis] = slice(2, None)
        grid = (
            0.18 * buffered[tuple(lower)] + 0.64 * grid + 0.18 * buffered[tuple(upper)]
        )
    return grid


def _march(grid, threshold, origin, step):
    # Consistent six-tetrahedra splits give matching diagonals in adjacent cells.
    bits = grid > threshold
    offsets = np.array(
        [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ]
    )
    shape = np.array(grid.shape)
    samples = [
        bits[tuple(slice(v, shape[d] - 1 + v) for d, v in enumerate(o))]
        for o in offsets
    ]
    mixed = np.logical_or.reduce(samples) & ~np.logical_and.reduce(samples)
    cells = np.argwhere(mixed)
    if not len(cells):
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    ids = cells @ stride
    cube = ids[:, None] + offsets @ stride
    flat = grid.ravel()
    pieces = []
    for vertices in (
        (0, 5, 1, 6),
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
    ):
        tet = cube[:, vertices]
        active = flat[tet] > threshold
        code = active @ np.array([1, 2, 4, 8])
        for pattern in np.unique(code):
            if pattern == 0 or pattern == 15:
                continue
            inside = [i for i in range(4) if pattern & (1 << i)]
            outside = [i for i in range(4) if not pattern & (1 << i)]
            if len(inside) == 3:
                rings = [[(i, outside[0]) for i in inside]]
            elif len(inside) == 1:
                rings = [[(inside[0], j) for j in outside]]
            else:
                a, b = inside
                c, d = outside
                rings = [[(a, c), (a, d), (b, d)], [(a, c), (b, d), (b, c)]]
            for ring in rings:
                idx = tet[code == pattern]
                edges = np.stack([idx[:, [a, b]] for a, b in ring], axis=1)
                xyz = offsets[list(vertices)]
                mid = np.array([(xyz[a] + xyz[b]) * 0.5 for a, b in ring])
                outward = xyz[outside].mean(axis=0) - xyz[inside].mean(axis=0)
                if np.cross(mid[1] - mid[0], mid[2] - mid[0]) @ outward < 0:
                    edges = edges[:, [0, 2, 1]]
                pieces.append(edges)
    if not pieces:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    edges = np.concatenate(pieces).reshape(-1, 2)
    edges.sort(axis=1)
    key = edges[:, 0].astype(np.int64) * flat.size + edges[:, 1]
    unique, inverse = np.unique(key, return_inverse=True)
    left, right = unique // flat.size, unique % flat.size
    frac = ((threshold - flat[left]) / (flat[right] - flat[left]))[:, None]
    v0 = np.array(np.unravel_index(left, shape)).T
    v1 = np.array(np.unravel_index(right, shape)).T
    return origin + step * (v0 + frac * (v1 - v0)), inverse.reshape(-1, 3)


def _taubin(vertices, faces):
    """Remove small tetrahedral facets without moving the fluid markers."""
    if not len(faces):
        return vertices
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    tail, head = np.concatenate((edges, edges[:, ::-1])).T
    count = np.maximum(np.bincount(tail, minlength=len(vertices)), 1.0)
    smoothed = vertices.copy()
    for factor in (0.43, -0.45, 0.43, -0.45, 0.43, -0.45):
        mean = np.stack(
            [
                np.bincount(tail, weights=smoothed[head, d], minlength=len(smoothed))
                / count
                for d in range(3)
            ],
            axis=1,
        )
        smoothed += factor * (mean - smoothed)
    return smoothed


def surface_mesh(particles, spacing, origin, extent, axis_x, axis_y, far, fade):
    step = spacing * 1.14
    # The lower fluid and the box walls stay below the delivered water surface.
    base = np.array([origin[0], origin[1], -0.20])
    high = max(0.21, float(particles[:, 2].max()) + 0.10)
    shape = (
        np.ceil([extent[0] / step, extent[1] / step, (high + 0.20) / step]).astype(int)
        + 2
    )
    seed = particles[particles[:, 2] > base[2] - step]
    density = _density(seed, base, step, shape)
    verts, faces = _march(density, 0.34 * (step / spacing) ** 3, base, step)
    if not len(faces):
        return verts.astype(np.float32), faces.astype(np.int32)
    verts = _taubin(verts, faces)
    x, y, z = verts.T
    plane = sample_height(x, y, axis_x, axis_y, far)
    # Bring the outer margin continuously to the main pond. Submerged facets
    # and undisturbed density noise never become a second coplanar surface.
    margin = np.minimum(0.5 * extent[0] - abs(x), 0.5 * extent[1] - abs(y))
    weight = np.clip((margin - 0.20) / 0.36, 0.0, 1.0) * fade
    relief = (z - plane) * weight
    verts[:, 2] = plane + relief - 0.009
    faces = faces[
        (relief[faces].max(axis=1) > 0.030) & (relief[faces].min(axis=1) > -0.075)
    ]
    if not len(faces):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)
    # Put the very lowest rim just below the primary mesh to hide its cut edge.
    lo = relief < 0.030
    verts[lo, 2] -= np.clip((0.030 - relief[lo]) / 0.024, 0.0, 1.0) * 0.035
    ids, index = np.unique(faces, return_inverse=True)
    return verts[ids].astype(np.float32), index.reshape(-1, 3).astype(np.int32)


def crest_skin(verts, faces, axis_x, axis_y, far):
    """Keep elevated crowns and detached water only; join the pond optically."""
    if not len(faces):
        return (
            np.empty((0, 3), np.float32),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float32),
        )
    verts = np.asarray(verts).copy()
    x, y, z = verts.T.copy()
    eta = sample_height(x, y, axis_x, axis_y, far)
    ring = np.sqrt((x / 1.29) ** 2 + (y / 1.64) ** 2)
    footprint = np.clip((1.11 - ring) / 0.38, 0.0, 1.0)
    footprint = footprint**2 * (3.0 - 2.0 * footprint)
    advantage = np.minimum(z - eta - 0.021, z - 0.085)
    strength = np.clip(advantage / 0.091, 0.0, 1.0)
    strength = strength**2 * (3.0 - 2.0 * strength)
    weight = footprint * strength
    dz = np.maximum(z - eta, 0.0) * weight
    # Tiny relief belongs to the far field. Smoothly cross the base before
    # removing its faces, so an oblique view cannot reveal a clipped wall.
    verts[:, 2] = eta - 0.009 + dz
    keep = (dz[faces].max(axis=1) > 0.007) & (weight[faces].max(axis=1) > 0.025)
    reduced = faces[keep]
    if not len(reduced):
        return (
            np.empty((0, 3), np.float32),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float32),
        )
    ids, remap = np.unique(reduced, return_inverse=True)
    optical = np.clip((dz - 0.005) / 0.071, 0.0, 1.0) * np.sqrt(weight)
    return (
        verts[ids].astype(np.float32),
        remap.reshape(-1, 3).astype(np.int32),
        optical[ids].astype(np.float32),
    )
