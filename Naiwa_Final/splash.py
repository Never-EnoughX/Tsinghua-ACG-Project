"""Secondary spray and foam advected over the already solved pond.

This is a one-way visual reconstruction. Sampling the height, slope and rise
rate near the wet hull places short sheets on real crests; lifted drops then
follow gravity until they intersect the moving water and leave decaying foam.
No primary simulation array is changed. All returned geometry is world-space.
"""

import numpy as np


def _sample(z, x, y, points):
    u = np.clip((points[..., 0] - x[0]) / (x[1] - x[0]), 0, len(x) - 1.000001)
    v = np.clip((points[..., 1] - y[0]) / (y[1] - y[0]), 0, len(y) - 1.000001)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    return (
        (1 - a) * (1 - b) * z[j, i]
        + a * (1 - b) * z[j, i + 1]
        + (1 - a) * b * z[j + 1, i]
        + a * b * z[j + 1, i + 1]
    )


def build_splash(cache, seed=104):
    time = np.asarray(cache["time"])
    water = np.asarray(cache["water_z"])
    x, y = cache["water_x"], cache["water_y"]
    if len(time) < 2:
        raise ValueError("At least two pond frames are needed to compute surface velocity")
    dt = float(np.median(np.diff(time)))
    down = np.maximum(0, -np.gradient(cache["torso_z"], time))
    rng = np.random.default_rng(seed)
    # Individual sheet edges end in tapered points. The angular gaps persist,
    # while each knot independently tracks a moving radial crest on the grid.
    segments, knots = 11, 10
    centers = np.arange(segments) * 2 * np.pi / segments + rng.uniform(-0.15, 0.15, segments)
    widths = rng.uniform(0.11, 0.29, segments)
    fraction = np.linspace(-1, 1, knots)
    angles = (centers[:, None] + widths[:, None] * fraction).ravel()
    normals = np.stack((np.cos(angles) / 0.76, np.sin(angles) / 1.10), axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tangents = np.stack((-normals[:, 1], normals[:, 0]), axis=1)
    direction = np.stack((0.76 * np.cos(angles), 1.10 * np.sin(angles)), axis=1)
    radial = np.linspace(0.91, 1.37, 10)
    probes = direction[:, None, :] * radial[None, :, None]
    envelope = np.tile(np.sin(np.pi * (fraction + 1) / 2) ** 0.72, segments)
    texture = 0.79 + 0.20 * np.cos(7 * angles + 1.1) + 0.08 * np.sin(21 * angles)
    faces = []
    for segment in range(segments):
        for k in range(knots - 1):
            a = 3 * (segment * knots + k)
            for row in range(2):
                q = a + row
                faces.extend(((q, q + 3, q + 4), (q, q + 4, q + 1)))
    sheets = np.zeros((len(time), len(angles), 3, 3), dtype=np.float32)
    height = np.zeros(len(angles))
    radius = np.full(len(angles), 1.06)
    droplets, bubbles = [], []
    remainder = 0.0
    for frame in range(len(time)):
        z = _sample(water[frame], x, y, probes)
        before, after = max(0, frame - 1), min(len(time) - 1, frame + 1)
        speed = (_sample(water[after], x, y, probes) - _sample(water[before], x, y, probes)) / (
            time[after] - time[before]
        )
        slope = np.maximum(0.0, -np.gradient(z, radial, axis=1))
        # Wet advancing crests are strongest where the surface is rising while
        # the torso is displacing water downwards. A resting body emits none.
        energy = np.maximum(speed - 0.075, 0) * (down[frame] ** 0.74) * (0.65 + np.minimum(slope, 1.7))
        indices = np.argmax(energy, axis=1)
        peaks = energy[np.arange(len(angles)), indices]
        target_height = np.minimum(0.62, 0.155 * peaks**0.82) * envelope * texture
        height = np.maximum(0.68 * height, 0.65 * target_height + 0.35 * height)
        goal_radius = np.maximum(0.98, radial[indices])
        radius = np.where(peaks > 0.001, 0.49 * radius + 0.51 * goal_radius, radius)
        surface_xy = direction * radius[:, None]
        surface_z = _sample(water[frame], x, y, surface_xy)
        for layer, f in enumerate((0, 0.51, 1)):
            offset = normals * ((0.21 * f + 0.37 * f * f) * height)[:, None]
            offset += tangents * (0.06 * np.sin(8 * angles) * f * height)[:, None]
            sheets[frame, :, layer, :2] = surface_xy + offset
            sheets[frame, :, layer, 2] = surface_z - 0.018 + f * height
        # Stochastic rounding with an accumulated fractional rate makes total
        # count depend on integrated water motion, not the number of samples.
        strength = peaks * envelope
        remainder += dt * 175 * float(np.mean(strength))
        number = int(remainder)
        remainder -= number
        if number and strength.sum() > 0:
            for i in rng.choice(len(angles), size=number, p=strength / strength.sum()):
                p = sheets[frame, i, 2].astype(float).copy()
                p[:2] += rng.uniform(-0.035, 0.035) * tangents[i] + rng.uniform(0, 0.046) * normals[i]
                p[2] += 0.016 + rng.uniform(0, 0.08) * height[i]
                water_speed = max(0.0, speed[i, indices[i]])
                vz = (0.47 * water_speed + 0.56 * down[frame]) * rng.uniform(0.61, 1.25)
                outward = (0.42 * water_speed + 0.29 * down[frame]) * rng.uniform(0.58, 1.18)
                v = np.r_[
                    outward * normals[i] + rng.uniform(-0.20, 0.20) * tangents[i],
                    np.clip(vz, 0.25, 3.75),
                ]
                r = rng.uniform(0.010, 0.027) * (1 + 0.20 * np.sqrt(peaks[i]))
                droplets.append((frame, p, v, r))
                if rng.random() < 0.23 and height[i] > 0.035:
                    bubbles.append(
                        (frame, p[:2].copy(), 0.24 * v[:2], 0.90 * r, rng.uniform(0.24, 0.46))
                    )
    ndrops = len(droplets)
    pos = np.zeros((len(time), ndrops, 3), dtype=np.float32)
    size = np.zeros((len(time), ndrops), dtype=np.float32)
    stretch = np.ones_like(size)
    impacts = []
    gravity = float(cache["gravity"]) if "gravity" in cache else 6.0
    for j, (birth, p, v, r) in enumerate(droplets):
        for frame in range(birth, len(time)):
            a = time[frame] - time[birth]
            xyz = p + v * a - [0.0, 0.0, 0.5 * gravity * a * a]
            below = xyz[2] <= _sample(water[frame], x, y, xyz[:2]) + r * 0.35
            if frame > birth and below and v[2] - gravity * a < 0:
                impacts.append((frame, xyz[0], xyz[1], r, gravity * a - v[2]))
                bubbles.append(
                    (
                        frame,
                        xyz[:2].copy(),
                        0.19 * v[:2],
                        r * rng.uniform(1.0, 1.75),
                        rng.uniform(0.34, 0.69),
                    )
                )
                break
            pos[frame, j] = xyz
            size[frame, j] = r
            stretch[frame, j] = 1 + min(1.25, 0.36 * abs(v[2] - gravity * a))
    foam_pos = np.zeros((len(time), len(bubbles), 3), dtype=np.float32)
    foam_size = np.zeros((len(time), len(bubbles)), dtype=np.float32)
    opacity = np.zeros_like(foam_size)
    for j, (birth, xy, v, r, lifetime) in enumerate(bubbles):
        for frame in range(birth, len(time)):
            a = time[frame] - time[birth]
            if a >= lifetime:
                break
            u = a / lifetime
            place = xy + v * (1 - np.exp(-3 * a)) / 3
            foam_pos[frame, j] = (*place, _sample(water[frame], x, y, place) + 0.012)
            foam_size[frame, j] = r * (0.64 + 1.08 * u) * np.sqrt(1 - u)
            opacity[frame, j] = 0.81 * (1 - u) ** 0.85
    return dict(
        splash_pos=pos,
        splash_radius=size,
        splash_stretch=stretch,
        drop_impacts=np.asarray(impacts, dtype=float).reshape(-1, 5),
        foam_pos=foam_pos,
        foam_radius=foam_size,
        foam_opacity=opacity,
        crest_pos=sheets.reshape(len(time), -1, 3),
        crest_tri=np.asarray(faces, dtype=np.int32),
    )
