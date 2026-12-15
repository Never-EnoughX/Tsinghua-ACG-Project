"""Sample the elastic strip, its supported load and the dock queue.

The artist handle is a prescribed boundary condition for a patch of the
sheet. It never supplies velocity to a free body.
"""
import math

import numpy as np

from elastic_surface import ElasticSurface

BAND_CENTER = np.array([-6.0, 0.16, 0.89])
BAND_NORMAL = np.array([0.8, 0.0, 0.6])
BAND_WIDTH = np.array([0.6, 0.0, -0.8])


def strip_mesh():
    u, v = np.meshgrid(np.linspace(-.135, .135, 5), np.linspace(-.52, .52, 17))
    sag = -.042 * (1. - (v / .52)**2)
    return (BAND_CENTER + u[..., None] * BAND_WIDTH + v[..., None] * [0., 1., 0.]
            + sag[..., None] * BAND_NORMAL)


def handle_target(time, departures, origin):
    slot = np.searchsorted(departures, time, side="right")
    if slot == len(departures):
        return None
    remaining = departures[slot] - time
    if remaining > .48:
        return None
    u = np.clip((.48 - remaining) / .36, 0., 1.)
    return origin - .42 * u*u*(3.-2.*u) * BAND_NORMAL


def simulate_ribbon(time, depart=4., mass=.35, radius=.20, occupied=True):
    return simulate_ribbon_sequence(time, [depart] if occupied else [], mass, radius)


def simulate_ribbon_sequence(time, departures, mass=.35, radius=.20, *, carry_load=True):
    time = np.asarray(time, dtype=float)
    departures = np.asarray(departures, dtype=float)
    if (time.ndim != 1 or len(time) == 0 or time[0] != 0 or
            not np.isfinite(time).all() or np.any(np.diff(time) <= 0)):
        raise ValueError("Frame times must start at zero and increase")
    if (departures.ndim != 1 or not np.isfinite(departures).all() or
            np.any(departures < 0) or np.any(np.diff(departures) <= 0)):
        raise ValueError("Departure times must be nonnegative and increase")
    if radius <= 0. or (len(departures) and mass <= 0.):
        raise ValueError("An occupied strip needs positive mass and radius")
    starts = np.zeros_like(departures)
    starts[1:] = departures[1:] - np.minimum(.64, np.diff(departures)*.44)
    surface = ElasticSurface(strip_mesh(), BAND_NORMAL)
    frames = np.empty((len(time), len(surface.x), 3), dtype=np.float32)
    support = np.empty((len(time), 3), dtype=np.float32)
    impulse = np.zeros(len(time), dtype=np.float32)
    supported = np.zeros((len(time), len(departures)), dtype=bool)
    queue = np.empty((len(time), len(departures), 3), dtype=np.float32)
    active = None

    def board(tick):
        nonlocal active
        slot = int(np.searchsorted(departures, tick - 1.e-9))
        next_load = slot if carry_load and slot < len(starts) and tick >= starts[slot] else None
        if next_load != active:
            if next_load is None:
                surface.remove_load()
            else:
                surface.set_load(mass, radius)
            active = next_load

    board(0.)
    for f, end in enumerate(time):
        begin = time[f-1] if f else end
        steps = max(1, math.ceil((end-begin)*144 - 1.e-8))
        dt = (end-begin) / steps
        if dt > 0:
            for i in range(steps):
                tick = begin + (i+1)*dt
                board(tick)
                target = handle_target(tick, departures, surface.handle_rest)
                impulse[f] += surface.step(dt, target)
        frames[f] = surface.x
        seat = surface.seat_position(radius)
        support[f] = surface.support_position if active is not None else seat
        for j, start in enumerate(starts):
            supported[f, j] = active == j
            if end >= start:
                queue[f, j] = support[f]
                continue
            dock = np.array([BAND_CENTER[0]-.91-.60*((j-1)//2), -.18+.68*((j-1)%2), .305+radius])
            approach = min(.56, (start-departures[j-1])*.85)
            u = np.clip((end-start+approach)/approach, 0., 1.)
            mix = u*u*(3.-2.*u)
            queue[f,j] = (1.-mix)*dock + mix*seat + [0.,0.,.20*np.sin(np.pi*u)**2]
    return {"ribbon_pos": frames, "ribbon_tri": surface.tri.astype(np.int32),
            "support_pos": support, "support_impulse": impulse, "queue_pos": queue,
            "bunny_supported": supported, "bunny_visible": np.ones_like(supported)}
