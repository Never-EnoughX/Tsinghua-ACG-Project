"""Measure submergence and resurfacing against the local waterline of the solved track."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from dynamics.bunny_contact import matrix
from measurements.rolloff_events import decode_track, digest, wet_fraction

HERE = Path(__file__).resolve().parents[1]


def first_run(mask, count):
    if len(mask) < count:
        return None
    sums = np.convolve(mask.astype(int), np.ones(count, dtype=int), 'valid')
    hits = np.flatnonzero(sums == count)
    return int(hits[0]) if hits.size else None


def measure(data, index, vertices, wet, surface):
    clock = data['time']
    wet = np.clip(wet, 0., 1.)
    dt = float(np.median(np.diff(clock)))
    shown = data['bunny_visible'][:, index]
    com_z = data['bunny_com'][:, index, 2]
    v_z = data['bunny_velocity'][:, index, 2]
    radius = data['bunny_radius'][index]
    top = np.empty_like(clock)
    for i, q in enumerate(data['bunny_quat'][:, index]):
        top[i] = np.max(vertices @ matrix(q)[2]) * radius + data['bunny_pos'][i, index, 2]
    relative_top = top - surface
    deep = np.flatnonzero(shown & (wet >= .97) & (relative_top < 0))
    result = dict(bunny=index+1, whole_scan_below_local_waterline=bool(deep.size),
                  passed=False)
    if not deep.size:
        return result
    first = int(deep[0])
    less_wet = np.flatnonzero(wet[:first] < .35)
    entering = int(less_wet[-1]+1) if less_wet.size else int(np.flatnonzero(shown)[0])
    # Require exposed geometry and nontrivial immersed volume over half a second.
    # This distinguishes a floating toy from a transient splash or flight.
    span = max(2, round(.5/dt))
    after = np.arange(clock.size) > first
    afloat = (after & shown & (wet >= .12) & (wet <= .96) & (relative_top > .005)
              & (data['contact_impulse'][:, index] <= 0)
              & (data['tank_contact_steps'][:, index, 0] == 0))
    float_start = first_run(afloat, span)
    stop = len(clock) if float_start is None else float_start+1
    lowest = entering + int(np.argmin(com_z[entering:stop]))
    rising = np.flatnonzero((np.arange(clock.size) > lowest) & (v_z > 0))
    tail = slice(-span, None)
    sustained = bool(np.mean(afloat[tail]) >= .75 and np.median(wet[tail]) < .96
                     and not np.any(data['tank_contact_steps'][tail, index, 0] > 0))
    result.update(submerged_t_s=float(clock[first]), wet_fraction_at_submergence=float(wet[first]),
                  lowest_com_t_s=float(clock[lowest]), lowest_com_z_m=float(com_z[lowest]),
                  deepest_scan_top_relative_to_water_m=float(relative_top[first:stop].min()),
                  reached_glass_floor=bool(np.any(data['tank_contact_steps'][first:, index, 0] > 0)),
                  final_com_z_m=float(com_z[-1]), final_wet_fraction=float(wet[-1]),
                  floating_in_final_half_second=sustained)
    if float_start is None:
        return result
    k = float_start
    gain = float(com_z[k:k+span].max()-com_z[lowest])
    rose = bool(rising.size and rising[0] < k+span and gain > .02)
    result.update(afloat_from_t_s=float(clock[k]), afloat_confirmation_s=float(span*dt),
                  com_rise_m=gain, max_exposed_height_in_window_m=float(relative_top[k:k+span].max()),
                  wet_fraction_range_in_window=[float(wet[k:k+span].min()), float(wet[k:k+span].max())],
                  passed=bool(rose and sustained and np.all(shown[k:k+span])))
    return result


def run(track, water, scan, required_ids):
    data = decode_track(track)
    with np.load(water) as gauges:
        if not np.allclose(gauges['time'], data['time'], rtol=0, atol=2.e-6):
            raise ValueError('Water and rigid tracks are from different times')
    wet, surface = wet_fraction(data, water)
    with np.load(scan) as model:
        vertices = model['vertices'].astype(float)
    rows = [measure(data, i, vertices, wet[:, i], surface[:, i]) for i in range(wet.shape[1])]
    checked = [r for r in rows if r['bunny'] in required_ids or r['whole_scan_below_local_waterline']]
    return dict(passed=all(r['passed'] for r in checked) and bool(checked), required_bunnies=required_ids,
                time_origin='seconds after the six-second entry',
                waterline='Median measured nearby open water; displaced volume excludes frog interior',
                track_sha256=digest(track), gauges_sha256=digest(water), scan_sha256=digest(scan),
                bunnies=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track', type=Path, default=HERE/'cache/contact.npz')
    p.add_argument('--water', type=Path, default=HERE/'cache/water/water_gauges.npz')
    p.add_argument('--scan', type=Path, default=HERE/'cache/scan_closed.npz')
    p.add_argument('--required', nargs='+', type=int, choices=range(1, 6), default=[1, 4])
    p.add_argument('--output', type=Path, default=HERE/'results/resurfacing.json')
    a = p.parse_args()
    out = run(a.track, a.water, a.scan, a.required)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2), encoding='utf8')
    print(json.dumps(out), flush=True)
    raise SystemExit(0 if out['passed'] else 1)
