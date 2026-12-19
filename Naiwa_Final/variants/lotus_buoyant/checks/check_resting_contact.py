"""Audit the fifth bunny's late contact directly from the two physics clocks.

Run with --baseline <previous variant folder> to include a same-time comparison.
The checks below are release tests only. They are never fed into the solver.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np

from dynamics.bunny_contact import matrix
from film.playback_timing import PHYSICAL_FPS, PLAYBACK_SPEED

HERE = Path(__file__).resolve().parents[1]
START = 19.5
ENTRY_SECONDS = 6.
RABBIT = 4


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def display(t):
    return (np.asarray(t, dtype=float) + ENTRY_SECONDS) / float(PLAYBACK_SPEED)


def rotations(quat):
    q = np.asarray(quat, dtype=float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.stack([matrix(row) for row in q])


def change_degrees(poses):
    # Trace of the relative rotation, insensitive to quaternion sign flips.
    trace = np.einsum('ijk,ijk->i', poses[1:], poses[:-1])
    return np.degrees(np.arccos(np.clip((trace - 1.) * .5, -1., 1.)))


def observe(root):
    track = root / 'cache/contact.npz'
    pressure = root / 'cache/pressure_exchange.npz'
    with np.load(track) as z, np.load(pressure) as water:
        t = display(z['time'])
        if len(t) != 325 or not np.allclose(z['time'], np.arange(325) / PHYSICAL_FPS):
            raise ValueError('Expected a complete 13.5 s rabbit shot')
        # The final endpoint belongs to the solver only. The film shows samples 0..323.
        shown = np.flatnonzero((t[:-1] >= START) & (t[1:] < t[-1]))
        bunny = rotations(z['bunny_quat'][:, RABBIT])
        body = rotations(z['quaternion'])
        relative = body.transpose(0, 2, 1) @ bunny
        turn = change_degrees(bunny)
        turn_relative = change_degrees(relative)
        local_com = np.einsum('nji,nj->ni', body, z['bunny_com'][:, RABBIT] - z['position'])
        speed = np.linalg.norm(z['rabbit_sub_omega'][:, RABBIT], axis=1)
        stamps = display(water['applied_time'])
        impulse = np.linalg.norm(water['applied_impulse'][:, RABBIT], axis=1)
        window = np.flatnonzero((stamps >= START) & (stamps < 21.))
        k = int(window[impulse[window].argmax()])
        i = int(shown[turn[shown].argmax()])
        samples = shown + 1
        support = z['contact_impulse'][samples, RABBIT]
        return dict(contact_sha256=sha(track), pressure_sha256=sha(pressure),
                    evaluated_frame_intervals=len(shown), supported_intervals=int(np.sum(support > 0)),
                    peak_frame_turn_deg=float(turn[i]), peak_interval_display_s=t[i:i+2].tolist(),
                    turn_at_20_3125_s_deg=float(turn[246]),
                    peak_turn_relative_to_belly_frame_deg=float(turn_relative[shown].max()),
                    peak_com_step_in_body_frame_mm=float(1000*np.linalg.norm(np.diff(local_com, axis=0)[shown], axis=1).max()),
                    peak_angular_speed_rad_s=float(speed[display(z['rabbit_sub_time']) >= START].max()),
                    peak_applied_water_impulse_Ns_19_5_to_21=float(impulse[k]),
                    peak_impulse_applied_display_s=float(stamps[k]),
                    film_samples_244_to_252=dict(display_s=t[244:253].tolist(),
                                                   turn_to_next_deg=turn[244:253].tolist()))


def check(root, baseline=None):
    obs = observe(root)
    report = dict(rabbit=5, window_display_s=[START, 24.375], current=obs)
    if baseline is not None:
        report['previous'] = observe(baseline)
    # Regression criteria for this settled pose. Detect spurious jolts and a
    # frozen toy or a lost contact. No bound affects impact or rolling dynamics.
    checks = dict(continuously_supported=obs['supported_intervals'] == obs['evaluated_frame_intervals'],
                  no_large_turn=0 < obs['peak_frame_turn_deg'] < .5,
                  no_large_relative_turn=0 < obs['peak_turn_relative_to_belly_frame_deg'] < .5,
                  no_pressure_spike=obs['peak_applied_water_impulse_Ns_19_5_to_21'] < .5)
    report.update(criteria=checks, passed=all(checks.values()))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(HERE, args.baseline)
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + '\n', encoding='utf8')
    print(data)
    if not result['passed']:
        raise SystemExit(1)
