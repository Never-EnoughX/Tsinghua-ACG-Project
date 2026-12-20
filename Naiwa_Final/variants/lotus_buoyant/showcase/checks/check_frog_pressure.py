"""Check both pressure ledgers, including the last entry measurement consumed online."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCENE = Path(__file__).resolve().parents[1]
PACKAGED = (SCENE / 'run.py').is_file() and (SCENE.parent / 'prepare_trial.py').is_file()
HERE = SCENE.parent if PACKAGED else SCENE
DEFAULTS = HERE / '.work/pressure_1220' if PACKAGED else HERE
sys.path.insert(0, str(HERE))
from dynamics.body_deep import matrix
from fluid.tank_bounds import HALF_X, HALF_Y, RIM_HEIGHT, BOTTOM


def glass_clearance(points, poses):
    """Distances at 24 Hz on the same undeformed hull samples used by GlassContact."""
    low = np.full(3, np.inf)
    for p, q in zip(poses['position'],poses['quaternion']):
        world = points @ matrix(q).T + p
        low[2] = min(low[2], world[:,2].min()-BOTTOM)
        below = world[:,2] <= RIM_HEIGHT
        if below.any():
            for k, bound in enumerate((HALF_X, HALF_Y)):
                low[k] = min(low[k],bound - np.abs(world[below,k]).max())
    if low.min() < -1e-6:
        raise ValueError(f'Frog hull crosses tank glass: {low}')
    return dict(x=float(low[0]), y=float(low[1]), floor=float(low[2]))


def stage(path, initial, steps, contact=None):
    with np.load(path, allow_pickle=False) as f:
        t, wet = f['time'], f['wet_faces']
        measured, applied = f['measured'], f['applied']
        if (not np.array_equal(f['initial'], initial) or measured.shape != (steps,6)
                or applied.shape != measured.shape or wet.shape != (steps,)
                or t.shape != (steps,) or not np.allclose(t, np.arange(1,steps+1)/192,rtol=0,atol=1e-12)
                or not np.isfinite([measured, applied]).all() or not np.isfinite(wet).all()
                or (wet < 0).any() or not (wet > 0).any() or np.any(measured[wet==0])):
            raise ValueError(f'Invalid pressure history or restart in {path}')
        expected = np.vstack((initial, measured[:-1]))
        error = np.abs(applied - expected)
        if error.max() > 1.e-9:
            raise ValueError(f'Impulse transfer mismatch {error.max()} in {path}')
        summary = dict(steps=steps, wet_steps=int(np.sum(wet>0)), max_wet_faces=int(wet.max()),
                       peak_force_N=float(np.linalg.norm(measured[:,:3],axis=1).max()*192),
                       peak_torque_Nm=float(np.linalg.norm(measured[:,3:],axis=1).max()*192),
                       max_linear_error_Ns=float(error[:,:3].max()),
                       max_angular_error_Nms=float(error[:,3:].max()),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if contact is not None:
            if str(f['contact_sha256']) != hashlib.sha256(contact.read_bytes()).hexdigest():
                raise ValueError('Mismatched pressure and contact archives')
            for name in ('modal_impulse','tissue_impulse'):
                field = f[name]
                if len(field) != steps or not np.isfinite(field).all() or np.any(field[wet==0]):
                    raise ValueError('Invalid elastic pressure loads')
                summary['peak_abs_'+name] = float(np.max(np.abs(field)))
    return measured[-1], summary


def check(cache):
    last, first = stage(cache/'entry_water/frog_pressure.npz', np.zeros(6), 1152)
    _, online = stage(cache/'pressure_exchange_frog.npz', last, 2592, cache/'contact.npz')
    with np.load(HERE/'cache/geometry/skin_surface.npz') as geo:
        points = geo['points'].astype(float)
    with np.load(cache/'entry_water/body_coupled.npz') as entry, np.load(cache/'contact.npz') as track:
        for name in ('position','velocity','angular_velocity','quaternion'):
            if not np.allclose(entry[name][-1],track[name][0],rtol=0,atol=1.e-6):
                raise ValueError('Discontinuous frog restart at '+name)
            if not np.isfinite(entry[name]).all() or not np.isfinite(track[name]).all():
                raise ValueError('Nonfinite frog motion')
        first['max_estimated_immersion'] = float(entry['immersed_fraction'].max())
        first['last_estimated_immersion'] = float(entry['immersed_fraction'][-1])
        first['min_hull_height_m'] = float(entry['hull_bottom'].min())
        first['glass_clearance_24Hz_m'] = glass_clearance(points,entry)
        online['glass_clearance_24Hz_m'] = glass_clearance(points,track)
        online['min_belly_displacement_m'] = float(track['belly_grid_delta'].min())
        online['first_belly_contact_s'] = []
        for series in track['substep_normal_impulse'].T:
            ids = np.flatnonzero(series > 1.e-7)
            online['first_belly_contact_s'].append((int(ids[0])+1)/384 if len(ids) else None)
    return dict(passed=True,step_s=1/192,entry=first,online=online,
                note='Each measured linear/angular impulse is compared with the next applied change in momentum, excluding gravity and solid contacts. The final measurement is pending.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cache = SCENE / 'pressure_results/cache' if PACKAGED else HERE / 'cache'
    cli.add_argument('--cache', type=Path, default=cache)
    cli.add_argument('--output', type=Path, default=DEFAULTS/'results/frog_pressure.json')
    args = cli.parse_args()
    report = json.dumps(check(args.cache), indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(report+'\n',encoding='utf8')
    print(report)
