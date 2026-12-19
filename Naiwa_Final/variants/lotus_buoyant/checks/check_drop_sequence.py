"""Verify the chain of free fall, blade loading, impact and tissue response.

This check uses the mechanical clock rather than the slowed playback clock.
It never updates the solver, the source poses, the fluid or the video.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from film.lotus_frame_inputs import sha
from film.playback_timing import PLAYBACK_SPEED

HERE=Path(__file__).resolve().parents[1]


def check(cache,out):
    track=cache/'contact.npz'
    plant=cache/'lotus.npz'
    pressure=cache/'pressure_exchange.npz'
    source={f.name:sha(f) for f in (track,plant,pressure)}
    with np.load(track) as f:
        data={k:f[k] for k in ('position','quaternion','time','belly_delta','bunny_pos','bunny_visible',
              'bunny_quat','bunny_mass','bunny_mean_density_kg_m3','rabbit_sub_velocity','rabbit_sub_quat',
              'rabbit_sub_time','rabbit_sub_omega','rabbit_sub_com','substep_normal_impulse',
              'contact_impulse','substep_time','departure','pair_contact_log','rabbit_sub_surface_offset',
              'bunny_surface_offset','rabbit_sub_pos')}
    with np.load(plant) as f:
        if str(f['contact_sha256'])!=source[track.name]:
            raise ValueError('Blade and rigid archives refer to different solves')
        leaf={k:f[k] for k in ('leaf_spawn_time','spawn_time','leaf_first_contact','leaf_last_contact',
                  'leaf_normal_impulse','substep_time','time','leaf_exit_velocity','leaf_max_deflection_m')}
    with np.load(pressure) as f:
        if str(f['contact_sha256'])!=source[track.name]:
            raise ValueError('Water pressure measurements refer to a different solve')
    for table in (data,leaf):
        for name,field in table.items():
            if not np.isfinite(field).all():
                raise ValueError('Non-finite samples in '+name)
    if (np.any(data['rabbit_sub_surface_offset']) or np.any(data['bunny_surface_offset'])
            or not np.allclose(data['rabbit_sub_pos'][::16],data['bunny_pos'],rtol=0.,atol=1e-6)):
        raise ValueError('The camera or the pressure boundary differs from the mechanical solution')
    clock=np.arange(5185)/384
    if (data['bunny_visible'].shape!=(325,5) or data['rabbit_sub_com'].shape!=(5185,5,3)
            or not np.allclose(data['departure'],leaf['spawn_time'],rtol=0,atol=1.e-8)
            or not np.allclose(data['rabbit_sub_time'],clock,rtol=0,atol=1.e-7)
            or any(not np.allclose(t['substep_time'],clock[1:],rtol=0,atol=1.e-7)
                   or not np.allclose(t['time'],clock[::16],rtol=0,atol=1.e-7) for t in [data,leaf])):
        raise ValueError('Different clocks or missing poses')
    if np.any(np.diff(leaf['leaf_spawn_time'])<=0) or np.any(data['bunny_mass']<=0):
        raise ValueError('Invalid release order or toy mass')
    previous=-1.
    load=leaf['leaf_normal_impulse']
    impacts=data['substep_normal_impulse']
    integrated=impacts.reshape(324,16,5).sum(1)
    if (min(load.min(),impacts.min())<0. or not np.allclose(integrated,data['contact_impulse'][1:],rtol=2.e-6,atol=2.e-6)):
        raise ValueError('The saved normal forces do not match the impulse ledger')
    rows=[]
    for j in range(5):
        ts=float(leaf['leaf_spawn_time'][j])
        requested=float(leaf['spawn_time'][j])
        tl,te=map(float,(leaf['leaf_first_contact'][j],leaf['leaf_last_contact'][j]))
        touches=np.flatnonzero(impacts[:,j]>0.)
        if not len(touches):raise ValueError(f'No belly contact for rabbit {j+1}')
        first=int(touches[0])+1
        impact=clock[first]
        if not (0<=ts-requested<1./384+.0000001 and previous<ts<tl<=te<impact
                and np.sum(load[:,j])>0. and np.linalg.norm(leaf['leaf_exit_velocity'][j])>0.):
            raise ValueError(f'Incomplete or inverted contact sequence for rabbit {j+1}')
        previous=impact
        # The release occurs at the beginning of a substep. The first
        # measured moving state is one rigid step after release.
        start=int(round(ts*384))+1
        end=int(round(tl*384))
        free_t=clock[start:end]-ts
        if not len(free_t):raise ValueError('Missing free-fall samples')
        expected=np.zeros((len(free_t),3));expected[:,2]=-9.81*free_t
        error=np.max(abs(data['rabbit_sub_velocity'][start:end,j]-expected))
        spin=np.max(abs(data['rabbit_sub_omega'][start:end,j]))
        if error>3.e-6 or spin>1.e-6:
            raise ValueError(f'Unexpected launch velocity or rotation on rabbit {j+1}')
        if not np.array_equal(data['bunny_visible'][:,j],data['time']>ts+1.e-8):
            raise ValueError(f'Inconsistent release visibility on rabbit {j+1}')
        norm_error=np.max(abs(np.linalg.norm(data['rabbit_sub_quat'][start:,j],axis=1)-1))
        if norm_error>1.e-6:raise ValueError('Invalid rigid orientation')
        times=data['time']
        selection=np.flatnonzero((times>=impact-1./24)&(times<=impact+.25))
        indent=-np.min(data['belly_delta'][selection,:,2])
        if not indent>0:raise ValueError('No elastic response around impact')
        rows.append(dict(bunny=j+1,mass_kg=float(data['bunny_mass'][j]),
                         density_kg_per_m3=float(data['bunny_mean_density_kg_m3'][j]),
                         release_s=ts,first_leaf_s=tl,last_leaf_s=te,first_belly_s=float(impact),
                         first_belly_display_s=float((6.+impact)/float(PLAYBACK_SPEED)),
                         free_fall_samples=len(free_t),max_free_fall_velocity_error_m_s=float(error),
                         max_free_fall_spin_rad_s=float(spin),max_quaternion_norm_error=float(norm_error),
                         leaf_normal_impulse_Ns=float(load[:,j].sum()),belly_normal_impulse_Ns=float(impacts[:,j].sum()),
                         peak_scene_indentation_in_impact_window_m=float(indent)))
    result=dict(passed=True,source_sha256=source,clock='Seconds from the end of the 6 s entry unless marked as display time.',
                mechanical_states=len(clock),maximum_output_offset_m=0.,
                max_blade_deflection_m=float(leaf['leaf_max_deflection_m']),
                shots=rows)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('Verified five gravity releases, blade loads and impacts at playback seconds',
          [round(r['first_belly_display_s'],3) for r in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=HERE/'cache')
    p.add_argument('--out',type=Path,default=HERE/'results/drop_sequence.json')
    a=p.parse_args()
    check(a.cache,a.out)
