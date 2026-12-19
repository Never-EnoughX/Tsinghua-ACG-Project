"""Compare the loaded float's balance and original skin clearances with the unloaded run."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json

import numpy as np

HERE=Path(__file__).resolve().parents[1]
from dynamics.body_deep import matrix
from fluid.tank_bounds import BOTTOM,HALF_X,HALF_Y


def check():
    with np.load(HERE/'cache/contact.npz') as f:
        p,q,c,t,b,impulses=(f[k] for k in ('position','quaternion','local_com','time','belly_delta','contact_impulse'))
    with np.load(HERE/'cache/entry_water/body_coupled.npz') as f:
        start_error=float(np.max(abs(p[0]-f['position'][-1])))
        quat_error=float(np.max(abs(q[0]-f['quaternion'][-1])))
    with np.load(HERE/'cache/unloaded/body_coupled.npz') as f:
        base=np.stack([v+matrix(rot)@c for v,rot in zip(f['position'],f['quaternion'])])
    skin=[];group='';belly=[]
    with (HERE.parents[1]/'assets/naiwa/Naiwa.obj').open(encoding='utf8') as f:
        for row in f:
            if row.startswith('o '):
                group=row.strip()[2:]
            elif row.startswith('v '):
                x,y,z=map(float,row.split()[1:4])
                if group=='Belly':
                    belly.append(len(skin))
                skin.append((x,y-1.585,z))
    skin=np.array(skin);seam_region_count=len(belly)
    if seam_region_count!=b.shape[1]:raise ValueError('Belly and original OBJ vertex order mismatch')
    min_room=np.full(5,np.inf);world_c=[];tilts=[]
    for at,rot,dz in zip(p,q,b):
        local=skin.copy()
        local[belly]+=dz
        R=matrix(rot);cloud=local@R.T+at
        room=[HALF_X-cloud[:,0].max(),HALF_X+cloud[:,0].min(),
              HALF_Y-cloud[:,1].max(),HALF_Y+cloud[:,1].min(),cloud[:,2].min()-BOTTOM]
        min_room=np.minimum(min_room,room)
        world_c.append(at+R@c)
        tilts.append(float(np.degrees(np.arccos(np.clip(R[2,2],-1,1)))))
    world_c=np.asarray(world_c)
    event=json.loads((HERE/'results/contact.json').read_text(encoding='utf8'))['events']
    measurements=[]
    for j,n in enumerate(event):
        mask=(t>=n['first_contact']-.03)&(t<=n['first_contact']+.40)
        measurements.append(dict(id=j+1,peak_depression_in_impact_window=float(-b[mask,:,-1].min()),
                                 total_normal_impulse_in_window=float(impulses[mask,j].sum()),
                                 center_excursion_in_window=float(np.ptp(world_c[mask,2])),
                                 passes_upward_bounce=n['airborne_world_rise']>.005 and n['peak_relative_gap']>.005 and n['recontact']>n['separation']))
    result=dict(contact_sha256=hashlib.sha256((HERE/'cache/contact.npz').read_bytes()).hexdigest(),
        original_skin_vertices=len(skin),checked_poses=len(t),initial_translation_error=start_error,
        initial_quaternion_error=quat_error,side_clearances_in_plusx_minusx_plusy_minusy=min_room[:4].tolist(),
        minimum_lower_skin_floor_clearance=float(min_room[4]),peak_belly_up_tilt_deg=max(tilts),
        loaded_minus_unloaded_mean_final_second_vertical_offset=float(np.mean(world_c[t>=9.5,2]-base[t>=9.5,2])),
        local_belly_vertex_count=seam_region_count,impact_windows=measurements)
    if min(min_room)<0 or start_error>1.e-7 or quat_error>1.e-7 or not all(r['passes_upward_bounce'] for r in measurements):
        raise ValueError(result)
    (HERE/'results/float_response.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    check()
