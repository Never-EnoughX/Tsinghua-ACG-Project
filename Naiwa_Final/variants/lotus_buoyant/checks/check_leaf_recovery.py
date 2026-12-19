"""Measure damping after an isolated, slowly applied load is released from the lotus."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from dynamics.lotus_contact import LotusSystem
from dynamics.bunny_contact import figurine_masses

HERE=Path(__file__).resolve().parents[1]


def run():
    leaf=LotusSystem()
    fraction=np.array([.58,-.08])
    vertex=int(np.argmin(np.linalg.norm(leaf.rest[:,:2]-fraction,axis=1)))
    load=figurine_masses()[0]*9.81
    q0=leaf.q.copy()
    # Linear static displacement in exactly the modes used in the film. Only
    # the blade's flexural response is tested; the socket remains at rest.
    leaf.q-=load*leaf.B[vertex]/leaf.eig;leaf._step_id+=1
    values=[]
    for i in range(769):
        dq=leaf.q-q0
        e=.5*(leaf.dq@leaf.dq+(leaf.eig*dq)@dq)
        values.append((i/384,e,leaf.B[vertex]@dq))
        if i<768:leaf.step(1/384)
    t,energy,disp=np.asarray(values).T
    if energy[0]<=0 or np.max(np.diff(energy))>1.e-8*energy[0] or energy[-1]>=.03*energy[0]:
        raise ValueError('Unforced strain and kinetic energy failed to decay')
    flips=int(np.sum(np.signbit(disp[1:])!=np.signbit(disp[:-1])))
    first=np.flatnonzero(np.signbit(disp[1:])!=np.signbit(disp[:-1]))
    report=dict(blade_material_sha256=leaf.material_signature,dt=1/384,static_load_N=float(load),
                vertex=vertex,rest_coordinate_m=leaf.rest_vertices[vertex].tolist(),
                initial_blade_displacement_m=float(disp[0]),time_first_crossing_s=float(t[first[0]+1]) if len(first) else None,
                cycles_crossing_equilibrium=flips,initial_energy_J=float(energy[0]),
                energy_fraction_after_half_second=float(energy[192]/energy[0]),
                energy_fraction_after_one_second=float(energy[384]/energy[0]),
                energy_fraction_after_two_seconds=float(energy[-1]/energy[0]),maximum_energy_rise_J=float(max(0.,np.diff(energy).max())),
                method='Blade bending alone. Release from static equilibrium under a normal load in the production modal basis; no further external work. Dynamics use the actual 384 Hz solver. This is an isolated material check.')
    out=HERE/'results';out.mkdir(exist_ok=True)
    (out/'leaf_recovery.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(out/'leaf_recovery.npz',time=t,energy=energy,displacement=disp)
    print(json.dumps(report))


if __name__=='__main__':run()
