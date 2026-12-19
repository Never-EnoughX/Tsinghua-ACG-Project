"""Compare the same finite-element material, fixed loading patch and release initial condition at two resolutions."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import numpy as np
from dynamics.lotus_contact import HERE


def compare(coarse, fine, coarse_load, fine_load, output):
    results=[]
    for trial,load in ((coarse,coarse_load),(fine,fine_load)):
        static=json.loads(load.read_text(encoding='utf8'))
        with np.load(trial) as z:
            cloth=z['leaf_contact_log'];first=cloth[cloth[:,1]==0]
            results.append(dict(triangles=len(z['leaf_triangles']),nodes=len(z['leaf_rest_vertices']),
                                trial_sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),
                                static_sha256=hashlib.sha256(load.read_bytes()).hexdigest(),
                                blade_wet_mass_kg=static['blade_wet_mass_kg'],
                                support_load_kg=static['measured_mass_deflection'][1]['applied_mass_kg'],
                                static_deflection_m=static['measured_mass_deflection'][1]['total_deflection_m'],
                                first_toy_last_leaf_contact_s=float(first[-1,0]),
                                maximum_contact_bend_m=float(abs(first[:,13]).max())))
    a,b=results
    info=dict(meshes=results,relative_static_deflection_difference=(b['static_deflection_m']-a['static_deflection_m'])/a['static_deflection_m'],
              last_contact_time_difference_s=b['first_toy_last_leaf_contact_s']-a['first_toy_last_leaf_contact_s'],
              initial_release_world_xy=[-1.14,-.30],yaw_rad=.15,
              method='The same continuous leaf surface, clamped physical footprint, membrane tension, bending rigidity, conserved blade mass, petiole springs and closed Stanford shape at 384 mechanical steps per second; no frog or water in this fixture.')
    output.parent.mkdir(exist_ok=True,parents=True);output.write_text(json.dumps(info,indent=2),encoding='utf8');print(json.dumps(info,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for flag in ('coarse','fine','coarse_load','fine_load'):p.add_argument('--'+flag.replace('_','-'),type=Path,required=True)
    p.add_argument('--output',type=Path,default=HERE/'results/lotus_mesh_convergence.json')
    args=p.parse_args();compare(**vars(args))
