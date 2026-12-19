"""Static load comparison on a fixed material patch of the production reduced shell."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import numpy as np
from dynamics.lotus_contact import HERE,LotusSystem,HUB_K,HUB_KR,SHEET_KG_M2,TENSION_N_M,BENDING_NM
from dynamics.bunny_contact import figurine_masses


def run(out,resolution=None):
    leaf=LotusSystem(resolution=resolution);rest=leaf.paint_state()['vertices']
    rho=np.exp(-.5*((leaf.rest[:,:2]-[.58,.10])**2).sum(1)/.072**2)*leaf.mass
    rho/=rho.sum();point=rho@rest
    actor_mass=figurine_masses()[0]
    trials=[]
    p=rho@leaf.B
    for factor in (.5,1.,2.):
        force=-9.81*actor_mass*factor
        dq=p*force/leaf.eig
        z_hub=force/HUB_K[2]
        arm=point-leaf.hub
        moment=np.cross(arm,np.array([0.,0.,force]))
        angle=moment/HUB_KR
        rotational_z=np.cross(angle,arm)[2]
        tissue_z=float(p@dq)
        trials.append(dict(applied_mass_kg=actor_mass*factor,vertical_load_N=-force,blade_deflection_m=-tissue_z,
                           petiole_translation_m=-z_hub,petiole_rotation_contribution_m=-rotational_z,
                           total_deflection_m=float(-(tissue_z+z_hub+rotational_z)),
                           blade_equilibrium_max_residual=float(abs(leaf.eig*dq-p*force).max())))
    info=dict(test='Quasistatic linearization of the same force and stiffness terms used in the integrated dynamic blade and petiole. All three loads share the same distributed 72 mm-radius patch.',
              point_world_m=point.tolist(),blade_area_m2=leaf.material_description()['triangulated_surface_area_m2'],blade_wet_mass_kg=float(leaf.mass.sum()),
              material=leaf.material_description(),
              blade_equivalent_bending_rigidity_Nm=BENDING_NM,membrane_tension_N_m=TENSION_N_M,
              measured_mass_deflection=trials)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(info,indent=2),encoding='utf8');print(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'results/lotus_load_test.json')
    p.add_argument('--resolution',nargs=2,type=int,metavar=('RADIAL','ANGULAR'))
    a=p.parse_args();run(a.output,a.resolution)
