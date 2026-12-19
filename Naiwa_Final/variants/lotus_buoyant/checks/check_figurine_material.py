"""Compare fixed toy mass, mesh displacement, independent volumetric integration and hydrostatic load."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json
import numpy as np
from dynamics.bunny_contact import HERE,RADII,figurine_masses,unit_scan_volume
from dynamics.rotating_contact import scan_moments


def check():
    water_density=1000.
    gravity=9.81
    with np.load(HERE/'cache/bunny_fluid_skin.npz') as sdf:
        cells=np.argwhere(sdf['sdf']<0)
        step=float(sdf['spacing'])
        z=np.sort(sdf['origin'][2]+cells[:,2]*step)
    scan_path=HERE/'cache/scan_closed.npz'
    with np.load(scan_path) as scan:
        center,tensor=scan_moments(scan['vertices'],scan['faces'])
    rows=[]
    for j,(scale,mass) in enumerate(zip(RADII,figurine_masses())):
        volume=unit_scan_volume()*scale**3
        volume_grid=len(z)*(step*scale)**3
        ratio=mass/(water_density*volume_grid)
        if not 0<ratio<1 or abs(volume_grid/volume-1)>.004:
            raise ValueError('Mesh and fluid solid do not describe a buoyant figure of consistent volume')
        level=float(np.quantile(z,ratio))
        rows.append(dict(id=j+1,mass_kg=mass,mesh_displacement_m3=volume,
            sdf_displacement_m3=volume_grid,mean_density_kg_m3=mass/volume,
            weight_N=gravity*mass,full_immersion_static_net_up_N=gravity*(water_density*volume_grid-mass),
            theoretical_equilibrium_displaced_fraction=ratio,
            reference_upright_com_depth_m=(level-center[2])*scale,
            reference_upright_tip_above_water_m=(z[-1]-level)*scale,
            inertia_eigenvalues_kg_m2=np.linalg.eigvalsh(tensor*mass*scale**2).tolist()))
    output=dict(closed_scan_sha256=hashlib.sha256(scan_path.read_bytes()).hexdigest(),water_density_kg_m3=water_density,
                method='Signed tetrahedral volume of the closed, scaled Stanford scan and an independent count of inside SDF cells. Static freshwater reference; the floating pose and time-dependent pressure are measured by the coupled scene.',
                figures=rows)
    path=HERE/'results/figurine_material.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
    return output


if __name__=='__main__':
    print(json.dumps(check(),indent=2))
