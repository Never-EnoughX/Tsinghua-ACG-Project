"""Hydrostatic integration and a free vertical release of the production scan in the FLIP tank."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time

import numpy as np
import taichi as ti

from fluid.belly_fluid import BellyMap
from dynamics.bunny_contact import RADII, figurine_masses, unit_scan_volume
from fluid.replay_entry_water import HERE, TankBody, cuda, finish_cuda
from fluid.rotating_water_solids import RotatingTank


DT = 1.0 / 192.0
G = 9.81


@ti.kernel
def fill_resting_cells(sim: ti.template()):
    for I in ti.grouped(sim.cell):
        z = sim.dx_origin[2] + (I[2] + 0.5) * sim.dx
        sim.cell[I] = ti.cast(z < 0.0, ti.i32)


@ti.kernel
def exclude_initial_solid_interior(sim: ti.template()) -> ti.i32:
    excluded = 0
    for i in sim.p:
        d, n, j = sim.nearest_rabbit(sim.p[i])
        if j >= 0 and d < 0.:
            sim.exit_side[i] = 1
            excluded += 1
    return excluded


def run(seconds, job):
    cuda()
    g = dict(np.load(HERE / 'cache/geometry/skin_sdf.npz'))
    scan = dict(np.load(HERE / 'cache/bunny_fluid_skin.npz'))
    sim = RotatingTank(.045, g, 2.16, 1.35, BellyMap(HERE/'cache/pressure_predictor.npz',g), scan, RADII)
    # Moving the other solid away keeps the diagnostic water scene isolated.
    body = TankBody()
    body.center_of_mass[:] = 20.
    body.velocity[:] = 0.
    body.omega[:] = 0.
    sim.set_pose(body)
    interior = np.argwhere(scan['sdf'] < 0) * float(scan['spacing']) + scan['origin']
    local_com = interior.mean(0)
    levels = np.sort((interior[:,2]-local_com[2])*RADII[0])
    mass, vol = float(figurine_masses()[0]), float(unit_scan_volume()*RADII[0]**3)
    center = np.zeros((5,3))
    velocity = np.zeros_like(center)
    identity = np.repeat(np.eye(3)[None,:,:],5,axis=0)
    visible = np.arange(5)==0
    def pose(x, y, z, vz):
        center[0] = x,y,z
        velocity[0,2] = vz
        sim.upload_rabbits(center-local_com*RADII[:,None],center,velocity,np.zeros_like(center),identity,visible)
    def read_traction():
        sim.impulse.fill(0.)
        sim.moment.fill(0.)
        sim.faces_wet.fill(0)
        sim.sample_rabbit_pressure(G*DT)
        return sim.impulse.to_numpy()[0]/DT
    nz = sim.lo[2]+(np.arange(sim.shape[2])+.5)*sim.dx
    pressure = np.ascontiguousarray(np.broadcast_to(np.maximum(-nz/sim.dx,0)*G*DT,sim.shape),dtype='f')
    sim.pressure.from_numpy(pressure)
    sim.scratch.from_numpy(pressure)
    hydro = []
    for z in [-.4,-.10,-.03,.0,.06]:
        for x,y in [(0.,0.),(.008,.017),(.022,.011),(.031,.039)]:
            pose(x,y,z,0.)
            fill_resting_cells(sim)
            sim.classify()
            force=read_traction()
            ideal=1000.*G*vol*np.searchsorted(levels,-z)/len(levels)
            hydro.append(dict(z=z,x=x,y=y,force=force.tolist(),ideal_N=ideal))
    result = dict(dx=sim.dx,dt=DT,markers=sim.n,shape=sim.shape,radius=float(RADII[0]),mass_kg=mass,
        external_volume_m3=vol,fully_immersed_ideal_N=1000.*G*vol,gravity_N=G*mass,
        device=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
        hydrostatic_quadrature=hydro,vertical_release='No horizontal or angular DOFs in this calibration. Vertical motion receives only weight and the previous FLIP face-pressure impulse. Full production actor has six DOFs.')
    out=HERE/'results';out.mkdir(exist_ok=True)
    report=out/f'buoyancy_{job}.json'
    report.write_text(json.dumps(result,indent=2),encoding='utf8')
    print('Static hydro sample',[(h['z'],round(h['force'][2],2),round(h['ideal_N'],2)) for h in hydro[::4]],flush=True)
    z,vz=-.35,-.55
    if job=='drop':
        z,vz=.40,-1.25
    x,y=.137,.052
    pose(x,y,z,vz)
    result['markers_omitted_in_initial_body_volume']=exclude_initial_solid_interior(sim)
    # Calculate the t=0 fluid support in the resting initialized tank.
    fill_resting_cells(sim); sim.classify()
    force=read_traction()
    ring=(sim.x[:,None]-x)**2+(sim.y[None,:]-y)**2
    mask=(ring>.31**2)&(ring<.56**2)
    data=[]
    t0=time.monotonic()
    for n in range(1,round(seconds/DT)+1):
        vz += DT*(force[2]/mass-G)
        z += DT*vz
        pose(x,y,z,vz)
        sim.sim_time[None] = n*DT
        sim.advance(DT,G,52)
        force=read_traction()
        if not np.isfinite(z+vz+sum(force)) or abs(vz)>12:
            raise ArithmeticError(f'Failed vertical pressure integration at step {n}: {z}, {vz}, {force}')
        if n%8==0:
            gauge = sim.surface_gauge()
            level=float(np.median(gauge[mask]))
            wet=np.searchsorted(levels,level-z)/len(levels)
            data.append([n*DT,z,vz,level,wet,*force])
            if n%96==0:print(f'{job} t{n*DT:.2f} z{z:.4f} vz{vz:.4f} wet{wet:.3f} Fz{force[2]:.2f}',flush=True)
    d=np.asarray(data)
    result.update(wall_seconds=time.monotonic()-t0,columns=['time','z_com','vz','local_water_level','wet_volume_fraction','pressure_x_N','pressure_y_N','pressure_z_N'],
        trajectory=d.tolist(),min_z=float(d[:,1].min()),peak_submerged=float(d[:,4].max()),final_z=float(d[-1,1]),final_fraction=float(d[-1,4]),
        final_half_second_mean_pressure_N=float(d[-12:,7].mean()),final_half_second_mean_vz=float(d[-12:,2].mean()))
    report.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(report,flush=True)
    finish_cuda()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seconds',type=float,default=3.)
    cli.add_argument('--job',choices=('rise','drop'),default='rise')
    args=cli.parse_args()
    run(args.seconds,args.job)
