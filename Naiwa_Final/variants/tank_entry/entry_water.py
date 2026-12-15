"""Free-surface PIC/FLIP in a closed-sided tank, coupled to a tilting body.

The MAC pressure and particle-grid transfers are shared with the project solver.
This version uses moving six-DOF solid boundaries, reflects at every tank wall,
and exports the entire unsliced three-dimensional water-air interface.
"""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from impact_water import LocalWater
from impact_mesh import _march, _taubin


@ti.data_oriented
class Tank(LocalWater):
    def __init__(self, dx, centers, radii, seed=413):
        self.dx = dx
        self.wet_xy = np.rint(np.array([5.4, 4.14]) / dx).astype(int)
        self.extent = self.wet_xy * dx
        self.bottom = -1.35
        self.lo = np.r_[-self.extent / 2 - dx, self.bottom - dx]
        self.shape = tuple(map(int, [*list(self.wet_xy + 2), math.ceil(4.15 / dx) + 1]))
        self.dx_origin = ti.Vector(self.lo.tolist())
        self.size = ti.Vector(list(self.shape))
        self.cell = ti.field(ti.i32, shape=self.shape)
        self.vel = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.old = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.weight = ti.Vector.field(3, ti.f32, shape=self.shape)
        self.div = ti.field(ti.f32, shape=self.shape)
        self.pressure = ti.field(ti.f32, shape=self.shape)
        self.scratch = ti.field(ti.f32, shape=self.shape)
        self.hull_enable = ti.field(ti.i32, shape=())
        self.origin = ti.Vector.field(3, ti.f32, shape=())
        self.com = ti.Vector.field(3, ti.f32, shape=())
        self.linear = ti.Vector.field(3, ti.f32, shape=())
        self.angular = ti.Vector.field(3, ti.f32, shape=())
        self.rotation = ti.Matrix.field(3, 3, ti.f32, shape=())
        self.parts = len(centers)
        self.centers = ti.Vector.field(3, ti.f32, shape=self.parts)
        self.inverse_radii = ti.Vector.field(3, ti.f32, shape=self.parts)
        self.centers.from_numpy(np.asarray(centers, np.float32))
        self.inverse_radii.from_numpy(np.ascontiguousarray(1 / np.asarray(radii, np.float32)))
        self.bounds_lo = ti.Vector(np.min(centers-radii,axis=0).tolist())
        self.bounds_hi = ti.Vector(np.max(centers+radii,axis=0).tolist())
        self.spacing = dx/1.78
        # Exactly uniform columns at rest, including half-cells at the four walls.
        counts = np.rint(np.r_[self.extent,-self.bottom]/self.spacing).astype(int)
        lower = np.r_[-self.extent/2,self.bottom]
        actual = np.r_[self.extent,-self.bottom]/counts
        xyz = [lower[k]+(np.arange(n,dtype=np.float32)+.5)*actual[k] for k,n in enumerate(counts)]
        markers = np.stack(np.meshgrid(*xyz,indexing='ij'),axis=-1).reshape(-1,3).astype(np.float32)
        rng = np.random.default_rng(seed)
        markers += (rng.random(markers.shape,dtype=np.float32) - .5)*.16*actual
        self.n = len(markers)
        self.particle_volume = float(actual.prod())
        self.p = ti.Vector.field(3, ti.f32, shape=self.n)
        self.v = ti.Vector.field(3, ti.f32, shape=self.n)
        self.p.from_numpy(markers)
        self.x = -self.extent[0]/2 + (np.arange(self.wet_xy[0])+.5)*dx
        self.y = -self.extent[1]/2 + (np.arange(self.wet_xy[1])+.5)*dx

    @ti.func
    def body_sdf(self, p):
        R = self.rotation[None]
        local = R.transpose() @ (p - self.origin[None])
        d = 1.e4
        normal = ti.Vector([0.,0.,1.])
        if (local>self.bounds_lo-.04).all() and (local<self.bounds_hi+.04).all():
            for k in range(self.parts):
                q = (local - self.centers[k])*self.inverse_radii[k]
                grad = q*self.inverse_radii[k]
                length = ti.max(1.e-6,grad.norm())
                s = (q.dot(q)-1.)/(length*(1+1/ti.max(1.e-4,q.norm())))
                if s < d:
                    d = s
                    normal = R @ (grad/length)
        return d, normal

    @ti.func
    def hull(self,p):
        d,n = self.body_sdf(p)
        return d,n,0.

    @ti.func
    def solid_velocity(self,p):
        return self.linear[None] + self.angular[None].cross(p-self.com[None])

    @ti.kernel
    def grid_forces(self,dt:ti.f32,gravity:ti.f32):
        for I in ti.grouped(self.cell):
            for d in ti.static(range(3)):
                v = self.vel[I][d]/ti.max(1.e-9,self.weight[I][d])
                self.old[I][d] = v
                a,b = self.kind(I-ti.Vector.unit(3,d)),self.cell[I]
                if d==2 and (a==1 or b==1):
                    v -= dt*gravity
                if a==3 or b==3:
                    v = 0.
                elif a==2 or b==2:
                    face=self.dx_origin+(I+self.face_offset(d))*self.dx
                    v=self.solid_velocity(face)[d]
                self.vel[I][d]=v

    @ti.kernel
    def advect(self,dt:ti.f32):
        for j in self.p:
            x=self.p[j]
            q=(x-self.dx_origin)/self.dx
            pic=ti.Vector.zero(ti.f32,3)
            dv=ti.Vector.zero(ti.f32,3)
            for d in ti.static(range(3)):
                g=q-self.face_offset(d)
                base=ti.cast(ti.floor(g),ti.i32)
                f=g-base
                total=0.
                for a,b,c in ti.static(ti.ndrange(2,2,2)):
                    I=base+ti.Vector([a,b,c])
                    if self.inside(I) and self.weight[I][d]>1.e-5:
                        w=(f[0] if a else 1.-f[0])*(f[1] if b else 1.-f[1])*(f[2] if c else 1.-f[2])
                        total+=w
                        pic[d]+=w*self.vel[I][d]
                        dv[d]+=w*(self.vel[I][d]-self.old[I][d])
                if total>1.e-6:
                    pic[d]/=total
                    dv[d]/=total
                else:
                    pic[d]=self.v[j][d]
            v=.956*(self.v[j]+dv)+.044*pic
            x+=dt*v
            if self.hull_enable[None]:
                for _ in ti.static(range(2)):
                    dist,n=self.body_sdf(x)
                    if dist<0.:
                        x-=dist*n
                        v-=ti.min(0.,(v-self.solid_velocity(x)).dot(n))*n
            for d in ti.static(range(3)):
                low=self.dx_origin[d]+1.002*self.dx
                if x[d]<low:
                    x[d]=low
                    v[d]=ti.max(0.,v[d])
                if d<2:
                    high=self.dx_origin[d]+(self.size[d]-1.002)*self.dx
                    if x[d]>high:
                        x[d]=high
                        v[d]=ti.min(0.,v[d])
            self.p[j],self.v[j]=x,v

    def set_pose(self, body):
        self.hull_enable[None] = int(body is not None)
        if body is None:
            return
        pos, q = body.pose()
        w,x,y,z = q
        self.rotation[None] = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        self.origin[None],self.com[None]=pos,body.center_of_mass
        self.linear[None],self.angular[None]=body.velocity,body.omega

    def surface_gauge(self):
        # Measure the top of vertically contiguous cells; flying droplets and
        # the interior of the moving solid are excluded from the hydrostatic fit.
        cell=self.cell.to_numpy()[1:-1,1:-1,1:]
        wet=(cell==1)
        first_air=np.argmax(~wet,axis=2)
        return self.bottom+first_air*self.dx


def extrapolate_incident_surface(sim, raw, body):
    # Fit a gently varying incident surface to surrounding wet columns. Using
    # an exposed wall of the cavity as the waterline would double-count splash.
    pos,_=body.pose()
    xx,yy=np.meshgrid(sim.x-pos[0],sim.y-pos[1],indexing='ij')
    annulus=(xx/.83)**2+(yy/1.16)**2
    mask=(annulus>1.22)&(annulus<2.6)&(raw>sim.bottom+.35)
    cols=np.stack((np.ones(mask.sum()),xx[mask],yy[mask]),axis=1)
    values=raw[mask]
    if len(values)<10:
        return lambda xy: np.zeros(len(xy))
    fit=np.linalg.lstsq(cols,values,rcond=None)[0]
    resid=values-cols@fit
    keep=abs(resid-np.median(resid))<max(.06,2.5*np.median(abs(resid-np.median(resid))))
    if keep.sum()>6:
        fit=np.linalg.lstsq(cols[keep],values[keep],rcond=None)[0]
    return lambda xy: fit[0]+(xy[:,:2]-pos[:2])@fit[1:]


@ti.data_oriented
class ReconstructionGrid:
    def __init__(self,sim):
        self.sim=sim
        self.step=sim.dx*2/3
        self.origin=np.r_[-sim.extent/2,sim.bottom]
        self.counts=np.r_[np.round(sim.extent/self.step).astype(int)+1,math.ceil(4.16/self.step)+1].astype(int)
        self.grid=ti.field(ti.f32,shape=tuple(map(int,self.counts)))
        self.start=ti.Vector(self.origin.tolist())
        self.dims=ti.Vector(self.counts.tolist())

    @ti.kernel
    def splat(self):
        for j in self.sim.p:
            grid_coord=(self.sim.p[j]-self.start)/self.step
            corner=ti.cast(ti.floor(grid_coord),ti.i32)
            f=grid_coord-corner
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                ind=corner+ti.Vector([a,b,c])
                if (ind>=0).all() and (ind<self.dims).all():
                    w=(f[0] if a else 1.-f[0])*(f[1] if b else 1.-f[1])*(f[2] if c else 1.-f[2])
                    ti.atomic_add(self.grid[ind],w)

    def sample(self):
        self.grid.fill(0.)
        self.splat()
        g=self.grid.to_numpy()
        # Mirror the quadrature across each rigid wall; the isosurface can meet
        # the wall without losing half its kernel support at a solid boundary.
        g[0,:,:]*=2.;g[-1,:,:]*=2.;g[:,0,:]*=2.;g[:,-1,:]*=2.;g[:,:,0]*=2.
        g*=self.sim.particle_volume/self.step**3
        valid=np.where(g.max(axis=(0,1))>0.)[0]
        if not len(valid) or valid[-1]+2>=g.shape[2]:
            raise RuntimeError('Droplets left the allocated air grid, extend the vertical domain.')
        return g[:,:,:valid[-1]+3]


def write_npz(path,**arrays):
    temp=path.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


def solve(output,dx=.045,duration=4.,fps=24,substeps=8):
    from body_entry import TankBody
    started=time.monotonic()
    ti.init(arch=ti.cuda,default_fp=ti.f32,enable_fallback=False,offline_cache=False,kernel_profiler=True)
    body=TankBody(); geo=body.sample_geometry()
    sim=Tank(dx,*geo); volume=ReconstructionGrid(sim)
    dt=1/(fps*substeps)
    z=sim.lo[2]+(np.arange(sim.shape[2])+.5)*dx
    warm=np.maximum(-z/dx,0.)*body.gravity*dt
    initial=np.ascontiguousarray(np.broadcast_to(warm,sim.shape),dtype=np.float32)
    sim.pressure.from_numpy(initial);sim.scratch.from_numpy(initial)
    output.mkdir(parents=True,exist_ok=True)
    densities=output/'.density';densities.mkdir(exist_ok=True)
    zero=lambda xy: np.zeros(len(xy))
    surface=zero
    frames=round(duration*fps)+1
    pose_data={k:[] for k in ('time','position','quaternion','velocity','angular_velocity','roll_deg',
               'pitch_deg','immersed_volume','hull_bottom','measured_level_at_body','water_force','water_torque')}
    entries=[]; wave_data=[]; active=False; initial_calm=None
    meta=dict(dx=dx,mesh_spacing=volume.step,mesh_origin=volume.origin.tolist(),tank_half_extents=(sim.extent/2).tolist(),
        bottom=sim.bottom,marker_volume=sim.particle_volume,particles=sim.n,grid=list(sim.shape),
        marker_spacing=sim.spacing,fps=fps,duration=duration,frames=frames,substeps=substeps,pressure_iterations=52,
        gpu=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
        coupling='Hydrostatics and drag on distributed submerged volumes sample a robust incident elevation plane fitted to the simulated nearby free surface. The rigid motion sets full linear plus angular solid face velocities in the projected 3D FLIP grid. Local pressure traction is not fed back directly. All tank walls are impermeable.')
    (densities/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('3D water',sim.n,'markers',meta['gpu'],'frames',frames,flush=True)
    for f in range(frames):
        for s in range(substeps if f else 0):
            body.step(dt,surface_height=surface)
            if not active and body.hull_bottom()<.16:
                active=True
            if active:
                sim.set_pose(body)
                sim.advance(dt,body.gravity,meta['pressure_iterations'])
        pos,q=body.pose();tilt=body.tilt(); tm=f/fps
        if active:
            raw=sim.surface_gauge()
            surface=extrapolate_incident_surface(sim,raw,body)
        else:
            raw=np.zeros(tuple(sim.wet_xy))
        wave_data.append(raw.astype(np.float32))
        for k,v in zip(pose_data,(tm,pos,q,body.velocity,body.omega,*tilt,body.immersed_volume,
                                    body.hull_bottom(),surface(pos[None,:2])[0],body.last_water_force,body.last_water_torque)):
            pose_data[k].append(np.array(v,copy=True))
        if not active and initial_calm is not None:
            source=initial_calm
        else:
            data=volume.sample()
            # PNG-like quantization of *density* for compact handoff. Values
            # around the chosen 0.45 isovalue have resolution 1/255.
            values=np.clip(np.rint(data*255),0,255).astype(np.uint8)
            source=f'D{f:04d}.npz'
            write_npz(densities/source,density=values)
            if not active:
                initial_calm=source
        entries.append({'index':f,'time':tm,'density':source})
        (densities/'frames.json').write_text(json.dumps(entries),encoding='utf8')
        if f%8==0:
            print(f'water frame {f+1}/{frames} at {tm:.3f}s elapsed {time.monotonic()-started:.1f}s',flush=True)
    pose_data={k:np.stack(v) for k,v in pose_data.items()}
    pose_data.update(ellipsoid_centers=geo[0],ellipsoid_radii=geo[1])
    write_npz(output/'body_coupled.npz',**pose_data)
    write_npz(output/'water_gauges.npz',x=sim.x,y=sim.y,time=pose_data['time'],height=np.stack(wave_data))
    meta['solve_seconds']=time.monotonic()-started
    (densities/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('finished coupled solve',meta['solve_seconds'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=HERE/'cache/water')
    cli.add_argument('--dx',type=float,default=.045)
    cli.add_argument('--seconds',type=float,default=4.)
    cli.add_argument('--substeps',type=int,default=8)
    args=cli.parse_args()
    solve(args.output,args.dx,args.seconds,substeps=args.substeps)
