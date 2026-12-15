"""Full-tank 3D PIC/FLIP with the actual visual-mesh union as the moving wall."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import taichi as ti

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'tank_entry'))
from tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT,GLASS_THICKNESS,GALLERY_FLOOR,SIDE_NAMES
from entry_water import Tank as OldTank, ReconstructionGrid as OldReconstructionGrid, extrapolate_incident_surface, write_npz

@ti.data_oriented
class Tank(OldTank):
    def __init__(self, dx, geometry, depth, air_top, seed=413):
        self.dx = dx
        self.wet_xy = np.rint(np.array([2*HALF_X, 2*HALF_Y]) / dx).astype(int)
        self.extent = self.wet_xy * dx
        self.bottom = -depth
        self.air_top = air_top
        self.lo = np.r_[-self.extent / 2 - dx, self.bottom - dx]
        self.shape = tuple(map(int, [*list(self.wet_xy + 2), math.ceil((air_top+depth) / dx) + 2]))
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
        signed=np.ascontiguousarray(geometry['sdf'],dtype=np.float32)
        self.spacing_sdf=float(geometry['spacing'])
        self.sdf_origin=ti.Vector(geometry['origin'].tolist())
        self.sdf_shape=ti.Vector(list(signed.shape))
        self.sdf=ti.field(ti.f32,shape=signed.shape)
        self.sdf.from_numpy(signed)
        self.hist=ti.field(ti.f32,shape=12)
        self.hist.fill(-100.)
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
        self.exit_side=ti.field(ti.i32,shape=self.n)
        self.exit_state=ti.Vector.field(7,ti.f32,shape=self.n)
        self.sim_time=ti.field(ti.f32,shape=())
        self.marker_radius=(3*self.particle_volume/(4*np.pi))**(1/3)
        self.p.from_numpy(markers)
        self.x = -self.extent[0]/2 + (np.arange(self.wet_xy[0])+.5)*dx
        self.y = -self.extent[1]/2 + (np.arange(self.wet_xy[1])+.5)*dx

    @ti.func
    def body_sdf(self,p):
        R=self.rotation[None]
        local=R.transpose()@(p-self.origin[None])
        cell=(local-self.sdf_origin)/self.spacing_sdf
        base=ti.cast(ti.floor(cell),ti.i32)
        d=1.e3
        normal=ti.Vector([0.,0.,1.])
        if (base>=0).all() and (base<self.sdf_shape-1).all():
            f=cell-base
            d=0.
            grad=ti.Vector.zero(ti.f32,3)
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                xx=f[0] if a else 1.-f[0]; yy=f[1] if b else 1.-f[1]; zz=f[2] if c else 1.-f[2]
                val=self.sdf[base+ti.Vector([a,b,c])]
                d+=val*xx*yy*zz
                grad+=val*ti.Vector([(1 if a else -1)*yy*zz,xx*(1 if b else -1)*zz,xx*yy*(1 if c else -1)])
            normal=R@grad.normalized(1.e-10)
        return d,normal

    @ti.kernel
    def transfer_to_grid(self):
        for p in self.p:
            if self.exit_side[p]: continue
            q = (self.p[p] - self.dx_origin) / self.dx
            cell = ti.cast(ti.floor(q), ti.i32)
            if self.inside(cell):
                self.cell[cell] = 1
            for d in ti.static(range(3)):
                g = q - self.face_offset(d)
                base = ti.cast(ti.floor(g), ti.i32)
                f = g - base
                for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
                    bit = ti.Vector([i, j, k])
                    I = base + bit
                    if self.inside(I):
                        w = (
                            (1 - f[0] if i == 0 else f[0])
                            * (1 - f[1] if j == 0 else f[1])
                            * (1 - f[2] if k == 0 else f[2])
                        )
                        ti.atomic_add(self.weight[I][d], w)
                        ti.atomic_add(self.vel[I][d], w * self.v[p][d])

    @ti.kernel
    def classify(self):
        for I in ti.grouped(self.cell):
            center = self.dx_origin + (I + 0.5) * self.dx
            if self.hull_enable[None]:
                dist, n, vz = self.hull(center)
                if dist < 0.0:
                    self.cell[I] = 2
            if self.fixed_cell(I):
                self.cell[I]=3

    @ti.func
    def fixed_cell(self,I):
        z=self.dx_origin[2]+(I[2]+.5)*self.dx
        return (I[2]<1 or (I[0]<1 and z<=RIM_HEIGHT) or (I[1]<1 and z<=RIM_HEIGHT)
                or (I[0]>=self.size[0]-1 and z<=RIM_HEIGHT) or (I[1]>=self.size[1]-1 and z<=RIM_HEIGHT))

    @ti.func
    def kind(self,I):
        k=0
        if self.inside(I):
            k=self.cell[I]
        elif self.fixed_cell(I):
            k=3
        return k

    @ti.kernel
    def advect(self,dt:ti.f32):
        for j in self.p:
            if self.exit_side[j]:continue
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
            prev=self.p[j]
            low_z=self.bottom+.002*self.dx
            if x[2]<low_z:
                x[2]=low_z
                v[2]=ti.max(0.,v[2])
            free_t=2.
            free_side=0
            for d in ti.static(range(2)):
                for side in ti.static((-1,1)):
                    boundary=side*(-self.dx_origin[d]-self.dx)
                    if side*(x[d]-boundary)>0.:
                        frac=ti.min(1.,ti.max(0.,(boundary-prev[d])/(x[d]-prev[d]+1.e-16)))
                        cross_z=prev[2]+frac*(x[2]-prev[2])
                        rim=RIM_HEIGHT
                        if cross_z>rim+self.marker_radius:
                            if frac<free_t:
                                free_t=frac
                                free_side=1+2*d+ti.cast(side>0,ti.i32)
                        else:
                            x[d]=boundary-side*.002*self.dx
                            if side*v[d]>0.:v[d]=0.
            if free_side>0:
                cross=prev+free_t*(x-prev)
                self.exit_side[j]=free_side
                self.exit_state[j]=ti.Vector([self.sim_time[None]-(1.-free_t)*dt,cross[0],cross[1],cross[2],v[0],v[1],v[2]])
            self.p[j],self.v[j]=x,v

    @ti.func
    def track_max(self,index,value):
        if value>self.hist[index]:
            ti.atomic_max(self.hist[index],value)

    @ti.kernel
    def record_limits(self):
        for j in self.p:
            if self.exit_side[j]:continue
            p=self.p[j]
            edge_x=-(self.dx_origin[0]+self.dx)-ti.abs(p[0])
            edge_y=-(self.dx_origin[1]+self.dx)-ti.abs(p[1])
            if edge_x<self.dx*1.6:
                self.track_max(0 if p[0]<0 else 1,p[2])
            if edge_y<self.dx*1.6:
                self.track_max(2 if p[1]<0 else 3,p[2])
            if ti.max(edge_x,edge_y)<1.6*self.dx:
                self.track_max(4+ti.cast(p[0]>0,ti.i32)+2*ti.cast(p[1]>0,ti.i32),p[2])
            self.track_max(8,p[2])
            self.track_max(9,self.bottom-p[2])
            self.track_max(10,-edge_x)
            self.track_max(11,-edge_y)

@ti.data_oriented
class ReconstructionGrid(OldReconstructionGrid):
    def __init__(self,sim):
        self.sim=sim
        self.step=sim.dx*2/3
        self.origin=np.r_[-sim.extent/2,sim.bottom]
        self.counts=np.r_[np.round(sim.extent/self.step).astype(int)+1,math.ceil((sim.air_top-sim.bottom)/self.step)+1].astype(int)
        self.grid=ti.field(ti.f32,shape=tuple(map(int,self.counts)))
        self.start=ti.Vector(self.origin.tolist())
        self.dims=ti.Vector(self.counts.tolist())
    @ti.kernel
    def splat(self):
        for j in self.sim.p:
            if self.sim.exit_side[j]:continue
            grid_coord=(self.sim.p[j]-self.start)/self.step
            corner=ti.cast(ti.floor(grid_coord),ti.i32)
            f=grid_coord-corner
            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                ind=corner+ti.Vector([a,b,c])
                if (ind>=0).all() and (ind<self.dims).all():
                    w=(f[0] if a else 1.-f[0])*(f[1] if b else 1.-f[1])*(f[2] if c else 1.-f[2])
                    ti.atomic_add(self.grid[ind],w)


def solve(output,dx=.045,duration=6.,fps=24,substeps=8,depth=-BOTTOM,air_top=9.0,probe=False):
    from body_deep import TankBody
    started=time.monotonic()
    ti.init(arch=ti.cuda,default_fp=ti.f32,enable_fallback=False,offline_cache=False,kernel_profiler=True)
    body=TankBody()
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as field:
        sim=Tank(dx,field,depth,air_top)
    volume=ReconstructionGrid(sim)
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
               'pitch_deg','immersed_volume','hull_bottom','measured_level_at_body','water_force','water_torque','incident_plane')}
    entries=[]; wave_data=[]; active=False; initial_calm=None
    meta=dict(dx=dx,mesh_spacing=volume.step,mesh_origin=volume.origin.tolist(),tank_half_extents=(sim.extent/2).tolist(),
        bottom=sim.bottom,marker_volume=sim.particle_volume,particles=sim.n,grid=list(sim.shape),
        marker_spacing=sim.spacing,fps=fps,duration=duration,frames=frames,substeps=substeps,pressure_iterations=52,
        density_ratio=body.density_ratio,solid='Actual OBJ union signed distance, imported in belly-up reference coordinates',
        recording_air_top=air_top,gpu=ti.lang.impl.get_runtime().prog.get_kernel_profiler_device_name(),
        coupling='Hydrostatics and drag on distributed submerged volumes sample a robust incident elevation plane fitted to the simulated nearby free surface. The rigid motion sets full linear plus angular solid face velocities in the projected 3D FLIP grid. Local pressure traction is not fed back directly. All tank walls are impermeable.')
    (densities/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('3D water',sim.n,'markers',meta['gpu'],'frames',frames,flush=True)
    for f in range(frames):
        for s in range(substeps if f else 0):
            body.step(dt,surface_height=surface)
            if not active and body.hull_bottom()<.16:
                active=True
            if active:
                sim.sim_time[None]=(f-1)/fps+(s+1)*dt
                sim.set_pose(body)
                sim.advance(dt,body.gravity,meta['pressure_iterations'])
                sim.record_limits()
        pos,q=body.pose();tilt=body.tilt(); tm=f/fps
        if active:
            raw=sim.surface_gauge()
            surface=extrapolate_incident_surface(sim,raw,body)
        else:
            raw=np.zeros(tuple(sim.wet_xy))
        wave_data.append(raw.astype(np.float32))
        levels=surface(np.array([[0.,0.],[1.,0.],[0.,1.]]))
        plane=np.array([levels[0],levels[1]-levels[0],levels[2]-levels[0]])
        for k,v in zip(pose_data,(tm,pos,q,body.velocity,body.omega,*tilt,body.immersed_volume,
                                    body.hull_bottom(),surface(pos[None,:2])[0],body.last_water_force,body.last_water_torque,plane)):
            pose_data[k].append(np.array(v,copy=True))
        if probe:
            source=''
        elif not active and initial_calm is not None:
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
        entries.append({'index':f,'time':tm,'density':source,'position':pos.tolist(),'quat':q.tolist(),'level':float(surface(pos[None,:2])[0])})
        (densities/'frames.json').write_text(json.dumps(entries),encoding='utf8')
        if f%8==0:
            print(f'water frame {f+1}/{frames} at {tm:.3f}s elapsed {time.monotonic()-started:.1f}s',flush=True)
    event_side=sim.exit_side.to_numpy()
    ids=np.flatnonzero(event_side)
    events=sim.exit_state.to_numpy()[ids] if len(ids) else np.empty((0,7),np.float32)
    write_npz(output/'overflow.npz',ids=ids,side=event_side[ids],events=events,marker_radius=np.asarray(sim.marker_radius),gallery_floor=np.asarray(GALLERY_FLOOR))
    meta.update(wall_tops=dict.fromkeys(SIDE_NAMES,RIM_HEIGHT),wall_thickness=GLASS_THICKNESS,escaped_markers=len(ids),escaped_volume=len(ids)*sim.particle_volume,
               exterior_motion='A marker crossing a finite rim is removed from tank particle-grid transfers exactly once and follows gravity to the exterior gallery floor at z=-2.53.')
    pose_data={k:np.stack(v) for k,v in pose_data.items()}
    pose_data['volume']=np.array(body.volume)
    pose_data['immersed_fraction']=pose_data['immersed_volume']/body.volume
    write_npz(output/'body_coupled.npz',**pose_data)
    write_npz(output/'water_gauges.npz',x=sim.x,y=sim.y,time=pose_data['time'],height=np.stack(wave_data))
    meta['solve_seconds']=time.monotonic()-started
    meta['particle_boundary_limits']=dict(zip(('west_max_z','east_max_z','south_max_z','north_max_z','SW_max_z','SE_max_z','NW_max_z','NE_max_z','global_max_z','bottom_penetration','x_wall_penetration','y_wall_penetration'),map(float,sim.hist.to_numpy())))
    if max(list(meta['particle_boundary_limits'].values())[-3:])>1e-5 or meta['particle_boundary_limits']['global_max_z']>air_top-.12:
        raise RuntimeError(f'Particle exceeded fluid domain: {meta}')
    (densities/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('finished coupled solve',meta['solve_seconds'],flush=True)
    try:
        ti.reset()
    except UnicodeDecodeError as err:
        # Taichi 1.7.4 decodes Windows' localized CUDA teardown text as UTF-8.
        # Kernel completion and disk writes were synchronized above.
        print('Localized Taichi driver shutdown:',err,flush=True)
        if sys.platform=='win32' and __name__=='__main__':
            # Taichi registers a second native shutdown at interpreter exit;
            # that hook retries the same failing CP936-to-UTF8 conversion.
            # Validate the completed run before bypassing only that hook.
            with np.load(output/'body_coupled.npz') as poses, np.load(output/'overflow.npz') as escaped:
                if len(poses['time'])!=frames or len(escaped['ids'])!=meta['escaped_markers']:
                    raise RuntimeError('Incomplete solver output before driver teardown') from err
            if not probe:
                for row in entries:
                    if not (densities/row['density']).is_file():raise FileNotFoundError(row['density'])
            sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=HERE/'cache/raw_low')
    cli.add_argument('--dx',type=float,default=.045)
    cli.add_argument('--seconds',type=float,default=6.)
    cli.add_argument('--substeps',type=int,default=8)
    cli.add_argument('--depth',type=float,default=-BOTTOM)
    cli.add_argument('--air-top',type=float,default=9.0)
    cli.add_argument('--probe',action='store_true')
    args=cli.parse_args()
    solve(args.output,args.dx,args.seconds,substeps=args.substeps,depth=args.depth,air_top=args.air_top,probe=args.probe)
