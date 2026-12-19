"""Full-tank 3D PIC/FLIP with the actual visual-mesh union as the moving wall."""
import math
from pathlib import Path

import numpy as np
import taichi as ti
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT,GLASS_THICKNESS,GALLERY_FLOOR,SIDE_NAMES
from fluid.entry_water import Tank as BaseTank, ReconstructionGrid as BaseReconstructionGrid, extrapolate_incident_surface

@ti.data_oriented
class Tank(BaseTank):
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
class ReconstructionGrid(BaseReconstructionGrid):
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
