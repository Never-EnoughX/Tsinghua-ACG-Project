"""Impermeable MAC wall faces with even tangential and odd normal extensions."""
import taichi as ti

from fluid.water_deep import Tank as OriginalTank
from fluid.tank_bounds import RIM_HEIGHT
from fluid.stable_sums import StableTransfer,enabled


@ti.data_oriented
class SlipTank(OriginalTank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.wall_probe=ti.field(ti.f32,shape=(4,4))
        self.fast_pressure=True
        self.pressure_diagonal=ti.field(ti.f32,shape=self.shape)
        self.stable=enabled()
        self.reductions=StableTransfer(self) if self.stable else None

    def scatter_markers(self):
        if self.stable:
            self.reductions.scatter()
        else:
            self.transfer_to_grid()

    @ti.kernel
    def cache_pressure_stencil(self):
        for I in ti.grouped(self.cell):
            if self.cell[I]==1:
                den=0
                for axis in ti.static(range(3)):
                    for side in ti.static(range(2)):
                        den+=ti.cast(self.kind(I+(2*side-1)*ti.Vector.unit(3,axis))<2,ti.i32)
                self.pressure_diagonal[I]=ti.max(den,1)
            else:
                self.pressure_diagonal[I]=0.
                self.pressure[I]=0.;self.scratch[I]=0.

    @ti.kernel
    def jacobi_cached_stencil(self,src:ti.template(),dst:ti.template()):
        for I in ti.grouped(self.pressure_diagonal):
            if self.pressure_diagonal[I]>0.:
                total=0.
                for axis in ti.static(range(3)):
                    for side in ti.static(range(2)):
                        J=I+(2*side-1)*ti.Vector.unit(3,axis)
                        if J[axis]>=0 and J[axis]<self.size[axis]:total+=src[J]
                dst[I]=(total-self.div[I])/self.pressure_diagonal[I]

    def pressure_solve(self,iterations):
        if self.fast_pressure:
            self.cache_pressure_stencil()
        jacobi=self.jacobi_cached_stencil if self.fast_pressure else self.jacobi
        read,write=self.pressure,self.scratch
        for _ in range(iterations):
            jacobi(read,write)
            read,write=write,read
        return read

    @ti.kernel
    def wall_samples(self):
        for u,z in ti.ndrange(self.shape[0],self.shape[2]):
            for side in ti.static(range(4)):
                axis=ti.static(side//2);along=ti.static(1-side//2)
                wet=ti.Vector([1,1,z]);wet[axis]=1 if side%2==0 else self.size[axis]-2;wet[along]=u
                ghost=wet;ghost[axis]=0 if side%2==0 else self.size[axis]-1
                normal=wet
                if ti.static(side%2):normal[axis]+=1
                if 1<u<self.size[along]-2 and z>1 and self.dx_origin[2]+(z+.5)*self.dx<RIM_HEIGHT and self.cell[wet]==1:
                    ti.atomic_max(self.wall_probe[side,0],abs(self.vel[normal][axis]))
                    for d in ti.static(range(3)):
                        if ti.static(d!=axis):
                            ti.atomic_max(self.wall_probe[side,1],abs(self.vel[ghost][d]-self.vel[wet][d]))
                            ti.atomic_max(self.wall_probe[side,2],abs(self.vel[wet][d]))
                    ti.atomic_add(self.wall_probe[side,3],1.)

    def wall_diagnostics(self):
        if self.stable:self.reductions.check()
        self.wall_probe.fill(0.);self.wall_samples()
        return self.wall_probe.to_numpy()

    @ti.kernel
    def extend_slip_velocity(self):
        for I in ti.grouped(self.cell):
            if I[0]>1 and I[0]<self.size[0]-1 and I[1]>1 and I[1]<self.size[1]-1 and I[2]>1:
                continue
            for component in ti.static(range(3)):
                p=self.dx_origin+(I+self.face_offset(component))*self.dx
                ref=I;parity=1.;ghost=False;normal_boundary=False
                for axis in ti.static(range(3)):
                    if axis==2 or p[2]<=RIM_HEIGHT:
                        normal=ti.static(component==axis)
                        if normal:
                            if I[axis]==1 or (axis<2 and I[axis]==self.size[axis]-1):normal_boundary=True
                            if I[axis]==0:
                                ref[axis]=2;parity=-parity;ghost=True
                        else:
                            if I[axis]==0:ref[axis]=1;ghost=True
                            elif axis<2 and I[axis]==self.size[axis]-1:ref[axis]=self.size[axis]-2;ghost=True
                if ghost:
                    self.old[I][component]=parity*self.old[ref][component]
                    self.weight[I][component]=self.weight[ref][component]
                    self.vel[I][component]=parity*self.vel[ref][component]
                if normal_boundary:self.vel[I][component]=0.

    def advance(self,dt,g,iterations):
        self.reset_grid()
        self.scatter_markers()
        self.classify()
        self.grid_forces(dt,g)
        self.extend_slip_velocity()
        self.divergence()
        self.project(self.pressure_solve(iterations))
        self.extend_slip_velocity()
        self.advect(dt)
