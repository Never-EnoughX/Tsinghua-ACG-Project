"""Two-sided moving plant contact for PIC/FLIP markers, at the liquid substep rate."""
import numpy as np
import taichi as ti
from dynamics.lotus_geometry import topology,stem_rest
from fluid.stable_sums import fixed,UNIT

@ti.func
def clamp01(t):
    return ti.min(1.,ti.max(0.,t))

@ti.func
def nearest_weights(p,a,b,c):
    u=b-a;v=c-a;w=p-a
    uu=u.dot(u);uv=u.dot(v);vv=v.dot(v)
    v0=(w.dot(u)*vv-w.dot(v)*uv)/ti.max(uu*vv-uv*uv,1.e-15)
    v1=(w.dot(v)*uu-w.dot(u)*uv)/ti.max(uu*vv-uv*uv,1.e-15)
    bary=ti.Vector([1.-v0-v1,v0,v1])
    if bary.min()<0.:
        x=clamp01(w.dot(u)/ti.max(uu,1.e-12))
        z=clamp01(w.dot(v)/ti.max(vv,1.e-12))
        edge=c-b;y=clamp01((p-b).dot(edge)/ti.max(edge.dot(edge),1.e-12))
        best=(p-a-x*u).norm_sqr();bary=ti.Vector([1.-x,x,0.])
        if (p-a-z*v).norm_sqr()<best:
            best=(p-a-z*v).norm_sqr();bary=ti.Vector([1.-z,0.,z])
        if (p-b-y*edge).norm_sqr()<best:bary=ti.Vector([0.,1.-y,y])
    return bary

@ti.data_oriented
class PlantContact:
    # World-space hash grid. Triangles/segments occupy every overlapped bin
    # in the swept expanded bounds. The query follows the marker's whole path.
    cell=.09
    grid=(50,44,42)
    capacity=384
    def __init__(self,sim,initial):
        self.sim=sim
        self.lo=ti.Vector([-3.1,-2.1,.07])
        self.size=ti.Vector(list(self.grid))
        self.before=ti.Vector.field(3,ti.f32,shape=sim.n)
        _,tri,*_=topology();_,_,rad=stem_rest()
        self.nleaf=len(initial['vertices']);self.nt=len(tri)
        self.ns=len(rad);self.nparts=len(tri)+self.ns-1
        self.tri=ti.Vector.field(3,ti.i32,shape=self.nt);self.tri.from_numpy(tri.astype('i'))
        from rendering.plant_mesh import leaf_shell
        shell,_=leaf_shell(initial['vertices'],tri)
        thickness=np.linalg.norm(shell[:self.nleaf]-shell[self.nleaf:],axis=1)
        self.half=ti.field(ti.f32,shape=self.nt)
        self.half.from_numpy((.5*thickness[tri].mean(axis=1)).astype('f'))
        self.radius=ti.field(ti.f32,shape=self.ns);self.radius.from_numpy(rad.astype('f'))
        n=self.nleaf+self.ns
        self.xyz=ti.Vector.field(3,ti.f32,shape=n)
        self.previous=ti.Vector.field(3,ti.f32,shape=n)
        dtype=ti.i64 if sim.stable else ti.f32
        self.fluid_delta=ti.Vector.field(3,dtype,shape=())
        self.nodeJ=ti.Vector.field(3,dtype,shape=n)
        self.minheight=ti.field(ti.f32,shape=())
        self.bins=ti.field(ti.i32,shape=self.grid)
        self.table=ti.field(ti.i32,shape=(*self.grid,self.capacity))
        self.overflow=ti.field(ti.i32,shape=());self.hits=ti.field(ti.i32,shape=2)
        self.old_xyz=initial
        self.mass=1000.*sim.particle_volume

    @ti.kernel
    def snapshot(self):
        for i in self.sim.p:self.before[i]=self.sim.p[i]

    @ti.func
    def node_ids(self,k):
        ids=ti.Vector([0,0,0])
        if k<self.nt:ids=self.tri[k]
        else:
            i=self.nleaf+k-self.nt;ids=ti.Vector([i,i+1,i+1])
        return ids

    @ti.func
    def cell_of(self,x):
        return ti.cast(ti.floor((x-self.lo)/self.cell),ti.i32)

    @ti.kernel
    def scatter_shapes(self):
        for k in range(self.nparts):
            ids=self.node_ids(k)
            rad=self.sim.marker_radius+.0022
            if k>=self.nt:rad=self.sim.marker_radius+ti.max(self.radius[k-self.nt],self.radius[k-self.nt+1])
            a=self.xyz[ids[0]];b=a
            for l in ti.static(range(3)):
                a=ti.min(a,ti.min(self.xyz[ids[l]],self.previous[ids[l]]))
                b=ti.max(b,ti.max(self.xyz[ids[l]],self.previous[ids[l]]))
            a-=rad+.002;b+=rad+.002
            if b[0]>=-.5*self.sim.extent[0] and a[0]<=.5*self.sim.extent[0] and b[1]>=-.5*self.sim.extent[1] and a[1]<=.5*self.sim.extent[1]:
                ti.atomic_min(self.minheight[None],a[2])
                if a[2]<self.lo[2] or b[2]>self.lo[2]+self.cell*self.grid[2]:self.overflow[None]=2
                low=ti.max(self.cell_of(a),0);high=ti.min(self.cell_of(b),self.size-1)
                for X in ti.grouped(ti.ndrange((low[0],high[0]+1),(low[1],high[1]+1),(low[2],high[2]+1))):
                    j=ti.atomic_add(self.bins[X],1)
                    if j<self.capacity:self.table[X[0],X[1],X[2],j]=k
                    else:self.overflow[None]=1

    @ti.func
    def at(self,k,ids,p,t):
        a=self.previous[ids[0]]*(1.-t)+t*self.xyz[ids[0]]
        b=self.previous[ids[1]]*(1.-t)+t*self.xyz[ids[1]]
        c=self.previous[ids[2]]*(1.-t)+t*self.xyz[ids[2]]
        bary=ti.Vector([1.,0.,0.]);radius=self.sim.marker_radius
        if k<self.nt:
            shift=(b-a).cross(c-a).normalized(1.e-12)*self.half[k]
            a-=shift;b-=shift;c-=shift
            bary=nearest_weights(p,a,b,c);radius+=self.half[k]
        else:
            e=b-a;s=clamp01((p-a).dot(e)/ti.max(e.norm_sqr(),1.e-12))
            bary=ti.Vector([1.-s,s,0.]);radius+=(1.-s)*self.radius[k-self.nt]+s*self.radius[k-self.nt+1]
        delta=p-(a*bary[0]+b*bary[1]+c*bary[2])
        distance=delta.norm()
        return distance-radius,delta/ti.max(distance,1.e-10),bary

    @ti.func
    def sweep(self,k,a,b,limit):
        ids=self.node_ids(k)
        speed=(b-a).norm()
        shape_speed=0.
        for j in ti.static(range(3)):
            shape_speed=ti.max(shape_speed,(self.xyz[ids[j]]-self.previous[ids[j]]).norm())
        advance=speed+shape_speed+1.e-7
        t=0.;at=2.;normal=ti.Vector([0.,0.,1.]);bary=ti.Vector([1.,0.,0.])
        for rep in range(24):
            if t>ti.min(1.,limit):break
            d,n,weights=self.at(k,ids,a+t*(b-a),t)
            if d<.00004:
                at=t;normal=n;bary=weights;break
            t+=d/advance
        return at,normal,bary

    @ti.kernel
    def resolve(self,dt:ti.f32):
        for i in self.sim.p:
            a=self.before[i];b=self.sim.p[i]
            if self.sim.exit_side[i] or ti.max(a[2],b[2])<self.minheight[None]:continue
            low=ti.max(0,self.cell_of(ti.min(a,b)));high=ti.min(self.size-1,self.cell_of(ti.max(a,b)))
            best=2.;part=-1;n=ti.Vector([0.,0.,1.]);bary=ti.Vector([1.,0.,0.])
            for X in ti.grouped(ti.ndrange((low[0],high[0]+1),(low[1],high[1]+1),(low[2],high[2]+1))):
                for j in range(ti.min(self.bins[X],self.capacity)):
                    k=self.table[X[0],X[1],X[2],j]
                    contact,nk,w=self.sweep(k,a,b,best)
                    if contact<best or (contact==best and k<part):
                        best=contact;part=k;n=nk;bary=w
            if part>=0 and best<=1.:
                ids=self.node_ids(part);disp=ti.Vector.zero(ti.f32,3)
                for j in ti.static(range(3)):
                    disp+=bary[j]*(self.xyz[ids[j]]-self.previous[ids[j]])
                old_v=self.sim.v[i];rel=old_v-disp/dt
                vn=rel.dot(n);dv=-ti.min(0.,vn)*n
                v=old_v+dv
                contact=a+best*(b-a)
                end=contact+(1.-best)*dt*v
                gap,nn,unused=self.at(part,ids,end,1.)
                if gap<.00003:end+=(.00003-gap)*nn
                self.sim.p[i]=end;self.sim.v[i]=v
                J=self.mass*(v-old_v)
                if ti.static(self.sim.stable):
                    if ti.abs(J).max()<=64.:
                        ti.atomic_add(self.fluid_delta[None],fixed(J))
                        for j in ti.static(range(3)):ti.atomic_add(self.nodeJ[ids[j]],fixed(-bary[j]*J))
                    else:self.sim.reductions.error[None]=1
                else:
                    ti.atomic_add(self.fluid_delta[None],J)
                    for j in ti.static(range(3)):ti.atomic_add(self.nodeJ[ids[j]],-bary[j]*J)
                ti.atomic_add(self.hits[ti.cast(part>=self.nt,ti.i32)],1)

    def collide(self,new,dt):
        def merge(p):return np.ascontiguousarray(np.vstack((p['vertices'],p['stem'])),dtype=np.float32)
        self.previous.from_numpy(merge(self.old_xyz));self.xyz.from_numpy(merge(new));self.old_xyz=new
        self.bins.fill(0);self.overflow.fill(0);self.minheight.fill(1000.)
        self.hits.fill(0);self.nodeJ.fill(0);self.fluid_delta.fill(0)
        self.scatter_shapes();self.resolve(dt)
        if self.overflow[None]:raise ValueError('Plant swept collision bins need more capacity')
        impulses=self.nodeJ.to_numpy()
        fluid=self.fluid_delta.to_numpy()
        if self.sim.stable:
            impulses=(impulses*UNIT).astype(np.float32)
            fluid=(fluid*UNIT).astype(np.float32)
        return impulses[:self.nleaf],impulses[self.nleaf:],self.hits.to_numpy(),fluid
