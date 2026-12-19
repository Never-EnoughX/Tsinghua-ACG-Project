"""Moving scanned Bunny boundaries in the 3D FLIP projection and advection."""
import numpy as np
import taichi as ti

from fluid.belly_fluid import BellyTank
from fluid.gap_pressure import TrappedFilms
from fluid.replay_entry_water import Tank
from dynamics.body_deep import matrix
from fluid.stable_sums import fixed,unpack


@ti.data_oriented
class RotatingTank(BellyTank):
    def __init__(self,dx,geometry,depth,air_top,belly,scan,radius):
        super().__init__(dx,geometry,depth,air_top,belly)
        self.scan=ti.field(ti.f32,shape=scan['sdf'].shape)
        self.scan.from_numpy(scan['sdf'])
        self.scan_shape=ti.Vector(list(scan['sdf'].shape))
        self.scan_origin=ti.Vector(scan['origin'].tolist())
        self.scan_spacing=float(scan['spacing'])
        self.rabbits_radius=ti.field(ti.f32,shape=5)
        self.rabbits_radius.from_numpy(radius.astype(np.float32))
        self.rabbits_visible=ti.field(ti.i32,shape=5)
        self.pivot=ti.Vector.field(3,ti.f32,shape=5)
        self.rcenter=ti.Vector.field(3,ti.f32,shape=5)
        self.rvelocity=ti.Vector.field(3,ti.f32,shape=5)
        self.romega=ti.Vector.field(3,ti.f32,shape=5)
        self.rrotation=ti.Matrix.field(3,3,ti.f32,shape=5)
        self.lowest=ti.field(ti.f32,shape=())
        high=scan['origin']+(np.asarray(scan['sdf'].shape)-1)*self.scan_spacing
        self.bound=float(np.linalg.norm(np.maximum(abs(scan['origin']),abs(high))))
        self.impulse=ti.Vector.field(3,ti.f32,shape=5)
        self.moment=ti.Vector.field(3,ti.f32,shape=5)
        if self.stable:
            self.summed_J=ti.Vector.field(3,ti.i64,shape=5)
            self.summed_T=ti.Vector.field(3,ti.i64,shape=5)
        self.faces_wet=ti.field(ti.i32,shape=5)
        self.depth_residual=ti.field(ti.f32,shape=5)
        self.deep_markers=ti.field(ti.i32,shape=5)
        self.radius=radius
        self.trapped_films=TrappedFilms(self)

    def pressure_solve(self, iterations):
        # Grid forces have already acted. Exclude whole sealed sub-grid
        # components before both projection and solid traction integration.
        self.trapped_films.separate()
        return super().pressure_solve(iterations)

    def prepare_rabbit_poses(self,track):
        times=track['time']
        fine='rabbit_sub_time' in track
        source=track['rabbit_sub_time'] if fine else times
        target=(times[:-1,None]+np.arange(1,9)[None,:]/192).ravel()
        if np.min(np.diff(source))<=0. or abs(source[0]-times[0])>1.e-6 or source[-1]<times[-1]-1e-6:
            raise ValueError('Rigid motion samples do not cover the FLIP interval')
        right=np.clip(np.searchsorted(source,target),1,len(source)-1);left=right-1
        f=np.clip((target-source[left])/(source[right]-source[left]),0.,1.)[:,None,None]
        def blend(lo,hi):return (lo*(1-f)+hi*f).astype(np.float32)
        keys=('rabbit_sub_pos','rabbit_sub_com','rabbit_sub_velocity','rabbit_sub_omega','rabbit_sub_quat') if fine else (
              'bunny_pos','bunny_com','bunny_velocity','bunny_angular_velocity','bunny_quat')
        self.pose_frames=[blend(track[k][left],track[k][right]) for k in keys[:-1]]
        q0,q1=track[keys[-1]][left],track[keys[-1]][right]
        q=blend(q0,np.where(np.sum(q0*q1,axis=2,keepdims=True)<0,-q1,q1))
        q/=np.linalg.norm(q,axis=2,keepdims=True)
        self.matrix_frames=np.asarray([matrix(a) for a in q.reshape(-1,4)],np.float32).reshape(-1,5,3,3)
        self.visible_frames=track['bunny_visible']

    def set_rabbits(self,i,sub):
        step=(i-1)*8+sub
        pivot,center,velocity,omega=(x[step] for x in self.pose_frames)
        self.upload_rabbits(pivot,center,velocity,omega,self.matrix_frames[step],self.visible_frames[i])

    def upload_rabbits(self,pivot,center,velocity,omega,rot,visible):
        on=visible.astype(bool)
        self.rabbits_visible.from_numpy(on.astype(np.int32))
        self.pivot.from_numpy(np.asarray(pivot,np.float32))
        self.rcenter.from_numpy(np.asarray(center,np.float32))
        self.rvelocity.from_numpy(np.asarray(velocity,np.float32))
        self.romega.from_numpy(np.asarray(omega,np.float32))
        self.rrotation.from_numpy(np.asarray(rot,np.float32))
        self.lowest[None]=np.min((pivot[:,2]-self.radius*self.bound)[on],initial=1.e3)-.06

    @ti.func
    def nearest_rabbit(self,p):
        best=1.e4; nearest=-1; n=ti.Vector([0.,0.,1.])
        if p[2]>=self.lowest[None]:
            for j in range(5):
                if self.rabbits_visible[j]:
                    off=p-self.pivot[j];r=self.rabbits_radius[j]
                    if off.dot(off)<r*r*self.bound*self.bound:
                        R=self.rrotation[j]; q=(R.transpose()@off/r-self.scan_origin)/self.scan_spacing
                        ij=ti.cast(ti.floor(q),ti.i32)
                        if (ij>=0).all() and (ij<self.scan_shape-1).all():
                            g=q-ij;v=0.;grad=ti.Vector.zero(ti.f32,3)
                            for a,b,c in ti.static(ti.ndrange(2,2,2)):
                                x=g[0] if a else 1-g[0]
                                y=g[1] if b else 1-g[1]
                                z=g[2] if c else 1-g[2]
                                value=self.scan[ij+ti.Vector([a,b,c])]
                                v+=value*x*y*z
                                grad+=value*ti.Vector([(1 if a else -1)*y*z,x*(1 if b else -1)*z,x*y*(1 if c else -1)])
                            v*=r
                            if v<best:
                                best=v;nearest=j;n=R@grad.normalized(1e-10)
        return best,n,nearest

    @ti.func
    def body_sdf(self,p):
        d,n=Tank.body_sdf(self,p)
        b,nb,j=self.nearest_rabbit(p)
        if j>=0 and b<d:
            d=b;n=nb
        return d,n

    @ti.func
    def solid_velocity(self,p):
        velocity=BellyTank.solid_velocity(self,p)
        b,n,j=self.nearest_rabbit(p)
        if j>=0:
            d,nf=Tank.body_sdf(self,p)
            if b<d:
                velocity=self.rvelocity[j]+self.romega[j].cross(p-self.rcenter[j])
        return velocity

    @ti.kernel
    def sample_rabbit_pressure(self, gravity_step:ti.f32):
        if ti.static(self.stable):
            for k in range(5):
                self.summed_J[k]=ti.Vector.zero(ti.i64,3)
                self.summed_T[k]=ti.Vector.zero(ti.i64,3)
        for I in ti.grouped(self.cell):
            if self.cell[I]==2:
                p=self.dx_origin+(I+.5)*self.dx
                b,n,j=self.nearest_rabbit(p)
                if j>=0 and b<=0.:
                    df,nf=Tank.body_sdf(self,p)
                    if b<df:
                        for d in ti.static(range(3)):
                            e=ti.Vector.unit(3,d)
                            for side in ti.static((-1,1)):
                                J=I+side*e
                                if self.kind(J)==1:
                                    # p_grid=(dt/rho/dx)*p_physical. Multiplying
                                    # a face pressure by area*dt yields rho*dx^3*p_grid.
                                    # Reconstruct the contact pressure at the face from
                                    # the fluid side. Sampling at the neighbor center
                                    # adds a whole layer of spurious displaced volume.
                                    K=J+side*e
                                    face_pressure=self.pressure[J]
                                    if self.kind(K)==1:
                                        face_pressure+=.5*(self.pressure[J]-self.pressure[K])
                                    elif ti.static(d==2):
                                        face_pressure+=.5*side*gravity_step
                                    impulse=-side*e*face_pressure*(1000.*self.dx**3)
                                    face=p+.5*self.dx*side*e
                                    angular=(face-self.rcenter[j]).cross(impulse)
                                    if ti.static(self.stable):
                                        if ti.abs(impulse).max()<=64. and ti.abs(angular).max()<=64.:
                                            ti.atomic_add(self.summed_J[j],fixed(impulse))
                                            ti.atomic_add(self.summed_T[j],fixed(angular))
                                        else:self.reductions.error[None]=1
                                    else:
                                        ti.atomic_add(self.impulse[j],impulse)
                                        ti.atomic_add(self.moment[j],angular)
                                    ti.atomic_add(self.faces_wet[j],1)
        if ti.static(self.stable):
            for k in range(5):
                self.impulse[k]=unpack(self.summed_J[k])
                self.moment[k]=unpack(self.summed_T[k])

    @ti.kernel
    def sample_marker_clearance(self):
        for i in self.p:
            p=self.p[i]
            if not self.exit_side[i] and p[2]>=self.lowest[None]:
                distance,n,j=self.nearest_rabbit(p)
                if j>=0 and distance<0.:
                    ti.atomic_max(self.depth_residual[j],-distance)
                    if distance<-.001:
                        ti.atomic_add(self.deep_markers[j],1)

    @ti.kernel
    def resolve_wet_creased_markers(self):
        # At the sole/soft-belly intersection two adjacent outward normals
        # can compete. Solve the two unilateral half spaces together.
        for i in self.p:
            p=self.p[i]
            if self.exit_side[i] or p[2]<self.lowest[None]:continue
            b,nb,j=self.nearest_rabbit(p)
            if j<0 or b>=-.00008:continue
            v=self.v[i]
            for iteration in range(8):
                rb,nr,owner=self.nearest_rabbit(p)
                df,nf=Tank.body_sdf(self,p)
                gap=.00004
                if rb>=-gap and df>=-gap:break
                wr=ti.max(0.,gap-rb);wf=ti.max(0.,gap-df)
                c=ti.max(-.9999,ti.min(.9999,nr.dot(nf)))
                denom=ti.max(1.-c*c,.0002)
                a=ti.max(0.,(wr-c*wf)/denom)
                k=ti.max(0.,(wf-c*wr)/denom)
                if wf<=0. and c*wr>=gap-df:k=0.;a=wr
                if wr<=0. and c*wf>=gap-rb:a=0.;k=wf
                step=a*nr+k*nf
                p+=step*ti.min(1.,.012/(step.norm()+1e-10))
                if owner>=0 and rb<0.:
                    boundary=self.rvelocity[owner]+self.romega[owner].cross(p-self.rcenter[owner])
                    v-=ti.min(0.,(v-boundary).dot(nr))*nr
                if df<0.:
                    velocity=BellyTank.solid_velocity(self,p)
                    v-=ti.min(0.,(v-velocity).dot(nf))*nf
            self.p[i],self.v[i]=p,v
