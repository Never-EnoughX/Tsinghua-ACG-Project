"""Six-degree-of-freedom contact of scanned hollow figurines on the elastic belly."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import numpy as np

from dynamics import bunny_contact as base
from dynamics.bunny_contact import HERE, DEPARTURE, G, TARGETS, Belly, matrix, quat_product, spin
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT
from dynamics.contact_guard import nearest_torso_sample, visible_scan, submerged_vertices

REGIONS = ('hindquarters', 'forepaws_chest', 'ventral_base', 'left_flank', 'right_flank', 'head_ears')
TISSUE_PITCH=.055
BELLY_MASS_SCALE=.35
TISSUE_MASS=3.16*BELLY_MASS_SCALE
TISSUE_K=145.
TISSUE_CUBIC=5250.
TISSUE_DAMP=14.
TISSUE_TENSION=81.25
RESTITUTION=.65
RATE_GAIN=7.
RATE_TIME=.16
MODE_INERTIA_SCALE=2.5
ROLLING_SCALE=.74
HEAD_ROLL_LENGTH=.008  # metres, unresolved tip contact half-width
PAIR_MARGIN=.0015
CONTACT_SKIN=.0015
SCAN_CLEARANCE=.0012


def anatomical_regions(p):
    """Labels in the scan's reference pose. Nose points along -y, ears along +z."""
    x, y, z = p.T
    labels = np.where(x < 0, 3, 4)
    labels[(abs(x)<.51) & (z<-.1)] = 2
    labels[(y>.29) & (z<.43)] = 0
    labels[(y<-.40) & (z<-.16)] = 1
    labels[(z>.74) | ((y<-.78) & (z>.18))] = 5
    return labels.astype(np.uint8)


def support_lever(patch, local_points, radius, step_dt, slip_spin):
    """Bound static rolling resistance by the available support on the head.

    The large indentation of soft tissue is not the contact radius of an ear.
    Spatially separated contacts already contribute moments via their own
    normal and friction impulses. Only account for unresolved local bearing
    area here. Fade out the *static* correction as the surface sweeps more
    than one contact skin per substep.
    """
    if not np.all(anatomical_regions(local_points) == 5):
        return patch
    distance = radius * slip_spin * step_dt
    mix = min(1., distance / CONTACT_SKIN)
    mix = mix * mix * (3. - 2. * mix)
    capped = min(patch, HEAD_ROLL_LENGTH)
    return capped + mix * (patch - capped) if mix < 1. else patch



def scan_moments(scan,tris):
    # Exact area moments of the shared closed Stanford mesh, including its
    # restored original scanner apertures. The figurine is a uniform thin shell.
    points=scan[tris].astype(float)
    area=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2
    weight=area/area.sum()
    com=weight@points.mean(axis=1)
    x=points-com
    sums=x.sum(axis=1)
    second=(np.einsum('t,tki,tkj->ij',weight,x,x)+np.einsum('t,ti,tj->ij',weight,sums,sums))/12
    return com,np.trace(second)*np.eye(3)-second


def scan_sites(p):
    cells=np.floor(p/.12).astype(int)
    _,group=np.unique(cells,axis=0,return_inverse=True)
    means=np.array([np.bincount(group,weights=col)/np.bincount(group) for col in p.T]).T
    dist=np.sum((p-means[group])**2,axis=1)
    order=np.argsort(-dist)
    ids=order[np.unique(group[order],return_index=True)[1]]
    return p[ids]


def cross(a,b):
    return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])


class ElasticSkin(Belly):
    """Damped tissue layer underneath the true contact footprint on the mesh."""
    def __init__(self):
        super().__init__()
        self.pitch=TISSUE_PITCH
        self.start=self.origin-2*self.pitch
        self.node_shape=np.ceil((np.array([self.x[-1],self.y[-1]])-self.start)/self.pitch).astype(int)+3
        self.d=np.zeros(self.node_shape)
        self.dv=np.zeros_like(self.d)
        self.memory_grid=np.zeros_like(self.d)
        self.memory_modes=np.zeros_like(self.q)
        self.mass=TISSUE_MASS
        def axis_basis(x,axis):
            k,w=self.axis(x,axis)
            out=np.zeros((len(x),self.node_shape[axis]))
            out[np.arange(len(x))[:,None],k]=w
            return out
        self.Bx=axis_basis(self.x,0);self.By=axis_basis(self.y,1)
        with np.load(HERE/'cache/skin.npz') as cache:
            self.mesh_pin=cache['belly_weight']
        self.mesh_indices,self.mesh_weights=self.weights(self.vertices[:,:2],self.mesh_pin)

    def axis(self,x,axis):
        u=np.clip((x-self.start[axis])/self.pitch,1.,self.node_shape[axis]-2.00001)
        i=np.floor(u).astype(int);t=u-i
        return i[:,None]+[-1,0,1,2],np.column_stack(((1-t)**3,3*t**3-6*t*t+4,-3*t**3+3*t*t+3*t+1,t**3))/6

    def weights(self,xy,pin):
        ix,wx=self.axis(xy[:,0],0);iy,wy=self.axis(xy[:,1],1)
        ids=(ix[:,:,None]*self.node_shape[1]+iy[:,None,:]).reshape(-1,16)
        w=(wx[:,:,None]*wy[:,None,:]).reshape(-1,16)*pin[:,None]
        return ids,w

    def local_field(self):
        return (self.Bx@self.d@self.By.T)*self.weight

    def support_ceiling(self):
        """Conservative upper bound of the live bilinear collision surface."""
        if not hasattr(self,'basis_bound'):
            self.basis_bound=np.max(np.abs(self.grid_basis),axis=(0,1))
        return float(np.max(self.grid[:,:,0])+self.basis_bound@np.abs(self.q)+CONTACT_SKIN)

    def step(self,dt):
        if RATE_GAIN:
            a=np.exp(-dt/RATE_TIME)
            self.memory_modes=a*self.memory_modes+RATE_TIME*(1-a)*self.v
            self.memory_grid=a*self.memory_grid+RATE_TIME*(1-a)*self.dv
            self.v-=dt*(base.OMEGA**2*(self.q+RATE_GAIN*self.memory_modes)+2*base.ZETA*base.OMEGA*self.v)
            self.q+=dt*self.v
        else:
            super().step(dt)
        # A cubic foundation limits high-impact compression without an
        # arbitrary displacement cap. The finite-difference tension transmits
        # load to adjacent points; the observed footprint may move freely.
        lap=np.zeros_like(self.d)
        lap[1:-1,1:-1]=self.d[:-2,1:-1]+self.d[2:,1:-1]+self.d[1:-1,:-2]+self.d[1:-1,2:]-4*self.d[1:-1,1:-1]
        self.dv+=dt*(-TISSUE_K*(self.d+RATE_GAIN*self.memory_grid)-TISSUE_CUBIC*self.d**3-TISSUE_DAMP*self.dv+TISSUE_TENSION*lap)
        self.d+=dt*self.dv
        self.grid[:,:,0]=self.height+self.local_field()


class Figurine(base.Toy):
    def __init__(self,j,belly,mass,model):
        super().__init__(j,belly,mass)
        self.com_local=model.center*self.radius
        self.reach=float(np.max(np.linalg.norm(self.scan-self.com_local,axis=1)))
        self.inertia=model.tensor*self.mass*self.radius**2
        self.inverse=np.linalg.inv(self.inertia)
        self.sites=model.sites*self.radius
        self.center=self.p+matrix(self.q)@self.com_local
        self.L=np.zeros(3)
        self.omega=np.zeros(3)
        self.sample_volume=model.volume*self.radius**3
        self.sample_points=model.wet_points*self.radius
        self.boundary_touches=np.zeros(5,dtype=int)
        self.normal_torque=np.zeros(3)
        self.shear_torque=np.zeros(3)
        self.rolling_torque=np.zeros(3)
        self.refresh()

    def refresh(self):
        self.rot=matrix(self.q)
        self.inv_world=self.rot@self.inverse@self.rot.T
        self.omega=self.inv_world@self.L
        self.p=self.center-self.rot@self.com_local

    def advance(self,t,dt,body,belly):
        if not self.active:
            if t<DEPARTURE[self.j]-1.e-8:
                return
            self.active=True
            # Angular momentum inherited when the cartoon figurine loses
            # support; then only gravity acts on its center of mass in flight.
            w=INITIAL_SPIN[self.j]
            self.L=self.rot@self.inertia@self.rot.T@w
            self.omega=w.copy()
            body_p,body_q=body.pose()
            f,_,_=belly.geometry(TARGETS[self.j,None,:])
            end=body_p+matrix(body_q)@np.r_[TARGETS[self.j],float(f[0,0]+self.radius)]
            flight=.95
            self.v=(end+self.rot@self.com_local-self.center-.5*G*flight**2)/flight
        self.center+=dt*(self.v+.5*dt*G)
        self.v+=dt*G
        mid=quat_product(spin(.5*dt*self.omega),self.q)
        midR=matrix(mid)
        self.q=quat_product(spin(dt*(midR@self.inverse@midR.T@self.L)),self.q)
        self.q/=np.linalg.norm(self.q)
        self.refresh()

    def impulse(self,j,arm):
        self.v+=j/self.mass
        self.L+=cross(arm,j)
        self.omega=self.inv_world@self.L

    def contact(self,body,belly,t,support_tree=None,step_dt=None,support_method='bvh'):
        if support_tree is not None and (step_dt is None or not 0. < step_dt < np.inf):
            raise ValueError('Exact support requires the positive rigid-body substep duration')
        p,q=body.pose();R=matrix(q)
        center=(self.p-p)@R
        if not self.active or center[2]<=-.24 or np.any(abs(center[:2]-[0.,.10])>[1.03,.86]):
            return 0.,1.
        # Sweep the *posed scan* down to its bounding sphere, including ears
        # and feet when tilted. A fixed origin-height gate misses first impact.
        if (self.center-p)@R[:,2]-self.reach>belly.support_ceiling():
            return 0.,1.
        points=self.points(p,R)
        # The same indexed surface must contribute normal impulses and
        # positional constraints. This is especially important when a narrow
        # part of the scan rolls between sparse contact samples.
        resting=False
        exact=False
        if support_tree is not None:
            # A closest vertex is a persistent contact only if the relative
            # footprint travels less than the contact skin in a step. Adding
            # a sticking point while rolling can spuriously brake a tumble.
            drift=self.v-body.velocity-cross(body.omega,self.center-body.center_of_mass)
            tangent=drift-(drift@R[:,2])*R[:,2]
            speed=np.linalg.norm(tangent)+self.radius*np.linalg.norm(self.omega-body.omega)
            resting=speed*step_dt < CONTACT_SKIN-SCAN_CLEARANCE
            from dynamics.support_search import SurfaceBounds
            height=belly.grid[:,:,0]+np.einsum('ijk,k->ij',belly.grid_basis,belly.q)
            surface=SurfaceBounds(height,belly.origin,belly.dx,make_tiles=support_method=='bvh')
            transform=self.rot.T@R
            depth,idx,_,_,_=support_tree.query(surface,transform,center,max(.75,center[2]),support_method)
            if idx>=0 and -.095<=depth<CONTACT_SKIN:
                points=np.vstack((points,center+support_tree.points[idx]@transform))
                exact=True
        f,corners,inside=belly.geometry(points[:,:2]);coeff=np.r_[1.,belly.q]
        gap=np.where(inside,points[:,2]-f@coeff,np.inf)
        k=int(np.argmin(gap));minimum=float(gap[k])
        if minimum>=CONTACT_SKIN or minimum<-.095:
            return 0.,minimum
        # Up to five spatially separated feet, haunches or flank points may
        # carry load simultaneously; the scan is sampled over its entire surface.
        candidates=np.flatnonzero(gap < CONTACT_SKIN)
        # A single travelling extremum is a kinetic contact. It receives
        # normal and sliding impulses, without a broad sticking patch that
        # would prevent rolling. The existing multi-point footprint carries
        # static friction and the finite-area rolling moment.
        sliding_tip=exact and not resting and len(candidates)==1
        friction=.48 if sliding_tip else 1.45
        candidates=candidates[np.argsort(gap[candidates])]
        chosen=[]
        for i in candidates:
            if not chosen or np.min(((points[chosen]-points[i])**2).sum(axis=1))>.038**2:
                chosen.append(i)
            if len(chosen)==5: break
        g00,g10,g01,g11,a,b=(v[chosen] for v in corners)
        dx=(((1-b)*(g10-g00)+b*(g11-g01))@coeff)/belly.dx
        dy=(((1-a)*(g01-g00)+a*(g11-g10))@coeff)/belly.dx
        ns=np.column_stack((-dx,-dy,np.ones_like(dx)))
        ns/=np.linalg.norm(ns,axis=1,keepdims=True)
        world_normals=ns@R.T
        frog_inv=R@body.inverse_inertia@R.T
        frog_arms=(points[chosen]-body.local_com)@R.T
        toy_arms=p+points[chosen]@R.T-self.center
        phi=f[chosen,1:]
        pinned=np.clip(np.max(phi,axis=1)/np.maximum(.002,
                    np.max(np.exp(-.5*np.sum((points[chosen,None,:2]-base.MODES)**2,axis=2)/base.WIDTH**2),axis=1)),0,1)
        ids,weights=belly.weights(points[chosen,:2],pinned)
        vskin=belly.dv.ravel()
        local_inverse=np.sum(weights**2,axis=1)/belly.mass
        eff=1/self.mass+1/body.mass
        up=R[:,2]
        def relative(i):
            return (self.v+cross(self.omega,toy_arms[i])-body.velocity
                    -cross(body.omega,frog_arms[i])-(phi[i]@belly.v+weights[i]@vskin[ids[i]])*up)
        def stiffness(i,d):
            a=cross(toy_arms[i],d);b=cross(frog_arms[i],d)
            return eff+a@self.inv_world@a+b@frog_inv@b+(d@up)**2*(np.sum(phi[i]**2/base.MODAL_MASS)+local_inverse[i])
        def apply(i,J):
            self.impulse(J,toy_arms[i])
            body.velocity-=J/body.mass
            body.angular_momentum-=cross(frog_arms[i],J)
            body.omega=frog_inv@body.angular_momentum
            belly.v-=phi[i]*(J@up)/base.MODAL_MASS
            vskin[ids[i]]-=weights[i]*(J@up)/belly.mass

        vn=np.array([relative(i)@n for i,n in enumerate(world_normals)])
        targets=np.where(vn < -1.5,-RESTITUTION*vn,0.)
        normal_impulses=np.zeros(len(chosen));tangent_impulses=np.zeros((len(chosen),3))
        roll_total=np.zeros(3)
        vcontact=np.linalg.norm(relative(0))
        approach_spin=np.linalg.norm(self.omega-body.omega)
        indentation=max(0.,-float(np.min(np.sum(belly.d.ravel()[ids]*weights,axis=1))))
        patch=ROLLING_SCALE*min(.149,.021+1.25*np.sqrt(self.radius*indentation)
                  +.110*max(vcontact/(vcontact+.70),approach_spin/(approach_spin+3.0)))
        if sliding_tip:
            patch=min(patch,belly.dx)
        # Contact arms are in world space around the actual center of mass.
        local_contacts=(toy_arms@self.rot+self.com_local)/self.radius
        patch=support_lever(patch,local_contacts,self.radius,step_dt or 1/384,approach_spin)
        for sweep in range(8):
            order=range(len(chosen)) if sweep%2==0 else reversed(range(len(chosen)))
            for i in order:
                n=world_normals[i]
                dw=(targets[i]-relative(i)@n)/stiffness(i,n)
                new=max(0.,normal_impulses[i]+dw)
                apply(i,(new-normal_impulses[i])*n);normal_impulses[i]=new
                v=relative(i);vt=v-(v@n)*n;speed=np.linalg.norm(vt)
                if speed>1e-8:
                    d=vt/speed
                    target=tangent_impulses[i]-vt/stiffness(i,d)
                    magnitude=np.linalg.norm(target)
                    target*=min(1.,friction*new/max(magnitude,1.e-12))
                    apply(i,target-tangent_impulses[i]);tangent_impulses[i]=target
            # Solve the finite-footprint rolling torque together with sticking.
            # A point constraint solved in isolation spuriously converts all
            # lateral speed into spin, then separates before friction can act.
            delta=self.omega-body.omega
            roll=roll_total+np.linalg.solve(self.inv_world+frog_inv,delta)
            limit=patch*normal_impulses.sum()
            roll*=min(1.,limit/max(np.linalg.norm(roll),1.e-12))
            impulse=roll-roll_total;roll_total=roll
            self.L-=impulse;self.omega=self.inv_world@self.L
            body.angular_momentum+=impulse;body.omega=frog_inv@body.angular_momentum
        J=float(normal_impulses.sum())
        self.normal_torque+=np.cross(toy_arms,normal_impulses[:,None]*world_normals).sum(axis=0)
        self.shear_torque+=np.cross(toy_arms,tangent_impulses).sum(axis=0)
        self.rolling_torque-=roll_total
        if J>0 and self.first is None:
            self.first=t;self.belly_fraction=float(phi.max())
        if minimum<-.00006:
            # Split impulse removes drift but adds no kinetic energy. Both
            # translations and membrane modes share the normal correction.
            n=world_normals[0];nz=n@up
            d=(-minimum-.00006)*nz/(eff+nz*nz*np.sum(phi[0]**2/base.MODAL_MASS))
            self.center+=n*d/self.mass
            body.center_of_mass-=n*d/body.mass
            belly.q-=phi[0]*nz*d/base.MODAL_MASS
            self.p=self.center-self.rot@self.com_local
        return J,minimum


INITIAL_SPIN=np.array([[-.58,.40,.31],[-.65,-.46,.26],[-.63,-.30,.34],
                       [-.40,.32,-.33],[-.49,-.26,.32]])


def configure_scene():
    # Coordinates specify the blocking of the cartoon shot; the finite
    # support and subsequent trajectories emerge from the contact solution.
    base.MODES[:5]=[[-.27,.17],[.24,.16],[-.22,-.135],[.20,-.115],[-.015,.015]]
    TARGETS[:]=[[-.37,.23],[.26,.28],[-.14,-.10],[.29,.31],[-.25,-.15]]
    base.MODAL_MASS[:]=np.r_[[16.*MODE_INERTIA_SCALE]*5,112.]*BELLY_MASS_SCALE
    base.OMEGA[:5]=2*np.pi*3.3/np.sqrt(MODE_INERTIA_SCALE)
    base.WIDTH[:5]=.145


class RigidSimulation:
    def __init__(self,pressure=None):
        self.samples={k:[] for k in ('bunny_com','bunny_angular_velocity','bunny_angular_momentum',
                     'region_clearance','support_span','bunny_normal_angular_impulse','bunny_friction_angular_impulse',
                     'bunny_rolling_angular_impulse','tank_contact_steps','bunny_surface_offset')}
        self.local_grids=[]
        self.local_mesh=[]
        self.micro_samples={k:[] for k in ('time','pos','quat','com','velocity','omega')}
        self.collision_log=[]
        self.now=0.
        self.disabled_pair=None
        self.pressure=None
        self.live_water=False
        self.pressure_path=pressure
        if pressure is not None:
            with np.load(pressure) as f:
                self.pressure=(f['time'],f['impulse'],f['angular_impulse'])

    def belly(self):
        return ElasticSkin()

    def skin_delta(self):
        return np.array(self.local_mesh,dtype='f')

    def toys(self,belly,body_mass,*,mass_factor=1.):
        with np.load(HERE/'cache/scan_closed.npz') as closed:
            belly.scan=closed['vertices']
            self.center,self.tensor=scan_moments(belly.scan,closed['faces'])
        from dynamics.contact_guard import surface
        self.sites=scan_sites(belly.scan[surface()[0]])
        self.regions=anatomical_regions(belly.scan)
        with np.load(HERE/'cache/bunny_fluid_skin.npz') as cache:
            self.pair_field=cache['sdf'],cache['origin'],float(cache['spacing'])
            inside=np.argwhere(cache['sdf']<0)
            bins=inside//7
            _,inv=np.unique(bins,axis=0,return_inverse=True)
            counts=np.bincount(inv);dx=float(cache['spacing'])
            self.wet_points=cache['origin']+dx*np.stack([np.bincount(inv,weights=v)/counts for v in inside.T],axis=1)
            self.volume=counts*dx**3
        self.rigid=[Figurine(j,belly,mass_factor*m,self) for j,m in enumerate(base.figurine_masses())]
        from dynamics.body_deep import read_field
        self.frog_sdf,self.frog_origin,self.frog_dx=read_field()
        side=HERE/'cache/rolloff_body_sdf.npz'
        if side.exists():
            with np.load(side) as archive:
                self.side_sdf,self.side_origin,self.side_dx=archive['sdf'],archive['origin'],float(archive['spacing'])
            self.body_only=True
        else:
            self.side_sdf,self.side_origin,self.side_dx=self.frog_sdf,self.frog_origin,self.frog_dx
            self.body_only=False
        self.side_hits=[]
        self.micro(self.rigid,0.)
        return self.rigid

    def micro(self,toys,time):
        self.micro_samples['time'].append(time)
        for key,attr in (('pos','p'),('quat','q'),('com','center'),('velocity','v'),('omega','omega')):
            self.micro_samples[key].append(np.array([getattr(toy,attr) for toy in toys],dtype='f'))

    def environment(self,toy,body,belly,plane,dt,frame):
        if not toy.active:return
        if self.pressure is not None:
            times,J,T=self.pressure
            if frame<len(times):
                fraction=dt/(times[frame]-times[frame-1])
                toy.v+=fraction*J[frame,toy.j]/toy.mass
                toy.L+=fraction*T[frame,toy.j];toy.omega=toy.inv_world@toy.L
        reach=toy.reach+.005
        if toy.center[2]>RIM_HEIGHT+reach or abs(toy.center[1])>HALF_Y+reach:return
        R=toy.rot
        head=plane[0]+toy.center[:2]@plane[1:]
        if self.pressure is None and not self.live_water and toy.center[2]-head<reach*np.linalg.norm(np.r_[plane[1:],-1.]):
            # Hydrostatic predictor only. The measured FLIP wall pressure,
            # when available, replaces it. No submerged tissue displaces water twice.
            wp=toy.sample_points@R.T+toy.p
            frog_p,frog_q=body.pose(); frog_R=matrix(frog_q)
            local=(wp-frog_p)@frog_R
            lo=self.frog_origin;hi=lo+(np.array(self.frog_sdf.shape)-1)*self.frog_dx
            candidates=np.all((local>=lo)&(local<=hi),axis=1)
            above=np.ones(len(local),dtype=bool)
            if candidates.any():
                from dynamics.body_deep import skin_distance
                above[candidates]=skin_distance(local[candidates],self.frog_sdf,lo,self.frog_dx)>0.
            height=plane[0]+wp[:,:2]@plane[1:]
            immersion=np.clip(.5+(height-wp[:,2])/(.30*toy.radius),0.,1.)*above
            displaced=immersion*toy.sample_volume
            if displaced.sum():
                arms=wp-toy.center
                v=toy.v+np.cross(toy.omega,arms)
                force=1000*displaced[:,None]*(-G-1.2*v-(.38/toy.radius)*np.linalg.norm(v,axis=1)[:,None]*v)
                toy.v+=dt*force.sum(axis=0)/toy.mass
                toy.L+=dt*np.cross(arms,force).sum(axis=0);toy.omega=toy.inv_world@toy.L
        if toy.center[2]>BOTTOM+reach and abs(toy.center[0])<HALF_X-reach and abs(toy.center[1])<HALF_Y-reach:
            return
        self.glass_contacts(toy)

    def glass_contacts(self,toy,residual_only=False):
        # Re-test after a pair or body position correction as well. A reduced
        # hull can miss fine extremes of the ears near the glass.
        reach=toy.reach+.005
        if not toy.active or toy.center[2]>RIM_HEIGHT+reach:return
        if toy.center[2]>BOTTOM+reach and abs(toy.center[0])<HALF_X-reach and abs(toy.center[1])<HALF_Y-reach:return
        points=visible_scan(toy)@toy.rot.T+toy.p
        sides=submerged_vertices(points,RIM_HEIGHT)
        for k,(direction,height) in enumerate(((np.array([0,0,1.]),BOTTOM),
                (np.array([1.,0,0]),-HALF_X),(np.array([-1.,0,0]),-HALF_X),
                (np.array([0,1.,0]),-HALF_Y),(np.array([0,-1.,0]),-HALF_Y))):
            consider=points if k==0 else sides
            if not len(consider):continue
            if k and toy.center@direction<height-.10:continue
            distance=consider@direction-height
            kmin=np.argmin(distance);gap=distance[kmin]
            if residual_only and gap>=0.:continue
            if gap>.0007:continue
            if k==0:
                self.floor_support(toy,consider,distance)
                continue
            arm=consider[kmin]-toy.center;v=toy.v+cross(toy.omega,arm)
            n=direction;axis=cross(arm,n)
            J=max(0.,-1.10*(v@n)/(1/toy.mass+axis@toy.inv_world@axis))
            tangent=v-(v@n)*n;speed=np.linalg.norm(tangent)
            impulse=J*n
            if speed:
                d=tangent/speed;ax=cross(arm,d)
                impulse-=min(.55*J,speed/(1/toy.mass+ax@toy.inv_world@ax))*d
            toy.impulse(impulse,arm)
            correction=max(0.,.0001-gap)*n
            toy.center+=correction;toy.refresh()
            if sides is not points:sides+=correction
            points+=correction
            toy.boundary_touches[k]+=1

    @staticmethod
    def floor_support(toy,points,gaps):
        """A finite patch on the scanned toy rests on the glass floor after sinking."""
        minimum=float(gaps.min());ids=np.flatnonzero(gaps<.002)
        selected=[]
        for idx in ids[np.argsort(gaps[ids])]:
            if not selected or np.min(((points[selected,:2]-points[idx,:2])**2).sum(1))>.04**2:
                selected.append(idx)
            if len(selected)==4:break
        arms=points[selected]-toy.center
        normal=np.array([0.,0.,1.])
        targets=[]
        for arm in arms:
            vn=(toy.v+cross(toy.omega,arm))[2]
            targets.append(-.075*vn if vn<-.80 else 0.)
        ns=np.zeros(len(arms));ts=np.zeros((len(arms),3))
        for sweep in range(3):
            indices=range(len(arms)) if sweep%2==0 else reversed(range(len(arms)))
            for i in indices:
                arm=arms[i];v=toy.v+cross(toy.omega,arm)
                a=cross(arm,normal);inv=1/toy.mass+a@toy.inv_world@a
                after=max(0.,ns[i]+(targets[i]-v[2])/inv)
                toy.impulse((after-ns[i])*normal,arm);ns[i]=after
                v=toy.v+cross(toy.omega,arm);v[2]=0.;speed=np.linalg.norm(v)
                if speed>1.e-9:
                    d=v/speed;a=cross(arm,d);inv=1/toy.mass+a@toy.inv_world@a
                    after=ts[i]-v/inv;after*=min(1.,.58*ns[i]/max(1.e-12,np.linalg.norm(after)))
                    toy.impulse(after-ts[i],arm);ts[i]=after
        speed=np.linalg.norm(toy.omega)
        if speed:
            d=toy.omega/speed
            torque=min(.011*ns.sum(),speed/(d@toy.inv_world@d))
            toy.L-=torque*d
        toy.center[2]+=max(0.,.0002-minimum);toy.refresh()
        toy.boundary_touches[0]+=1

    def body_sides(self,toy,body,belly,t):
        """Contact the actual 3-D flank and limbs after losing top-surface support."""
        if not toy.active or toy.first is None:return
        p,q=body.pose();Rf=matrix(q);relative=(toy.center-p)@Rf
        if relative[2]>.71 or relative[2]<-.99 or abs(relative[0])>1.65 or abs(relative[1])>1.92:return
        # The deforming ventral top is already a fully coupled contact, so a
        # baked reference belly must never restore it to its undeformed height.
        uv=(relative[:2]-belly.origin)/belly.dx
        ind=np.clip(uv.astype(int),0,np.array(belly.weight.shape)-1)
        if relative[2]>.19 and belly.weight[tuple(ind)]>.17:return
        grid=self.side_sdf;origin=self.side_origin;dx=self.side_dx
        site=nearest_torso_sample(toy,Rf,p,grid,origin,dx,.003)
        if site is None:return
        world=(site@toy.rot.T+toy.p)[None,:];local=(world-p)@Rf
        cells=(local-origin)/dx
        eligible=np.all((cells>=0)&(cells<np.array(grid.shape)-1),axis=1)
        if not eligible.any():return
        ids=np.flatnonzero(eligible);uv=cells[ids];ijk=uv.astype(int);a,b,c=(uv-ijk).T;i,j,k=ijk.T
        m000=grid[i,j,k];m100=grid[i+1,j,k];m010=grid[i,j+1,k];m110=grid[i+1,j+1,k]
        m001=grid[i,j,k+1];m101=grid[i+1,j,k+1];m011=grid[i,j+1,k+1];m111=grid[i+1,j+1,k+1]
        z0=(1-a)*((1-b)*m000+b*m010)+a*((1-b)*m100+b*m110)
        z1=(1-a)*((1-b)*m001+b*m011)+a*((1-b)*m101+b*m111)
        phi=(1-c)*z0+c*z1
        near=np.flatnonzero(phi<.003)
        if not len(near):return
        i0=near[np.argmin(phi[near])]
        gu=(1-c)*((1-b)*(m100-m000)+b*(m110-m010))+c*((1-b)*(m101-m001)+b*(m111-m011))
        gv=(1-c)*((1-a)*(m010-m000)+a*(m110-m100))+c*((1-a)*(m011-m001)+a*(m111-m101))
        gl=np.array([gu[i0],gv[i0],z1[i0]-z0[i0]])/dx
        size=np.linalg.norm(gl)
        if size<.12:return
        gl/=size
        if not self.body_only and gl[2]>.52:
            return
        point=world[ids[i0]];n=Rf@gl;au=point-toy.center;af=point-body.center_of_mass
        invf=Rf@body.inverse_inertia@Rf.T
        dv=toy.v+cross(toy.omega,au)-body.velocity-cross(body.omega,af)
        def inv(d):
            x=cross(au,d);y=cross(af,d)
            return 1/toy.mass+1/body.mass+x@toy.inv_world@x+y@invf@y
        vn=dv@n;Jn=max(0.,-(1.08 if vn<-.8 else 1.)*vn/inv(n))
        impulse=Jn*n;vt=dv-vn*n;speed=np.linalg.norm(vt)
        if speed>1.e-8:
            d=vt/speed;impulse-=min(.48*Jn,speed/inv(d))*d
        toy.impulse(impulse,au);body.velocity-=impulse/body.mass
        body.angular_momentum-=cross(af,impulse);body.omega=invf@body.angular_momentum
        correction=max(0.,.0035-float(phi[i0]))*n/(1/toy.mass+1/body.mass)
        toy.center+=correction/toy.mass;body.center_of_mass-=correction/body.mass;toy.refresh()
        if Jn>1.e-4:self.side_hits.append((t,toy.j,Jn,float(phi[i0])))

    def pair_surface(self,a,b,n,limit_a,limit_b):
        """Find the deepest contact on either scan against the opposite signed field.

        The separating axis only culls distant points. In particular the air
        between a bunny's ears cannot transmit impulses via its convex hull.
        """
        from dynamics.body_deep import skin_distance
        sdf,origin,dx=self.pair_field
        high=origin+(np.asarray(sdf.shape)-1)*dx
        best=None
        for source,target,sign,bound in ((a,b,1.,limit_b),(b,a,-1.,-limit_a)):
            # Include a grid-cell halo for differences between hull and scan.
            axis=sign*n
            keep=source.scan@(source.rot.T@axis) <= bound-source.p@axis+PAIR_MARGIN+dx*target.radius
            if not np.any(keep):continue
            pts=(source.scan[keep]@(source.rot.T@target.rot)+(source.p-target.p)@target.rot)/target.radius
            pts=pts[np.all((pts>=origin)&(pts<high),axis=1)]
            if not len(pts):continue
            dist=skin_distance(pts,sdf,origin,dx)
            i=int(dist.argmin())
            gap=float(dist[i]*target.radius)
            if gap>PAIR_MARGIN or (best is not None and gap>=best[0]):continue
            u=pts[i]
            offsets=.5*dx*np.eye(3)
            d=skin_distance(np.vstack((u+offsets,u-offsets)),sdf,origin,dx)
            g=target.rot@(d[:3]-d[3:])
            length=np.linalg.norm(g)
            if length<1e-10:continue
            g/=length
            point=target.p+target.radius*(target.rot@u)-.5*gap*g
            best=gap,sign*g,point
        return best

    def pairs(self,toys,*,project_only=False):
        # Convex bounds are a broad phase only. Apply the same impulse at
        # the same world-space point on both bodies, with opposite signs.
        touched=[]
        for ia,a in enumerate(toys):
            if not a.active:continue
            for b in toys[:ia]:
                if self.disabled_pair==(a.j,b.j):continue
                if not b.active or np.linalg.norm(a.center-b.center)>2.48*(a.radius+b.radius):continue
                aw=a.hull@a.rot.T+a.p;bw=b.hull@b.rot.T+b.p
                if np.any(aw.max(0)+PAIR_MARGIN<bw.min(0)) or np.any(bw.max(0)+PAIR_MARGIN<aw.min(0)):continue
                d=a.center-b.center
                dirs=np.vstack((PAIR_AXES,d/np.linalg.norm(d)))
                A=aw@dirs.T;B=bw@dirs.T
                lo=A.min(0)-B.max(0);hi=B.min(0)-A.max(0)
                gaps=np.maximum(lo,hi);i=np.argmax(gaps);gap=gaps[i]
                if gap>PAIR_MARGIN:continue
                n=dirs[i] if lo[i]>=hi[i] else -dirs[i]
                projA=aw@n;projB=bw@n
                contact=self.pair_surface(a,b,n,projA.min(),projB.max())
                if contact is None:continue
                gap,n,point=contact
                if project_only:
                    # Alternating split corrections. The belly may have just
                    # raised the lower toy into its neighbour. Do not replay
                    # the impact or change momentum on these residual passes.
                    if gap>=.001:continue
                    corr=(PAIR_MARGIN-gap)*n/(1/a.mass+1/b.mass)
                    a.center+=corr/a.mass;b.center-=corr/b.mass
                    a.refresh();b.refresh()
                    touched.append((a.j,b.j))
                    continue
                aa=point-a.center;bb=point-b.center
                drift=a.v+cross(a.omega,aa)-b.v-cross(b.omega,bb)
                inv=1/a.mass+1/b.mass
                def eff(d):
                    ua=cross(aa,d);ub=cross(bb,d)
                    return inv+ua@a.inv_world@ua+ub@b.inv_world@ub
                vn=drift@n;jn=max(0.,-vn/eff(n))
                vt=drift-vn*n;s=np.linalg.norm(vt);J=jn*n
                if s>1e-8:
                    d=vt/s;J-=min(.65*jn,s/eff(d))*d
                a.impulse(J,aa);b.impulse(-J,bb)
                if jn>1.e-6:
                    self.collision_log.append((self.now,a.j,b.j,jn,*J,*point))
                corr=max(0.,PAIR_MARGIN-gap)*n/inv
                a.center+=corr/a.mass;b.center-=corr/b.mass
                a.refresh();b.refresh()
                touched.append((a.j,b.j))
        return touched

    def record(self,toys,pp,p,q,belly):
        R=matrix(q);gaps=np.full((5,len(REGIONS)),np.nan)
        spans=np.zeros((5,4))
        self.local_grids.append((belly.local_field()[::2,::2]+np.einsum('xyk,k->xy',belly.grid_basis[::2,::2],belly.q)).astype('f'))
        self.local_mesh.append(np.einsum('ij,ij->i',belly.d.ravel()[belly.mesh_indices],belly.mesh_weights).astype('f'))
        for j,toy in enumerate(toys):
            if not toy.active or toy.first is None or ((pp[j]-p)@R)[2]<-.24:continue
            cloud=(pp[j]-p)@R+toy.scan@(toy.rot.T@R)
            f,_,inside=belly.geometry(cloud[:,:2])
            gap=np.where(inside,cloud[:,2]-f@np.r_[1.,belly.q],np.inf)
            for k in range(len(REGIONS)):
                gaps[j,k]=gap[self.regions==k].min()
            ids=inside&(gap<.003)&(gap>-.004)
            if ids.any():
                extent=np.ptp(toy.scan[ids],axis=0)
                spans[j]=[np.sum(ids),extent[0],extent[1],extent[1]/np.ptp(toy.scan[:,1])]
        for k,a in [('bunny_com',[pp[j]+toy.rot@toy.com_local for j,toy in enumerate(toys)]),
                    ('bunny_angular_velocity',[toy.omega for toy in toys]),
                    ('bunny_angular_momentum',[toy.L for toy in toys]),('region_clearance',gaps),
                    ('bunny_normal_angular_impulse',[toy.normal_torque for toy in toys]),
                    ('bunny_friction_angular_impulse',[toy.shear_torque for toy in toys]),
                    ('bunny_rolling_angular_impulse',[toy.rolling_torque for toy in toys]),
                    ('tank_contact_steps',[toy.boundary_touches for toy in toys]),('support_span',spans),
                    ('bunny_surface_offset',[pp[j]-toy.p for j,toy in enumerate(toys)])]:
            self.samples[k].append(np.array(a))
        for toy in toys:
            toy.normal_torque.fill(0);toy.shear_torque.fill(0);toy.rolling_torque.fill(0)

    def data(self):
        data={**{k:np.array(a) for k,a in self.samples.items()},'pair_contact_log':np.asarray(self.collision_log,dtype=float).reshape(-1,10),
                'side_contact_log':np.asarray(self.side_hits,dtype=float).reshape(-1,4),
                **{'rabbit_sub_'+k:np.array(a) for k,a in self.micro_samples.items()},'scan_region':self.regions,
                'region_names':np.array(REGIONS),'belly_grid_delta':np.array(self.local_grids),
                'bunny_local_com':np.array([t.com_local for t in self.rigid]),
                'bunny_inertia':np.array([t.inertia for t in self.rigid]),
                'bunny_displacement_m3':base.unit_scan_volume()*base.RADII**3,
                'bunny_mean_density_kg_m3':np.array([t.mass for t in self.rigid])/(base.unit_scan_volume()*base.RADII**3)}
        if self.live_water:
            # Coupled runs project constraints at the physical substep
            # before saving positions. Never apply an output-time offset.
            if np.any(data['bunny_surface_offset']):
                raise ValueError('Live body pose differs from the final mechanical boundary')
            data['rabbit_sub_surface_offset']=np.zeros_like(data['rabbit_sub_pos'])
            return data
        # Earlier standalone trials reconstructed the posed collision boundary on the full scan.
        # The pressure solver and artist mesh must see the same projection
        # and surface velocity between display samples. The original integrated
        # COM can always be recovered by subtracting this saved offset.
        tm=data['rabbit_sub_time']
        t=np.arange(len(data['bunny_surface_offset']))/base.FPS
        correction=np.empty_like(data['rabbit_sub_pos'])
        for j in range(correction.shape[1]):
            for axis in range(3):
                correction[:,j,axis]=np.interp(tm,t,data['bunny_surface_offset'][:,j,axis])
        data['rabbit_sub_pos']+=correction
        data['rabbit_sub_com']+=correction
        data['rabbit_sub_velocity']+=np.gradient(correction,tm,axis=0)
        data['rabbit_sub_surface_offset']=correction
        return data

    def report(self,summary,data):
        summary['model']='Six-DOF uniform molded scanned shell, tensor integrated over original triangles, inertial world angular momentum, unilateral multipoint contact and Coulomb friction, paired contact torque, rolling resistance at a finite compressed footprint, damped cubic-spline tissue on the six-mode elastic membrane, and floating-body reactions.'
        summary['bunny_displacement_m3']=data['bunny_displacement_m3'].tolist()
        summary['bunny_mean_density_kg_m3']=data['bunny_mean_density_kg_m3'].tolist()
        if self.live_water:
            summary.pop('initial_spin_world_rad_s',None)
            summary.pop('scene_landing_reference_xy',None)
            summary['release_model']='Gravity release from rest above a moving blade. See lotus_contact_events for measured launch and departure data.'
        else:
            summary['initial_spin_world_rad_s']=INITIAL_SPIN.tolist()
            summary['scene_landing_reference_xy']=TARGETS.tolist()
        summary['tissue']={'node_pitch':TISSUE_PITCH,'node_mass':TISSUE_MASS,'foundation':TISSUE_K,
                           'cubic_foundation':TISSUE_CUBIC,'damping':TISSUE_DAMP,'tension':TISSUE_TENSION,
                           'maxwell_stiffness_ratio':RATE_GAIN,'stress_relaxation_seconds':RATE_TIME,
                           'bulk_generalized_mass':base.MODAL_MASS.tolist(),
                           'fast_impact_restitution':RESTITUTION}
        summary['mesh_sha256']=hashlib.sha256((HERE/'cache/scan_closed.npz').read_bytes()).hexdigest()
        summary['pressure_file_sha256']=None if self.pressure_path is None else hashlib.sha256(self.pressure_path.read_bytes()).hexdigest()
        summary['contact_geometry']='closed Stanford mesh, original vertices preserved, complete six-region shell available for pressure and scan clearance'
        for j,e in enumerate(summary['events']):
            if e['first_contact'] is None:continue
            i=int(np.ceil(e['first_contact']*base.FPS));quat=data['bunny_quat'][:,j]
            angle=2*np.arccos(np.clip(abs(quat[i:]@quat[i]),0,1))
            e['max_rotation_after_impact_degrees']=float(np.rad2deg(angle.max()))
            near=data['region_clearance'][-1,j]
            e['final_support_regions_within_4mm']=[REGIONS[k] for k in np.flatnonzero((near>=-.004)&(near<.004))]
            e['final_world_spin_rad_s']=float(np.linalg.norm(data['bunny_angular_velocity'][-1,j]))
            e['final_relative_spin_rad_s']=float(np.linalg.norm(data['bunny_angular_velocity'][-1,j]-data['angular_velocity'][-1]))
            e['final_actual_scan_points_within_3mm']=int(data['support_span'][-1,j,0])
            e['final_support_transverse_span_m']=float(data['support_span'][-1,j,1])
            e['final_support_longitudinal_span_m']=float(data['support_span'][-1,j,2])
            e['final_support_longitudinal_fraction']=float(data['support_span'][-1,j,3])
            e['final_body_quaternion_wxyz']=data['bunny_quat'][-1,j].tolist()
            flight=(data['time']>=DEPARTURE[j]+1/base.FPS)&(data['time']<e['first_contact']-.5/base.FPS)
            if self.live_water:
                # The interval from release to belly contact includes
                # external impulses from the blade. Free intervals are
                # classified by summarize_lotus_contact from the load log.
                e.pop('free_flight_angular_momentum_max_deviation',None)
                e.pop('max_render_correction',None)
                e['peak_sampled_constraint_projection_m']=float(data['skin_lift'][:,j].max())
                e['end_world_center']=data['bunny_com'][-1,j].tolist()
            elif flight.any():
                L=data['bunny_angular_momentum'][flight,j]
                e['free_flight_angular_momentum_max_deviation']=float(np.max(np.linalg.norm(L-L[0],axis=1)))
            e['tank_contact_microsteps']=data['tank_contact_steps'][-1,j].tolist()
            # No projection onto the belly exists for off-body regions.
            e['final_clearance_per_region']={name:float(value) if np.isfinite(value) else None
                                              for name,value in zip(REGIONS,near)}


direction_id=np.arange(64)
z=1-2*(direction_id+.5)/len(direction_id)
az=direction_id*2.3999632297
PAIR_AXES=np.vstack((np.eye(3),np.stack((np.sqrt(1-z*z)*np.cos(az),np.sqrt(1-z*z)*np.sin(az),z),axis=1)))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--incident',type=Path,default=HERE/'cache/loaded_feedback/body_coupled.npz')
    a.add_argument('--output',type=Path,default=HERE/'rotation/cache/contact.npz')
    a.add_argument('--duration',type=float,default=base.DURATION)
    a.add_argument('--substeps',type=int,default=12)
    a.add_argument('--pressure',type=Path,default=None)
    args=a.parse_args()
    configure_scene()
    base.solve(args.incident,args.output,args.substeps,RigidSimulation(args.pressure),args.duration)
