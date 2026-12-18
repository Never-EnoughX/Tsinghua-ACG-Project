"""Gravity, unilateral scanned-sole contact, elastic belly, and a hydrostatic floating body."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ENTRY=HERE.parent/'tank_entry_v3'
sys.path.insert(0,str(ENTRY))
from body_deep import TankBody, matrix, quat_product, spin

FPS=24
DURATION=10.5
DEPARTURE=.875+1.75*np.arange(5)
DEPOT=np.array([.27,-3.65,1.10])
G=np.array([0.,0.,-9.81])
TARGETS=np.array([[-.38,.305],[.37,.315],[-.205,-.098],[.235,-.095],[0.,.327]])
RADII=1.22*np.array([.143,.145,.144,.143,.145])
FIGURINE_DENSITY=800.  # Total sealed mass divided by external displacement, kg/m^3.
YAW=np.deg2rad([8,-9,15,-12,4])
MODES=np.vstack((TARGETS,[0.,.09]))
WIDTH=np.array([.15]*5+[.43])
MODAL_MASS=np.array([37.]*5+[112.])
OMEGA=2*np.pi*np.array([3.3]*5+[2.25])
ZETA=np.array([.080]*5+[.125])


@lru_cache(maxsize=1)
def unit_scan_volume():
    with np.load(HERE/'cache/scan_closed.npz') as scan:
        tri=scan['vertices'].astype(float)[scan['faces']]
    # Oriented tetrahedra partition the watertight volume, even though this
    # scan has concavities. The coordinates are normalized by artist scale.
    return abs(np.einsum('ij,ij->',tri[:,0],np.cross(tri[:,1],tri[:,2])))/6.


def figurine_masses():
    return FIGURINE_DENSITY*unit_scan_volume()*RADII**3


def shapes(xy,pinned):
    d=xy[...,None,:]-MODES
    return pinned[...,None]*np.exp(-.5*np.sum(d*d,axis=-1)/WIDTH**2)


class Belly:
    def __init__(self):
        with np.load(HERE/'cache/skin.npz') as z:
            self.x,self.y=z['x'],z['y']
            self.height=z['height']
            self.weight=z['weight']
            self.vertices=z['belly_rest']
            self.verts_basis=shapes(self.vertices[:,:2],z['belly_weight'])
            self.sole,self.scan,self.hull=z['sole'],z['scan'],z['hull']
            self.seam=z['seam']
        self.origin=np.array([self.x[0],self.y[0]])
        self.dx=self.x[1]-self.x[0]
        xx,yy=np.meshgrid(self.x,self.y,indexing='ij')
        self.grid_basis=shapes(np.stack((xx,yy),axis=-1),self.weight)
        self.grid=np.concatenate((self.height[:,:,None],self.grid_basis),axis=-1)
        self.q=np.zeros(len(MODES))
        self.v=self.q.copy()

    def step(self,dt):
        self.v-=dt*(OMEGA**2*self.q+2*ZETA*OMEGA*self.v)
        self.q+=dt*self.v

    def geometry(self,xy):
        uv=(xy-self.origin)/self.dx
        u=np.clip(uv,[0,0],np.array(self.height.shape)-1.00001)
        ij=u.astype(np.int32)
        f=(u-ij).T
        a,b=f[0,:,None],f[1,:,None]
        i,j=ij.T
        g00,g10,g01,g11=self.grid[i,j],self.grid[i+1,j],self.grid[i,j+1],self.grid[i+1,j+1]
        factors=(1-b)*((1-a)*g00+a*g10)+b*((1-a)*g01+a*g11)
        return factors,(g00,g10,g01,g11,a,b),np.all((u==uv),axis=1)

    def probe(self,points):
        f,corners,inside=self.geometry(points[:,:2])
        coeff=np.r_[1.,self.q]
        gaps=np.where(inside,points[:,2]-f@coeff,np.inf)
        k=np.argmin(gaps)
        g00,g10,g01,g11,a,b=(arr[k] for arr in corners)
        dx=((1-b)*(g10-g00)+b*(g11-g01))@coeff/self.dx
        dy=((1-a)*(g01-g00)+a*(g11-g10))@coeff/self.dx
        normal=np.array([-dx,-dy,1.])
        normal/=np.linalg.norm(normal)
        return float(gaps[k]),points[k],f[k,1:],normal


def inverse(q):
    return q*np.array([1,-1,-1,-1])


class Toy:
    def __init__(self,j,belly,mass):
        self.j=j
        self.radius=RADII[j]
        self.mass=float(mass)
        self.sites=self.radius*belly.sole
        self.scan=self.radius*belly.scan
        self.hull=self.radius*belly.hull
        lo,hi=self.hull.min(axis=0),self.hull.max(axis=0)
        self.bounds=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        self.p=DEPOT.copy()
        self.v=np.zeros(3)
        self.q=spin([0.,0.,YAW[j]])
        self.mount=None
        self.active=False
        self.first=None
        self.belly_fraction=None

    def advance(self,t,dt,body,belly):
        p,q=body.pose()
        R=matrix(q)
        if not self.active:
            if t < DEPARTURE[self.j]-1e-8:
                return
            self.active=True
            flight=.95
            xy=TARGETS[self.j]
            f,_,_=belly.geometry(xy[None,:])
            target_local=np.r_[xy,float(f[0,0]+self.radius)]
            dest=p+R@target_local
            self.v=(dest-self.p-.5*G*flight**2)/flight
        if self.mount is not None:
            self.q=quat_product(q,self.mount)
        self.p+=dt*(self.v+.5*dt*G)
        self.v+=dt*G

    def points(self,p,R,full=False):
        bR=matrix(self.q)
        source=self.scan if full else self.sites
        return (self.p-p)@R+source@(bR.T@R)

    def contact(self,body,belly,t):
        p,q=body.pose()
        R=matrix(q)
        center=(self.p-p)@R
        if not self.active or center[2]>1.08 or np.any(abs(center[:2]-[0.,.1])>[.98,.79]):
            return 0.,1.
        gap,local,phi,n=belly.probe(self.points(p,R))
        if gap>.001:
            return 0.,gap
        nworld=R@n
        arm=R@(local-body.local_com)
        contact_v=body.velocity+np.cross(body.omega,arm)+(phi@belly.v)*R[:,2]
        relative=self.v-contact_v
        normal_speed=relative@nworld
        Iinv=R@body.inverse_inertia@R.T
        inv_pair=1/self.mass+1/body.mass
        axis=np.cross(arm,nworld)
        inv_n=inv_pair+axis@Iinv@axis+(n[2]**2)*np.sum(phi**2/MODAL_MASS)
        # Returning energy at a fast encounter models the resilient molded
        # sole; slow support is inelastic, preventing resting jitter.
        restitution=.38 if normal_speed < -1.35 else 0.
        J=max(0.,-(1+restitution)*normal_speed/inv_n)
        if self.first is None and J>0.:
            self.first=t
            self.belly_fraction=float(phi.max())
            self.mount=quat_product(inverse(q),self.q)
        tangent=relative-normal_speed*nworld
        vt=np.linalg.norm(tangent)
        jt=np.zeros(3)
        if vt>1e-8 and J>0.:
            d=tangent/vt
            a=np.cross(arm,d)
            dz=d@R[:,2]
            inv_t=inv_pair+a@Iinv@a+dz**2*np.sum(phi**2/MODAL_MASS)
            jt=-min(1.65*J,vt/inv_t)*d
        impulse=J*nworld+jt
        self.v+=impulse/self.mass
        body.velocity-=impulse/body.mass
        body.angular_momentum-=np.cross(arm,impulse)
        body.omega=Iinv@body.angular_momentum
        belly.v-=phi*(impulse@R[:,2])/MODAL_MASS
        if gap<0.:
            # Unilateral position stabilization uses the same Jacobian as the
            # impulse, distributing correction over both the toy and membrane.
            dl=-gap*n[2]/inv_n
            self.p+=dl*nworld/self.mass
            body.center_of_mass-=dl*nworld/body.mass
            belly.q-=phi*n[2]*dl/MODAL_MASS
        return J,gap


def entry_body_file():
    rebuilt=HERE/'cache/entry_water/body_coupled.npz'
    return rebuilt if rebuilt.is_file() else ENTRY/'cache/water_low/body_coupled.npz'


def load_float():
    body=TankBody()
    with np.load(entry_body_file()) as z:
        p,q=z['position'][-1],z['quaternion'][-1]
        body.quaternion=q.copy()
        R=matrix(q)
        body.center_of_mass=p+R@body.local_com
        body.velocity=z['velocity'][-1].copy()
        body.omega=z['angular_velocity'][-1].copy()
        body.angular_momentum=R@body.inertia@R.T@body.omega
        plane=z['incident_plane'][-1].copy()
    return body,plane


def pair_contacts(toys):
    # A candidate must overlap both world bounding boxes. The true Stanford
    # convex hull supplies support planes, including toes/ears. A finite set
    # of axes gives a conservative proxy; projection on a chosen separating
    # plane always clears both full meshes.
    angles=np.pi*np.arange(16)/16
    h=np.column_stack((np.cos(angles),np.sin(angles),np.zeros(16)))
    axes=np.vstack((h,[0.,0.,1.],.866*h+[0.,0.,.5],.866*h-[0.,0.,.5]))
    state=[]
    for toy in toys:
        if not toy.active:continue
        R=matrix(toy.q);box=toy.bounds@R.T+toy.p
        state.append((toy,R,box.min(axis=0),box.max(axis=0)))
    touched=[]
    for ia,(a,Ra,alo,ahi) in enumerate(state):
        for b,Rb,blo,bhi in state[:ia]:
            if np.any(ahi+.0008<blo) or np.any(bhi+.0008<alo):continue
            delta=a.p-b.p
            normal=delta/max(np.linalg.norm(delta),1.e-9)
            directions=np.vstack((axes,normal))
            coords_a=a.hull@(Ra.T@directions.T)+a.p@directions.T
            coords_b=b.hull@(Rb.T@directions.T)+b.p@directions.T
            d1=coords_a.min(0)-coords_b.max(0)
            d2=coords_b.min(0)-coords_a.max(0)
            separation=np.maximum(d1,d2)
            k=np.argmax(separation);gap=separation[k]
            if gap>.0008:continue
            n=directions[k] if d1[k]>=d2[k] else -directions[k]
            n=n/np.linalg.norm(n)
            w=1/a.mass+1/b.mass
            push=max(0.,-((a.v-b.v)@n))/w
            a.v+=n*push/a.mass;b.v-=n*push/b.mass
            displacement=max(0.,.0008-gap)/w
            a.p+=n*displacement/a.mass;b.p-=n*displacement/b.mass
            touched.append((a.j,b.j))
    return touched


def solve(incident=None,output=HERE/'cache/contact.npz',substeps=12,model=None,duration=DURATION,continuation=None):
    body,initial_plane=load_float()
    if continuation is None:
        belly=Belly() if model is None else model.belly()
        toys=[Toy(j,belly,m) for j,m in enumerate(figurine_masses())] if model is None else model.toys(belly,body.mass)
    dt=1/(FPS*substeps)
    n=round(duration*FPS)+1
    planes=np.repeat(initial_plane[None,:],n,axis=0)
    if incident:
        with np.load(incident) as z:
            for j in range(3):
                planes[:,j]=np.interp(np.arange(n)/FPS,z['time'],z['incident_plane'][:,j])
    out={k:[] for k in ('position','quaternion','velocity','angular_velocity','bunny_pos','bunny_quat','bunny_visible',
                         'bunny_velocity','mode_q','support_gap','contact_impulse','skin_lift')}
    times=np.arange(n)/FPS
    detail=[];pair_count=np.zeros((5,5),int)
    first=0
    if continuation is not None:
        body,belly,toys,model,out,detail,pair_count=continuation
        first=len(out['position'])
    for frame in range(first,len(times)):
        t=times[frame]
        frameJ=np.zeros(5)
        for ss in range(substeps if frame else 0):
            ts=t-1/FPS+(ss+1)*dt
            frac=(ss+.5)/substeps
            plane=(1-frac)*planes[frame-1]+frac*planes[frame]
            body.step(dt,lambda xy: plane[0]+xy@plane[1:])
            belly.step(dt)
            for toy in toys:
                toy.advance(ts-dt,dt,body,belly)
                if model is not None:
                    model.environment(toy,body,belly,plane,dt,frame)
            gaps=np.zeros(5); impulses=np.zeros(5)
            for toy in toys:
                impulses[toy.j],gaps[toy.j]=toy.contact(body,belly,ts)
            for a,b in (pair_contacts(toys) if model is None else model.pairs(toys)):pair_count[a,b]+=1
            if model is not None:
                model.micro(toys,ts)
            frameJ+=impulses
            detail.append((ts,gaps,impulses,np.array([a.p[2] if model is None else a.center[2] for a in toys])))
        p,q=body.pose();R=matrix(q)
        pp=np.asarray([a.p for a in toys]).copy()
        gaps=np.full(5,1.);lifts=np.zeros(5)
        for j,toy in enumerate(toys):
            c=(toy.p-p)@R
            if toy.active and (model is None or c[2]>-.24) and c[2]<1.04 and np.all(abs(c[:2]-[0.,.1])<[.98,.79]):
                cloud=toy.points(p,R,full=True)
                subset=cloud[cloud[:,2]<max(.75,c[2])]
                if len(subset):
                    gap,_,_,_=belly.probe(subset)
                    target_gap=.00055 if model is None else .0012
                    lifts[j]=max(0.,target_gap-gap)
                    if model is not None and lifts[j]>.045:
                        lifts[j]=0.
                    pp[j]+=lifts[j]*R[:,2]
                    gaps[j]=gap+lifts[j]
        rows=(p,q.copy(),body.velocity.copy(),body.omega.copy(),pp,np.array([a.q for a in toys]),
              t>=DEPARTURE-1e-8,np.array([a.v for a in toys]),belly.q.copy(),gaps,frameJ,lifts)
        for key,val in zip(out,rows):out[key].append(val)
        if model is not None:
            model.record(toys,pp,p,q,belly)
    data={k:np.stack(a) for k,a in out.items()}
    coeff=data['mode_q'];zdelta=(coeff@belly.verts_basis.T).astype('f')
    if model is not None:
        zdelta+=model.skin_delta()
    belly_delta=np.zeros((n,len(belly.vertices),3),dtype='f')
    belly_delta[:,:,2]=zdelta
    data.update(time=times,belly_rest=belly.vertices,belly_delta=belly_delta,local_com=body.local_com,
                frog_mass=body.mass,bunny_mass=np.array([b.mass for b in toys]),bunny_radius=RADII,departure=DEPARTURE,
                belly_grid_x=belly.x[::2],belly_grid_y=belly.y[::2],belly_grid_height=belly.height[::2,::2],
                belly_grid_delta=np.einsum('fk,xyk->fxy',coeff,belly.grid_basis[::2,::2]).astype('f'),
                incident_plane=planes)
    if model is not None:
        data.update(model.data())
        micro_t,micro_gap,micro_J,micro_z=(np.asarray(a) for a in zip(*detail))
        data.update(substep_time=micro_t,substep_gap=micro_gap.astype('f'),substep_normal_impulse=micro_J.astype('f'),
                    substep_bunny_com_z=micro_z.astype('f'))
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.partial')
    with tmp.open('wb') as file: np.savez_compressed(file,**data)
    tmp.replace(output)
    d_t,d_gap,d_J,d_z=(np.asarray(a) for a in zip(*detail))
    events=[]
    for j,toy in enumerate(toys):
        hit=toy.first
        if hit is None:
            events.append({'id':j+1,'first_contact':None});continue
        # The first free interval with visible sole clearance and subsequent
        # positive support impulse is the rebound reported to the renderer.
        contact=np.flatnonzero((d_t>=hit-1e-8)&(d_t<hit+.95)&(d_J[:,j]>1e-5))
        splits=np.flatnonzero(np.diff(contact)>2)
        arcs=[]
        for a in splits:
            s,e=contact[a],contact[a+1]
            peak=s+np.argmax(d_gap[s:e,j])
            rising=float(np.max(d_z[s:e+1,j])-d_z[s,j])
            # The membrane can recede faster than a still-descending toy
            # during initial compression. Only a free arc starting with
            # genuine upward motion counts as a bounce.
            low_so_far=np.flatnonzero((d_t>=hit-1e-8)&(d_t<=d_t[s]))
            crest=np.max(d_z[s:e+1,j])
            required_total_rise=.06 if model is None else .014
            if d_gap[peak,j]>.003 and rising>.005 and crest-np.min(d_z[low_so_far,j])>required_total_rise:
                arcs.append((s,e,peak))
        iv=np.where((d_t>=hit)&(d_t<hit+.8))[0]
        bounce=max(arcs,key=lambda v:d_gap[v[2],j]) if arcs else None
        world_rise=0.
        if bounce:
            s,e,_=bounce
            lo=np.where((d_t>=hit)&(d_t<=d_t[s]))[0]
            world_rise=float(np.max(d_z[s:e+1,j])-np.min(d_z[lo,j]))
        event={'id':j+1,'departure':float(DEPARTURE[j]),'first_contact':float(hit),
               'peak_relative_gap':float(d_gap[bounce[2],j]) if bounce else 0.,
               'world_rise_after_compression':world_rise,
               'airborne_world_rise':float(np.max(d_z[bounce[0]:bounce[1]+1,j])-d_z[bounce[0],j]) if bounce else 0.,
               'separation':float(d_t[bounce[0]]) if bounce else None,
               'recontact':float(d_t[bounce[1]]) if bounce else None,
               'bounce_apex':float(d_t[bounce[2]]) if bounce else None,
               'first_contact_belly_weight':toy.belly_fraction,'max_normal_impulse':float(d_J[iv,j].max()),
               'max_render_correction':float(data['skin_lift'][:,j].max()),
               'end_world_center':data['bunny_pos'][-1,j].tolist()}
        events.append(event)
    summary=dict(source_pose=str(entry_body_file().relative_to(HERE.parent)),seconds=duration,fps=FPS,
                 microsteps=substeps,gravity=9.81,frog_mass=body.mass,bunny_mass=[t.mass for t in toys],
                 maximum_seam_deformation=float(np.max(abs(zdelta[:,belly.seam]))),
                 peak_belly_dent=float(-zdelta.min()),intertoy_contact_steps=pair_count.tolist(),events=events,
                 incident_source=None if incident is None else incident.parent.name+'/'+incident.name,
                 incident_sha256=None if incident is None else hashlib.sha256(incident.read_bytes()).hexdigest(),
                 contact_archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 model='Three translational toy DOFs, fixed release orientation and co-rotation after first contact, unilateral scan-contact/friction and six elastic modes pinned at 597 seam vertices. The float exchanges linear/angular impulses and samples wet-volume buoyancy and drag.')
    if model is not None:
        model.report(summary,data)
    result=HERE/'results' if output.parent.resolve()==(HERE/'cache').resolve() else output.parent
    result.mkdir(exist_ok=True)
    payload=json.dumps(summary,indent=2,allow_nan=False)
    (result/(output.stem+'.json')).write_text(payload,encoding='utf8')
    print(payload,flush=True)
    return body,belly,toys,model,out,detail,pair_count


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--incident',type=Path);a.add_argument('--output',type=Path,default=HERE/'cache/contact.npz')
    a.add_argument('--substeps',type=int,default=12)
    args=a.parse_args()
    solve(args.incident,args.output,args.substeps)
