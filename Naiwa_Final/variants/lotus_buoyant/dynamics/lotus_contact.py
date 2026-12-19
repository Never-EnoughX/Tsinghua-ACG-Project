"""Two-way impulse contact between closed scanned figurines and a load-bearing biomimetic lotus.

The triangulated blade has mass-lumped membrane and plate-bending energy. Its
lowest finite-element modes advance independently; the petiole contributes
three translational and three rotational spring/damper coordinates at the hub.
All toy integration and contact are in SI units.
"""
import hashlib
from pathlib import Path
import numpy as np

from dynamics.bunny_contact import HERE,G,matrix,quat_product,spin
from dynamics.rotating_contact import cross
from dynamics.lotus_geometry import HUB,topology,stem_rest
from dynamics.contact_guard import minimum_blade_gap

SHEET_KG_M2=5.8
TENSION_N_M=310.
BENDING_NM=860.
MODES=44
REFERENCE_AREA_M2=4.504121230284742
HUB_MASS=62.
HUB_K=np.array([23500.,25500.,36500.])
HUB_I=np.array([27.,32.,20.])
HUB_KR=np.array([9900.,11200.,5400.])
START=np.array([.16,1.91,3.66,5.41,7.16])
# World XY and height above the local material surface. Velocity and spin
# are exactly zero when the support holding each figurine is removed.
DROP_XY=np.array([[-1.23,-.02],[-1.08,-.33],[-1.30,-.19],[-.875,-.085],[-1.297,-.217]])
DROP_HEIGHT=np.array([.49,.52,.48,.43,.561])
YAW=np.array([.10,.12,1.55,.25,.13])


def apply_modes(B,x):
    return np.einsum('ij,j->i',B,x,optimize=False)


def blade_basis(rest,faces,radii,cache=None):
    stamp=hashlib.sha256(rest.tobytes()+faces.tobytes()+np.array([SHEET_KG_M2,TENSION_N_M,BENDING_NM,MODES]).tobytes()).hexdigest()
    cache=cache or HERE/'cache/lotus_elastic_basis.npz'
    if cache.is_file():
        with np.load(cache) as data:
            if str(data['signature'])==stamp:return data['basis'],data['eigenvalue'],data['mass']
    p=rest[faces];n=len(rest);area=np.zeros(n);L=np.zeros((n,n))
    twice=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    for i in range(3):
        i1=(i+1)%3;i2=(i+2)%3
        a,b=faces[:,i1],faces[:,i2]
        np.add.at(area,faces[:,i],twice/6)
        cot=np.einsum('ij,ij->i',p[:,i1]-p[:,i],p[:,i2]-p[:,i])/(2*twice)
        for x,y,weights in ((a,a,cot),(b,b,cot),(a,b,-cot),(b,a,-cot)):
            np.add.at(L,(x,y),weights)
    # The same manufactured blade is distributed across the refined triangles.
    # This conserves its wet mass under a change of quadrature resolution.
    mass=area*(SHEET_KG_M2*REFERENCE_AREA_M2/area.sum())
    # The centre binding ring is fixed in the moving petiole frame. The
    # translational/rotational motion of that frame is integrated separately.
    free=radii>1/12+.005
    K=TENSION_N_M*L+BENDING_NM*(L.T@(L/area[:,None]))
    im=mass[free]**-.5
    eig,modes=np.linalg.eigh(K[np.ix_(free,free)]*im[:,None]*im[None,:])
    B=np.zeros((n,MODES));B[free]=im[:,None]*modes[:,:MODES];eig=eig[:MODES]
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,signature=stamp,basis=B,eigenvalue=eig,mass=mass)
    return B,eig,mass


class TriangleLookup:
    """Exact material-XY triangle location, with an immutable 2-D cell index."""
    def __init__(self,xy,faces,exhaustive=False):
        p=xy[faces]
        self.xy0=p[:,0];edges=np.stack((p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=-1)
        self.inv=np.linalg.inv(edges);self.exhaustive=exhaustive
        self.total_points=0;self.total_candidates=0
        self.origin=xy.min(0)-.0001;self.step=.0625
        shape=np.floor((xy.max(0)-self.origin)/self.step).astype(int)+1
        self.shape=shape;tiles=[[] for _ in range(np.prod(shape))]
        pad=2.e-6
        low=np.maximum(0,np.floor((p.min(1)-self.origin-pad)/self.step).astype(int))
        hi=np.minimum(shape-1,np.floor((p.max(1)-self.origin+pad)/self.step).astype(int))
        for i,(a,b) in enumerate(zip(low,hi)):
            for x in range(a[0],b[0]+1):
                for y in range(a[1],b[1]+1):tiles[x*shape[1]+y].append(i)
        self.table=np.full((len(tiles),max(map(len,tiles))),-1,np.int32)
        for i,items in enumerate(tiles):self.table[i,:len(items)]=items

    def _weights(self,xy,face):
        uv=np.einsum('...ij,...j->...i',self.inv[face],xy-self.xy0[face])
        inside=(uv[...,0]>=-1e-7)&(uv[...,1]>=-1e-7)&(uv.sum(axis=-1)<=1.0000001)
        return uv,inside

    def query(self,xy):
        self.total_points+=len(xy)
        if self.exhaustive:
            out=np.full(len(xy),-1,np.int32);bar=np.zeros((len(xy),3));all_faces=np.arange(len(self.inv))
            for start in range(0,len(xy),64):
                pts=xy[start:start+64]
                uv,inside=self._weights(pts[:,None,:],all_faces[None,:])
                self.total_candidates+=len(pts)*len(all_faces)
                valid=np.flatnonzero(inside.any(axis=1));face=np.argmax(inside[valid],axis=1)
                v=uv[valid,face];out[start+valid]=face;bar[start+valid]=np.c_[1-v.sum(1),v]
            return out,bar
        cells=np.floor((xy-self.origin)/self.step).astype(int)
        valid=np.all((cells>=0)&(cells<self.shape),axis=1)
        out=np.full(len(xy),-1,np.int32);bar=np.zeros((len(xy),3))
        ids=np.flatnonzero(valid)
        if not len(ids):return out,bar
        blocks=self.table[cells[ids,0]*self.shape[1]+cells[ids,1]]
        # Incremental vector lookup avoids repeating each entire Stanford
        # point cloud over every possible triangle in an occupied cell.
        pending=np.arange(len(ids))
        for col in range(blocks.shape[1]):
            if not len(pending):break
            face=blocks[pending,col];alive=face>=0
            pending=pending[alive];face=face[alive]
            if not len(pending):break
            g=ids[pending]
            uv,inside=self._weights(xy[g],face)
            self.total_candidates+=len(face)
            use=g[inside];v=uv[inside]
            out[use]=face[inside];bar[use]=np.c_[1-v.sum(1),v]
            pending=pending[~inside]
        return out,bar


class LotusSystem:
    def __init__(self,reference_lookup=False,resolution=None):
        self.rest_vertices,self.faces,self.radii,self.theta=topology(*(resolution or ()))
        # Different libm implementations can differ by a few ulps in sin,
        # exp and pow. An eigensystem computed from those slightly different
        # coordinates can have different signs or even rotated subspaces.
        # Use the exact material coordinates of the archived basis only when
        # the regenerated topology and geometry agree to roundoff. The
        # bit-exact material hash is still checked on every wet restart.
        reference=HERE/'cache/lotus_reference.npz'
        if resolution is None and reference.is_file():
            with np.load(reference,allow_pickle=False) as data:
                stored=data['leaf_rest']
                if (self.rest_vertices.shape==stored.shape and np.array_equal(data['leaf_triangles'],self.faces)
                        and np.allclose(stored,self.rest_vertices,atol=1.e-12,rtol=0.)
                        and np.allclose(data['r'],self.radii,atol=1.e-13,rtol=0.)
                        and np.allclose(data['theta'],self.theta,atol=1.e-13,rtol=0.)):
                    self.rest_vertices=stored
        self.rest=self.rest_vertices-HUB
        self.lookup=TriangleLookup(self.rest[:,:2],self.faces,exhaustive=reference_lookup)
        basis_cache=(HERE/'.work'/f'leaf_compare_basis_{resolution[0]}x{resolution[1]}.npz') if resolution else None
        self.B,self.eig,self.mass=blade_basis(self.rest,self.faces,self.radii,basis_cache)
        self.material_signature=hashlib.sha256(self.rest.tobytes()+self.faces.tobytes()+
                                              self.B.tobytes()+self.eig.tobytes()).hexdigest()
        self.omega0=np.sqrt(self.eig)
        self.force_g=(self.mass*G[2])@self.B
        self.q=self.force_g/self.eig
        self.dq=np.zeros(MODES)
        self.total_mass=HUB_MASS+self.mass.sum()
        self.hub=HUB+self.total_mass*G/HUB_K
        self.v=np.zeros(3);self.quat=np.array([1.,0.,0.,0.])
        self.w=np.zeros(3);self.Iw=np.diag(1/HUB_I)
        self.stem0,self.stem_param,self.stem_radius=stem_rest()
        self.spawn_time=START.copy();self.drop_xy=DROP_XY.copy()
        self.drop_height=DROP_HEIGHT.copy();self.yaw=YAW.copy()
        self.log=[];self.entries=np.full(5,np.nan);self.initial_velocity=np.zeros((5,3))
        with np.load(HERE/'cache/scan_closed.npz') as scan:
            self.visible_scan_ids=np.unique(scan['faces'])
        self.first=np.full(5,np.nan);self.last=np.full(5,np.nan)
        self.clear_time=np.full(5,np.nan);self.armed=np.zeros(5,bool)
        self.last_com=np.full((5,3),np.nan);self.last_v=np.full((5,3),np.nan)
        self.last_quat=np.full((5,4),np.nan);self.last_L=np.full((5,3),np.nan)
        self.logged_departure=[None]*5;self.rest_loaded_q=self.q.copy()
        self.max_bend=0.;self.max_hub_travel=0.;self.max_clearance_correction=0.
        self.max_exact_split=0.;self.exact_split_count=0
        self._step_id=0;self._shape_id=-1

    def shape(self):
        if self._shape_id!=self._step_id:
            self.R=matrix(self.quat)
            self.local=self.rest.copy();self.local[:,2]+=apply_modes(self.B,self.q)
            p=self.local[self.faces];n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
            self.normals=n/np.linalg.norm(n,axis=1)[:,None]
            self.Iw=(self.R/HUB_I)@self.R.T
            self._shape_id=self._step_id
        return self.local

    def step(self,dt):
        self.shape()
        # Backward Euler for the linear elastic/damping components. Gravity is
        # rotated into the current blade frame, keeping its static sag at rest.
        normal_gravity=self.R[2,2]*self.force_g
        self.dq=(self.dq+dt*(normal_gravity-self.eig*self.q))/(1+dt*.118*self.omega0+dt*dt*self.eig)
        self.q+=dt*self.dq
        d=self.hub-HUB
        c=.19*2*np.sqrt(self.total_mass*HUB_K)
        self.v=(self.v+dt*(G-HUB_K*d/self.total_mass))/(1+dt*c/self.total_mass+dt*dt*HUB_K/self.total_mass)
        self.hub+=dt*self.v
        sine=np.linalg.norm(self.quat[1:]);angle=2*np.arctan2(sine,self.quat[0])
        rotvec=self.quat[1:]*(angle/sine if sine>1.e-12 else 2.)
        damping=.19*2*np.sqrt(HUB_I*HUB_KR)
        self.w=(self.w-dt*HUB_KR*rotvec/HUB_I)/(1+dt*damping/HUB_I+dt*dt*HUB_KR/HUB_I)
        self.quat=quat_product(spin(dt*self.w),self.quat);self.quat/=np.linalg.norm(self.quat)
        self._step_id+=1
        self.max_hub_travel=max(self.max_hub_travel,np.linalg.norm(self.hub-(HUB+self.total_mass*G/HUB_K)))

    def surface_at_world_xy(self,xy):
        self.shape()
        # Newton iteration for vertical intersection with this moving blade.
        guess=np.array([*xy,self.hub[2]])
        for _ in range(4):
            local=(guess-self.hub)@self.R
            face,weight=self.lookup.query(local[None,:2])
            if face[0]<0:raise ValueError('Release point lies outside the leaf')
            tri=self.faces[face[0]];pt=(weight[0]@self.local[tri])@self.R.T+self.hub
            n=self.R@self.normals[face[0]]
            guess[2]+=((pt-guess)@n)/n[2]
        return guess

    def advance_toy(self,toy,t,dt):
        j=toy.j
        if not toy.active:
            if t+1.e-8<self.spawn_time[j]:return
            spawn=self.surface_at_world_xy(self.drop_xy[j])
            toy.q=spin([0.,0.,self.yaw[j]]);toy.L.fill(0.);toy.v.fill(0.)
            toy.center=spawn+np.array([0.,0.,self.drop_height[j]])
            toy.active=True;toy.refresh();self.entries[j]=t;self.armed[j]=True
        toy.center+=dt*(toy.v+.5*dt*G);toy.v+=dt*G
        midq=quat_product(spin(.5*dt*toy.omega),toy.q)
        mid=matrix(midq)
        toy.q=quat_product(spin(dt*(mid@toy.inverse@mid.T@toy.L)),toy.q)
        toy.q/=np.linalg.norm(toy.q);toy.refresh()

    def _apply(self,toy,J,arm,hubarm,phi):
        p0=toy.mass*toy.v.copy()
        h0=self.total_mass*self.v.copy()
        toy.impulse(J,arm);self.v-=J/self.total_mass
        self.w-=self.Iw@cross(hubarm,J)
        self.dq-=phi*(J@self.R[:,2])
        return toy.mass*toy.v-p0,self.total_mass*self.v-h0

    def _surface_points(self,toy):
        """Conservative material-tile height bounds cull the complete scan.

        Each tile's maximum and minimum are extrema over *all* incident full
        blade triangles. Only points that cannot enter this contact slab are
        omitted before the unchanged barycentric narrow phase.
        """
        if not hasattr(toy,'leaf_shell_vertices'):
            toy.leaf_shell_vertices=toy.scan[self.visible_scan_ids]
        world=toy.leaf_shell_vertices@toy.rot.T+toy.p
        local=(world-self.hub)@self.R
        xy=local[:,:2]
        grid=self.lookup
        ij=np.floor((xy-grid.origin)/grid.step).astype(np.int32)
        ids=np.flatnonzero(np.all((ij>=0)&(ij<grid.shape),axis=1))
        if not len(ids):return world[:0],local[:0]
        tiles=ij[ids,0]*grid.shape[1]+ij[ids,1]
        if getattr(self,'_bounds_id',-1)!=self._step_id:
            heights=self.local[self.faces,2]
            tri_top=np.r_[heights.max(axis=1),-np.inf]
            tri_bottom=np.r_[heights.min(axis=1),np.inf]
            self._tile_top=tri_top[grid.table].max(axis=1)
            self._tile_bottom=tri_bottom[grid.table].min(axis=1)
            self._bounds_id=self._step_id
        z=local[ids,2]
        ids=ids[(z<=self._tile_top[tiles]+.005)&(z>=self._tile_bottom[tiles]-.065)]
        return world[ids],local[ids]

    def apply_external_nodal_impulses(self,world_J):
        self.shape();net=np.asarray(world_J,dtype=float)
        if net.shape!=self.rest.shape:raise ValueError('One world-space impulse vector is required per blade vertex')
        self.v+=net.sum(axis=0)/self.total_mass
        self.w+=self.Iw@np.cross(self.local@self.R.T,net).sum(axis=0)
        self.dq+=np.einsum('nm,n->m',self.B,net@self.R[:,2])

    def _clear_material(self,toy):
        """Remove residual drift against all simultaneous scanned support points.

        The first deformable correction at one foot can leave another foot
        inside its neighbouring triangle. Shared translations along material
        +Z preserve each point's barycentric coordinates and relative momentum.
        """
        self.shape()
        # A scan edge may straddle a ridge even with all vertices above
        # the blade. Clip both actual triangles in the material plane.
        g=minimum_blade_gap(toy,self,.00010)
        if g>=.00010 or g<-.065:return
        shift=.00035-g
        self.max_exact_split=max(self.max_exact_split,shift);self.exact_split_count+=1
        relative=self.R[:,2]*shift
        toy.center+=relative*self.total_mass/(self.total_mass+toy.mass)
        self.hub-=relative*toy.mass/(self.total_mass+toy.mass)
        toy.refresh();self._step_id+=1

    def apply_external_stem_impulses(self,world_J):
        self.shape()
        J=np.asarray(world_J,dtype=float)
        if J.shape!=self.stem0.shape:raise ValueError('One world-space impulse vector is required per petiole node')
        s=self.stem_param
        h=s*s*(3-2*s);k=s*s*(s-1)
        tangent=self.stem0[-1]-self.stem0[-2];tangent/=np.linalg.norm(tangent)
        length=np.linalg.norm(np.diff(self.stem0,axis=0),axis=1).sum()
        lever=k[:,None]*length*(self.R@tangent)
        self.v+=np.einsum('i,ij->j',h,J)/self.total_mass
        self.w+=self.Iw@np.cross(lever,J).sum(axis=0)

    def get_state(self):
        return {**{key:getattr(self,key).copy() for key in ('q','dq','hub','v','quat','w')},
                'lotus_material_sha256':np.array(self.material_signature)}

    def material_description(self):
        tris=self.rest[self.faces]
        area=.5*np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1).sum()
        return dict(constitutive_model='Linear isotropic prestressed plate on the curved material surface. Raised radial relief and the corrugated rim are part of the rest geometry. Effective membrane tension and bending rigidity are spatially uniform.',
                    reduction='44 transverse finite-element modes in a six-degree-of-freedom spring-damped petiole frame.',
                    calibrated_reference_area_m2=REFERENCE_AREA_M2,triangulated_surface_area_m2=float(area),
                    nominal_areal_density_kg_m2=SHEET_KG_M2,conserved_wet_blade_mass_kg=float(self.mass.sum()),
                    equivalent_bending_rigidity_Nm=BENDING_NM,equivalent_membrane_tension_N_m=TENSION_N_M,
                    petiole_effective_mass_kg=HUB_MASS,petiole_translation_spring_N_m=HUB_K.tolist(),
                    petiole_angular_spring_Nm_rad=HUB_KR.tolist(),petiole_rotational_inertia_kg_m2=HUB_I.tolist())

    def set_state(self,state):
        if str(state.get('lotus_material_sha256',''))!=self.material_signature:
            raise ValueError('The wet blade restart uses a different material, modal basis or mesh')
        for key in ('q','dq','hub','v','quat','w'):
            value=np.asarray(state[key],dtype=float)
            if value.shape!=getattr(self,key).shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid petiole/blade restart field {key}')
            setattr(self,key,value.copy())
        self._step_id+=1

    def refresh_unreleased(self):
        """Adopt scene release settings on restart only for still absent toys."""
        ids=np.flatnonzero(~np.isfinite(self.entries))
        self.drop_xy[ids]=DROP_XY[ids];self.drop_height[ids]=DROP_HEIGHT[ids]
        self.yaw[ids]=YAW[ids];self.spawn_time[ids]=START[ids]

    def contact(self,toy,dt,t):
        j=toy.j
        if not toy.active or not self.armed[j]:return 0.
        self.shape();r=self.R;up=r[:,2]
        c=(toy.center-self.hub)@r
        if c[0]>1.68 or c[2]<-.98 or abs(c[1])>1.6:
            self.armed[j]=False
            if np.isfinite(self.last[j]):
                self.clear_time[j]=t
                self.logged_departure[j]=(t,toy.center.copy(),toy.v.copy(),toy.q.copy(),toy.L.copy())
            return 0.
        if c[2]>1.1:return 0.
        # Bbox rejects air and the far side of the leaf before allocating the
        # exact scan. This broad phase includes the entire rotated scan hull.
        small=(toy.hull@toy.rot.T+toy.p-self.hub)@r
        if np.any(small[:,:2].min(axis=0)>self.local[:,:2].max(axis=0)) or np.any(small[:,:2].max(axis=0)<self.local[:,:2].min(axis=0)):
            return 0.
        points,local=self._surface_points(toy)
        if not len(points):return 0.
        face,bar=self.lookup.query(local[:,:2]);sel=np.flatnonzero(face>=0)
        if not len(sel):
            self._clear_material(toy)
            return 0.
        f=face[sel];z=(self.local[self.faces[f],2]*bar[sel]).sum(axis=1)
        gap=(local[sel,2]-z)*self.normals[f,2]
        eligible=np.flatnonzero((gap<.0014)&(gap>-.06))
        if not len(eligible):
            self._clear_material(toy)
            return 0.
        s=[]
        for k in eligible[np.argsort(gap[eligible])]:
            if not s or ((points[sel[s]]-points[sel[k]])**2).sum(axis=1).min()>.05**2:s.append(k)
            if len(s)==4:break
        s=np.array(s);ind=sel[s];face=f[s];arms=points[ind]-toy.center
        normal=self.normals[face]@r.T;hubarm=points[ind]-self.hub
        phi=np.einsum('ni,nij->nj',bar[ind],self.B[self.faces[face]])
        def inverse(k,d):
            ta=cross(arms[k],d);la=cross(hubarm[k],d)
            return 1/toy.mass+ta@toy.inv_world@ta+1/self.total_mass+la@self.Iw@la+(up@d)**2*(phi[k]@phi[k])
        def speed(k):
            return (toy.v+cross(toy.omega,arms[k])-self.v-cross(self.w,hubarm[k])-up*(phi[k]@self.dq))
        targets=[max(0.,-.055*(speed(k)@n)) if speed(k)@n<-.85 else 0. for k,n in enumerate(normal)]
        N=np.zeros(len(s));T=np.zeros((len(s),3));linear=np.zeros(3);reaction=np.zeros(3)
        for sweep in range(5):
            row=range(len(s)) if sweep%2==0 else reversed(range(len(s)))
            for k in row:
                n=normal[k];v=speed(k)
                after=max(0.,N[k]+(targets[k]-v@n)/inverse(k,n))
                J=(after-N[k])*n
                a,b=self._apply(toy,J,arms[k],hubarm[k],phi[k]);linear+=a;reaction+=b;N[k]=after
                v=speed(k);tv=v-(v@n)*n;ss=np.linalg.norm(tv)
                if ss>1e-7:
                    d=tv/ss;after=T[k]-tv/inverse(k,d)
                    after*=min(1.,.165*N[k]/max(1e-15,np.linalg.norm(after)))
                    J=after-T[k];T[k]=after
                    a,b=self._apply(toy,J,arms[k],hubarm[k],phi[k]);linear+=a;reaction+=b
        J=N.sum()
        if J>1.e-6:
            if not np.isfinite(self.first[j]):self.first[j]=t
            self.last[j]=t
            point=np.average(points[ind],weights=N+.00000001,axis=0)
            f0=face[np.argmax(N)];bend=np.mean(self.B[self.faces[f0]],axis=0)@(self.q-self.rest_loaded_q)
            self.max_bend=max(self.max_bend,abs(bend))
            self.log.append((t,j,J,*linear,*reaction,*point,np.linalg.norm(T,axis=1).sum(),bend,float(gap[s].min())))
        if gap[s[0]]<.00025:
            n=normal[0];depth=.00045-gap[s[0]]
            self.max_clearance_correction=max(self.max_clearance_correction,depth)
            # Split drift correction using the translational and elastic
            # compliance. This moves both sides and never adds velocity.
            inverse_mass=1/toy.mass+1/self.total_mass+(up@n)**2*(phi[0]@phi[0])
            impulse=depth/inverse_mass
            toy.center+=n*impulse/toy.mass;self.hub-=n*impulse/self.total_mass
            self.q-=phi[0]*(n@up)*impulse
            toy.refresh();self._step_id+=1
        self._clear_material(toy)
        if J>1.e-6:
            self.last_com[j]=toy.center;self.last_v[j]=toy.v
            self.last_quat[j]=toy.q;self.last_L[j]=toy.L
        return J

    def paint_state(self):
        self.shape();arms=self.local@self.R.T
        v=self.v+np.cross(self.w,arms)+apply_modes(self.B,self.dq)[:,None]*self.R[:,2]
        s=self.stem_param
        # Hermite tip translation and rotation preserve the soil clamp and the
        # blade-tip tangent. The shaft is the visible reduced-order petiole.
        h=s*s*(3-2*s);k=s*s*(s-1)
        tangent=self.stem0[-1]-self.stem0[-2];tangent/=np.linalg.norm(tangent)
        L=np.linalg.norm(np.diff(self.stem0,axis=0),axis=1).sum()
        tilt=self.R@tangent-tangent
        stem=self.stem0+h[:,None]*(self.hub-HUB)+k[:,None]*L*tilt
        sv=h[:,None]*self.v+k[:,None]*L*cross(self.w,self.R@tangent)
        return dict(vertices=arms+self.hub,velocity=v,stem=stem,stem_velocity=sv,
                    hub=self.hub.copy(),quaternion=self.quat.copy(),stem_radius=self.stem_radius)

    def dump_audit(self):
        return dict(leaf_contact_log=np.array(self.log,dtype=float).reshape(-1,15),
                    leaf_spawn_time=self.entries,leaf_first_contact=self.first,leaf_last_contact=self.last,
                    leaf_cleared_time=self.clear_time,leaf_material_r=self.radii,leaf_material_theta=self.theta,
                    leaf_exit_com=self.last_com,leaf_exit_velocity=self.last_v,
                    leaf_exit_quat=self.last_quat,leaf_exit_angular_momentum=self.last_L,
                    leaf_triangles=self.faces,leaf_rest_vertices=self.rest_vertices,leaf_stem_radius=self.stem_radius,
                    leaf_static_q=self.rest_loaded_q,leaf_max_deflection_m=np.asarray(self.max_bend),
                    leaf_max_hub_travel_m=np.asarray(self.max_hub_travel),
                    leaf_residual_split_count=np.asarray(self.exact_split_count),
                    leaf_max_residual_split_m=np.asarray(self.max_exact_split))
