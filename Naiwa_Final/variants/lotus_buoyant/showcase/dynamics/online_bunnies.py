"""Live mechanical side of the 192 Hz fluid / deformable character / toy coupling."""
import json
import hashlib
from pathlib import Path
import numpy as np

from dynamics import bunny_contact as base
from dynamics import rotating_contact as rigid
from dynamics.lotus_contact import LotusSystem
from dynamics.support_search import ScanTree,SurfaceBounds
from dynamics.pressure_body import advance_body, apply_skin, report_volume, GlassContact, RecordedPressure


class OnlineBunnies:
    water_dt=1/192
    mechanical_dt=1/384

    def __init__(self,restore_wet_blade=True):
        rigid.configure_scene()
        self.body,self.plane=base.load_float()
        with np.load(base.HERE/'cache/geometry/skin_surface.npz') as skin:
            self.body.glass = GlassContact(skin['points'])
        self.model=rigid.RigidSimulation()
        self.model.live_water=True
        self.skin=self.model.belly()
        self.toys=self.model.toys(self.skin,self.body.mass)
        self.scan_trees=[ScanTree(rigid.visible_scan(toy)) for toy in self.toys]
        self.support_method='bvh'
        self.support_bench_frames=[]
        self.leaf=LotusSystem()
        plant_restart=base.HERE/'cache/entry_water/plant_restart.npz'
        if restore_wet_blade and plant_restart.is_file():
            with np.load(plant_restart,allow_pickle=False) as entry:
                self.leaf.set_state(dict(entry))
        self.spawn=np.asarray(self.leaf.spawn_time,dtype=float)
        base.DEPARTURE[:]=self.spawn
        self.leaf_rows={}
        self.leaf_load=[]
        self.n=0
        self.step_lifts=np.zeros(5)
        self.gaps=np.ones(5)
        self.maximum_raw_projection=np.zeros(5)
        self.large_projection_count=np.zeros(5,dtype=int)
        self.rejected_side_projection=np.zeros(5,dtype=int)
        self.frame_impulse=np.zeros(5)
        self.pair_count=np.zeros((5,5),dtype=int)
        self.detail=[]
        self.planes=[]
        self.fluid_applied=[]
        self.fluid_angular_applied=[]
        self.last_applied_impulse=np.zeros((5,3))
        self.last_applied_angular_impulse=np.zeros((5,3))
        keys=('position','quaternion','velocity','angular_velocity','bunny_pos','bunny_quat','bunny_visible',
              'bunny_velocity','mode_q','support_gap','contact_impulse','skin_lift')
        self.out={key:[] for key in keys}
        self.capture()

    @property
    def time(self):
        return self.n*self.water_dt

    def restore_unloaded_material(self):
        """Refresh an unloaded pre-impact checkpoint while preserving the flight and fluid state."""
        if any(t.first is not None for t in self.toys):
            raise ValueError('Material replacement is only valid before the first impact')
        if max(abs(self.skin.q).max(),abs(self.skin.v).max(),abs(self.skin.d).max(),abs(self.skin.dv).max())>1.e-11:
            raise ValueError('The saved tissue is already loaded')
        rigid.configure_scene()
        fresh=self.model.belly()
        for field in ('x','y','height','weight','vertices'):
            if not np.array_equal(getattr(fresh,field),getattr(self.skin,field)):
                raise ValueError('The saved skin geometry does not match the material model')
        fresh.scan=self.skin.scan
        self.skin=fresh

    def pose(self):
        b=self.body;s=self.skin;p,q=b.pose()
        B=s.grid_basis[::2,::2]
        grid=np.einsum('ijk,k->ij',B,s.q)+(s.Bx[::2]@s.d@s.By[::2].T)*s.weight[::2,::2]
        vgrid=np.einsum('ijk,k->ij',B,s.v)+(s.Bx[::2]@s.dv@s.By[::2].T)*s.weight[::2,::2]
        leaf={f'leaf_{key}':val for key,val in self.leaf.paint_state().items()}
        return dict(time=self.time,position=p,quaternion=q,velocity=b.velocity.copy(),angular_velocity=b.omega.copy(),
                    local_com=b.local_com,frog_mass=b.mass,belly_grid_x=s.x[::2],belly_grid_y=s.y[::2],
                    belly_grid_height=s.height[::2,::2],belly_grid_delta=grid,belly_grid_velocity=vgrid,
                    bunny_pos=np.array([a.p for a in self.toys]),bunny_quat=np.array([a.q for a in self.toys]),
                    bunny_com=np.array([a.center for a in self.toys]),bunny_velocity=np.array([a.v for a in self.toys]),
                    bunny_angular_velocity=np.array([a.omega for a in self.toys]),
                    bunny_visible=np.array([a.active for a in self.toys]),bunny_radius=base.RADII,**leaf)

    def boundary_projection(self):
        """Full displayed scan against actual total deformed height after the pair constraints."""
        b=self.body;s=self.skin;p,q=b.pose();R=base.matrix(q)
        field=None
        probe=(self.n%48==0 and (not self.support_bench_frames or self.support_bench_frames[-1][0]!=self.n))
        cases=[]
        self.gaps.fill(1.);self.step_lifts.fill(0.)
        for j,toy in enumerate(self.toys):
            c=(toy.p-p)@R
            if not toy.active or c[2]<=-.24 or np.any(abs(c[:2]-[0.,.1])>[1.03,.86]):
                continue
            if (toy.center-p)@R[:,2]-toy.reach>s.support_ceiling():
                continue
            if field is None:
                heights=s.grid[:,:,0]+np.einsum('ijk,k->ij',s.grid_basis,s.q)
                field=SurfaceBounds(heights,s.origin,s.dx,make_tiles=self.support_method=='bvh')
            gap,vertex,i,k,_=self.scan_trees[j].query(field,toy.rot.T@R,c,max(.75,c[2]),self.support_method)
            if probe:
                cases.append((j,c,toy.rot.T@R,max(.75,c[2])))
            if vertex<0:continue
            lift=max(0.,rigid.SCAN_CLEARANCE-gap)
            self.maximum_raw_projection[j]=max(lift,self.maximum_raw_projection[j])
            if lift>.045:
                self.large_projection_count[j]+=1
                # A toy arriving from above the elastic belly remains on its
                # upper surface. Height queries on the vertical body silhouette
                # can otherwise falsely pull an already submerged toy upward.
                surface_is_belly=s.weight[i,k]>.05 and c[2]>-.05
                if not surface_is_belly:
                    self.rejected_side_projection[j]+=1
                    lift=0.
            # A split position correction carries no kinetic or angular
            # impulse. It is shared by both physical and optical boundaries.
            toy.center+=lift*R[:,2];toy.refresh()
            self.step_lifts[j]=lift
            self.gaps[j]=gap+lift
        if cases:
            self.support_bench_frames.append((self.n,field.h.copy(),cases))

    def advance(self,incident_plane,impulse,angular_impulse,*,frog_load=None,observe=None):
        plane=np.asarray(incident_plane,dtype=float)
        linear=np.asarray(impulse,dtype=float)
        angular=np.asarray(angular_impulse,dtype=float)
        if plane.shape!=(3,) or linear.shape!=(5,3) or angular.shape!=(5,3):
            raise ValueError('Expected incident plane (3,), world impulse and angular impulse (5,3)')
        if not(np.isfinite(plane).all() and np.isfinite(linear).all() and np.isfinite(angular).all()):
            raise ValueError('Nonfinite pressure or surface data')
        self.last_applied_impulse.fill(0.);self.last_applied_angular_impulse.fill(0.)
        dt=self.mechanical_dt
        # Offline audits replay measured loads. The old CPU-only drop search
        # deliberately sets live_water=False and has no pressure field.
        if self.model.live_water and frog_load is None:
            if not hasattr(self,'recorded_pressure'):
                self.recorded_pressure = RecordedPressure(base.HERE/'cache')
            frog_load = self.recorded_pressure.get(self.n,linear,angular)
        if frog_load is not None:
            rigid_load, modes, tissue = frog_load
        self.applied_body = np.zeros(6)
        for h in range(2):
            ts=(self.n*2+h+1)*dt
            if frog_load is None:
                self.body.step(dt,lambda xy:plane[0]+xy@plane[1:])
            else:
                self.applied_body += advance_body(self.body, dt, .5 * rigid_load)
                apply_skin(self.skin, base.MODAL_MASS, modes, tissue, .5)
            self.skin.step(dt)
            self.leaf.step(dt)
            for j,toy in enumerate(self.toys):
                self.leaf.advance_toy(toy,ts-dt,dt)
                if not toy.active:continue
                previous_v=toy.v.copy();previous_L=toy.L.copy()
                toy.v+=.5*linear[j]/toy.mass
                toy.L+=.5*angular[j]
                self.last_applied_impulse[j]+=toy.mass*(toy.v-previous_v)
                self.last_applied_angular_impulse[j]+=toy.L-previous_L
                toy.omega=toy.inv_world@toy.L
                self.model.environment(toy,self.body,self.skin,plane,dt,self.n//8+1)
            leaf_load=np.zeros(5)
            for j,toy in enumerate(self.toys):
                if toy.active:
                    leaf_load[j]=self.leaf.contact(toy,dt,ts)
            self.leaf_load.append(leaf_load)
            impulses=np.zeros(5);gaps=np.ones(5)
            for j,toy in enumerate(self.toys):
                impulses[j],gaps[j]=toy.contact(self.body,self.skin,ts,self.scan_trees[j],dt,self.support_method)
            self.model.now=ts
            pairs=self.model.pairs(self.toys)
            for a,b in pairs:
                self.pair_count[a,b]+=1
            for toy in self.toys:
                self.model.body_sides(toy,self.body,self.skin,ts)
            self.boundary_projection()
            if pairs:
                # Contact chains such as belly / figurine / figurine couple
                # two unilateral gaps. Iterate positions, not the impulses.
                lifts=self.step_lifts.copy()
                for _ in range(6):
                    if not self.model.pairs(self.toys,project_only=True):break
                    self.boundary_projection()
                    lifts+=self.step_lifts
                self.step_lifts[:]=lifts
            # Belly, flank and rabbit contact can move a previously cleared
            # toy back into a pane. Resolve any remaining penetration before
            # sampling, including the substeps between movie frames.
            for toy in self.toys:
                self.model.glass_contacts(toy,residual_only=True)
            self.model.micro(self.toys,ts)
            if observe is not None:
                observe(self,ts)
            self.frame_impulse+=impulses
            self.detail.append((ts,gaps,impulses,np.array([toy.center[2] for toy in self.toys])))
        self.n+=1
        self.plane=plane.copy()
        self.fluid_applied.append(self.last_applied_impulse.copy())
        self.fluid_angular_applied.append(self.last_applied_angular_impulse.copy())
        if self.n%8==0:
            report_volume(self.body, plane)
            self.capture()
        return self.pose()

    def capture(self):
        b=self.body;s=self.skin;p,q=b.pose()
        pp=np.array([toy.p for toy in self.toys])
        rows=(p,q,b.velocity.copy(),b.omega.copy(),pp,np.array([t.q for t in self.toys]),
              np.array([a.active for a in self.toys]),np.array([t.v for t in self.toys]),s.q.copy(),self.gaps.copy(),
              self.frame_impulse.copy(),self.step_lifts.copy())
        for key,row in zip(self.out,rows):self.out[key].append(row)
        self.model.record(self.toys,pp,p,q,s)
        for name,val in self.leaf.paint_state().items():
            self.leaf_rows.setdefault(name,[]).append(np.array(val,copy=True))
        self.planes.append(self.plane.copy())
        self.frame_impulse.fill(0.)

    def save(self,output):
        if self.n%8 or self.n==0:
            raise ValueError('Save at a completed 24 fps sample')
        # A resumed worker has freshly imported module constants. The common
        # archive writer must receive the schedule actually used by this
        # continuous leaf simulation.
        base.DEPARTURE[:]=self.spawn
        output=Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        applied=output.with_name(output.stem+'_online_fluid.npz')
        np.savez_compressed(applied,time=np.arange(len(self.planes))/base.FPS,incident_plane=self.planes,
                            substep_end_time=(np.arange(self.n)+1)*self.water_dt,
                            impulse=np.array(self.fluid_applied),angular_impulse=np.array(self.fluid_angular_applied))
        state=(self.body,self.skin,self.toys,self.model,self.out,self.detail,self.pair_count)
        base.solve(applied,output,16,self.model,self.time,continuation=state)
        leaf_path=output.with_name('lotus.npz' if output.stem=='contact' else output.stem+'_lotus.npz')
        tmp=leaf_path.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,time=np.arange(len(self.planes))/base.FPS,
                                **{k:np.asarray(v,dtype=np.float32) for k,v in self.leaf_rows.items()},
                                faces=np.asarray(self.leaf.faces,dtype=np.int32),spawn_time=self.spawn,
                                substep_time=np.arange(1,len(self.leaf_load)+1)*self.mechanical_dt,
                                leaf_normal_impulse=np.asarray(self.leaf_load),
                                contact_sha256=np.asarray(hashlib.sha256(output.read_bytes()).hexdigest()),
                                **self.leaf.dump_audit())
        tmp.replace(leaf_path)
        if self.support_bench_frames:
            poses=[(k,*case) for k,(_,_,cases) in enumerate(self.support_bench_frames) for case in cases]
            fid,j,centers,transforms,caps=zip(*poses)
            bench_path=output.with_name('support_queries.npz' if output.stem=='contact' else output.stem+'_queries.npz')
            np.savez_compressed(bench_path,heights=np.stack([v[1] for v in self.support_bench_frames]),
                                step=np.array([v[0] for v in self.support_bench_frames]),origin=self.skin.origin,
                                dx=self.skin.dx,frame=fid,bunny=j,center=centers,rotation=transforms,cap=caps,
                                radius=base.RADII,contact_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        result_dir=base.HERE/'results' if output.parent.resolve()==(base.HERE/'cache').resolve() else output.parent
        result=result_dir/(output.stem+'.json')
        if result.exists():
            summary=json.loads(result.read_text(encoding='utf8'))
            summary['frog_glass_contacts']=self.body.glass.contacts
            summary['max_glass_correction_m']=self.body.glass.max_correction
            summary['coupling']='Present body geometry sets fluid velocity boundaries. Measured Eulerian pressure and torque are applied to each real body with one 1/192 s fluid-step lag; mechanical contact advances at 384 Hz.'
            summary['maximum_raw_visible_surface_projection_m']=self.maximum_raw_projection.tolist()
            summary['projections_over_45mm_per_bunny']=self.large_projection_count.tolist()
            summary['rejected_sidewall_height_queries_per_bunny']=self.rejected_side_projection.tolist()
            result.write_text(json.dumps(summary,indent=2),encoding='utf8')
