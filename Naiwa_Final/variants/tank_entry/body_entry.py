"""Hydrostatic and hydrodynamic response for Naiwa's oblique tank entry.

The existing OBJ's belly-up coordinates are (x, height-1.585, forward).
The cache's position is the world translation of *that origin*, not the COM.
Quaternion order is w,x,y,z and angular velocities are world-space.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# An ellipsoid union follows the trunk, head, flank, legs and feet. Overlaps
# are integrated just once by the volume quadrature and the FLIP obstacle.
CENTERS = np.array([[0., .14, .06], [0., 1.08, .069], [0., 1.30, .122],
                    [-.73, -.01, .08], [.73, -.01, .08],
                    [-.43, -.91, .072], [.43, -.91, .072],
                    [-.57, -1.49, .188], [.57, -1.49, .188]])
RADII = np.array([[.738, .94, .615], [.335, .47, .389], [.29, .26, .323],
                  [.208, .61, .20], [.208, .61, .20],
                  [.125, .53, .128], [.125, .53, .128],
                  [.222, .092, .252], [.222, .092, .252]])


def quat_product(q, p):
    w, v = q[0], q[1:]
    a, b = p[0], p[1:]
    return np.r_[w*a-v@b, w*b+a*v+np.cross(v, b)]


def spin(rotvec):
    angle = np.linalg.norm(rotvec)
    return np.r_[np.cos(angle/2), np.asarray(rotvec) * (.5*np.sinc(angle/(2*np.pi)))]


def matrix(q):
    w,x,y,z = q
    return np.array([[1.-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1.-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1.-2*(x*x+y*y)]])


def quadrature(spacing):
    lower, upper = (CENTERS-RADII).min(axis=0), (CENTERS+RADII).max(axis=0)
    axes = [np.arange(np.floor(a/spacing), np.ceil(b/spacing)+1)*spacing for a,b in zip(lower, upper)]
    candidates = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1,3)
    occupied = np.zeros(len(candidates), dtype=bool)
    for center, radius in zip(CENTERS, RADII):
        occupied |= (((candidates-center)/radius)**2).sum(axis=1) <= 1.
    return candidates[occupied]


class TankBody:
    """Six-DOF wet-body integrator, with spatially distributed two-way hooks."""

    def __init__(self, spacing=.085):
        self.spacing = spacing
        self.local_points = quadrature(spacing)
        self.point_volume = np.full(len(self.local_points), spacing**3)
        self.volume = self.point_volume.sum()
        self.density = 10.   # project mass / length^3
        self.gravity = 9.81
        # A denser inner core is on the back side of the body. Its location
        # determines the COM/inertia consistently and makes belly-up a stable
        # hydrostatic equilibrium; no orientation target enters the equations.
        relative = self.local_points - np.array([0., .14, -.31])
        density_weight = .08 + np.exp(-.5*((relative/np.array([.52,.61,.16]))**2).sum(axis=1))
        self.mass = .36*self.density*self.volume
        # Dissipative resistance to rotation of the immersed hull, in 1/s.
        # This closure represents the return flow around the pitching body.
        self.rotational_drag_rate = 20.
        lump = self.mass*density_weight/density_weight.sum()
        self.local_com = lump @ self.local_points / self.mass
        self.arms = self.local_points-self.local_com
        second = (self.arms*lump[:,None]).T@self.arms
        self.inertia = np.eye(3)*(np.trace(second)+self.mass*spacing**2/6)-second
        self.inverse_inertia = np.linalg.inv(self.inertia)
        self.center_of_mass = np.array([.40, 0., 2.82]); self.velocity = np.zeros(3)
        self.quaternion = quat_product(spin([0.,np.deg2rad(53),0.]),spin([np.deg2rad(10),0.,0.]))
        self.omega = np.zeros(3)
        self.angular_momentum = np.zeros(3)
        self.immersed_volume = 0.
        self.last_drag_power = 0.
        self.last_water_force = np.zeros(3); self.last_water_torque = np.zeros(3)

    @staticmethod
    def sample_geometry():
        return CENTERS.copy(), RADII.copy()

    def pose(self):
        return self.center_of_mass - matrix(self.quaternion)@self.local_com, self.quaternion.copy()

    def tilt(self):
        normal = matrix(self.quaternion)[:,2]
        return np.degrees([np.arctan2(normal[0], normal[2]), -np.arcsin(np.clip(normal[1], -1., 1.))])

    def hull_bottom(self):
        origin, quaternion = self.pose()
        vertical = matrix(quaternion)[2]
        return float(np.min(origin[2]+CENTERS@vertical-np.linalg.norm(RADII*vertical, axis=1)))

    def step(self, dt, surface_height=None, water_velocity=None, dry=False):
        """Advance from sampled free-surface heights and optional ambient flow.

        surface_height(XY[N,2]) -> z[N], water_velocity(XYZ[N,3]) -> u[N,3].
        With neither callback, the hydrostatic reference is a quiescent plane.
        """
        rotation = matrix(self.quaternion)
        arms = self.arms @ rotation.T
        world = self.center_of_mass + arms
        height = surface_height(world[:,:2]) if callable(surface_height) else surface_height
        if height is None: height = 0.
        wet = np.zeros(len(arms)) if dry else np.clip(.5+(height-world[:,2])/self.spacing, 0., 1.)
        wet_vol = wet*self.point_volume
        self.immersed_volume = float(wet_vol.sum())
        material_v = self.velocity+np.cross(self.omega, arms)
        flow = water_velocity(world) if callable(water_velocity) else water_velocity
        relative = material_v if flow is None else material_v-flow
        # Specific drag coefficients have dimensions 1/s and 1/length. The
        # drag force opposes local relative motion and vanishes at dry points.
        speed = np.linalg.norm(relative, axis=1)
        drag = -self.density*(wet_vol*(1.65+1.25*speed))[:,None]*relative
        rotational_drag = np.zeros(3)
        if self.immersed_volume > 0:
            arm_wet = arms-(wet_vol@arms)/self.immersed_volume
            rot_v = np.cross(self.omega,arm_wet)
            local_rot_drag = -self.density*self.rotational_drag_rate*wet_vol[:,None]*rot_v
            rotational_drag = np.cross(arm_wet,local_rot_drag).sum(axis=0)
        self.last_drag_power = float((drag*relative).sum()+rotational_drag@self.omega)
        forces = drag.copy()
        forces[:,2] += self.density*self.gravity*wet_vol
        self.last_water_force = forces.sum(axis=0)
        self.last_water_torque = np.cross(arms, forces).sum(axis=0)+rotational_drag
        net = self.last_water_force - np.array([0.,0., self.mass*self.gravity])
        delta_velocity = dt*net/self.mass
        self.center_of_mass += dt*(self.velocity+.5*delta_velocity)
        self.velocity += delta_velocity
        self.angular_momentum += dt*self.last_water_torque
        inverse = rotation @ self.inverse_inertia @ rotation.T
        self.omega = inverse @ self.angular_momentum
        self.quaternion = quat_product(spin(dt*self.omega), self.quaternion)
        self.quaternion /= np.linalg.norm(self.quaternion)
        rotation = matrix(self.quaternion)
        self.omega = rotation @ self.inverse_inertia @ rotation.T @ self.angular_momentum


def simulate(duration=4.5, fps=48, substeps=8, dry=False):
    body = TankBody(); dt = 1/(fps*substeps)
    frames = round(duration*fps)+1
    data = {k: [] for k in ('time','position','quaternion','center_of_mass','velocity','angular_velocity',
                              'roll_deg','pitch_deg','immersed_volume','immersed_fraction','hull_bottom','drag_power')}
    hit = None
    minimum = float('inf')
    for frame in range(frames):
        if frame:
            for sub in range(substeps):
                body.step(dt,dry=dry)
                minimum = min(minimum, body.hull_bottom())
                if hit is None and body.immersed_volume>0:
                    hit = {'s':(frame-1)/fps+(sub+1)*dt,'com_vz':float(body.velocity[2]),
                           'roll_deg':float(body.tilt()[0]),'pitch_deg':float(body.tilt()[1])}
        pose,q = body.pose(); roll,pitch = body.tilt()
        for key,value in zip(data,(frame/fps,pose,q,body.center_of_mass,body.velocity,body.omega,
                                 roll,pitch,body.immersed_volume,body.immersed_volume/body.volume,
                                 body.hull_bottom(),body.last_drag_power)):
            data[key].append(np.array(value,copy=True))
    record = {k:np.stack(v) for k,v in data.items()}
    record.update(local_points=body.local_points,point_volume=body.point_volume,local_com=body.local_com,
                  ellipsoid_centers=CENTERS,ellipsoid_radii=RADII,volume=np.asarray(body.volume))
    return record,hit,minimum


def rest_mesh_clearance(data):
    """Measure the character surface, independent of its ellipsoid collision hull."""
    project = Path(__file__).resolve().parents[2]
    original = json.loads((project/'scene.json').read_text(encoding='utf8'))
    with (project/'assets/naiwa/Naiwa.obj').open(encoding='utf8') as handle:
        mesh = np.array([tuple(map(float,line.split()[1:4])) for line in handle if line.startswith('v ')])
    mesh[:,1] -= 1.585
    minimum, maximum = [], []
    zrows = np.stack([matrix(q)[2] for q in data['quaternion']])
    for first in range(0,len(zrows),12):
        pose_height = data['position'][first:first+12,2]
        elevations = mesh @ zrows[first:first+12].T + pose_height
        minimum.extend(elevations.min(axis=0)); maximum.extend(elevations.max(axis=0))
    old_clearance = float(original['fall_height']+mesh[:,2].min())
    return {'visible_mesh_vertices':len(mesh),'old_mesh_initial_free_clearance':old_clearance,
            'new_mesh_initial_free_clearance':float(minimum[0]),'new_mesh_initial_highest_z':float(maximum[0]),
            'visible_initial_clearance_ratio':float(minimum[0]/old_clearance),
            'minimum_visible_z_sampled':float(min(minimum)),
            'clearance_from_floor_at_minus_1_35':float(min(minimum)+1.35)}


def audit_coupled(path):
    """Check visible character geometry against the *actual* water-driven pose."""
    with np.load(path,allow_pickle=False) as saved:
        data = {key:saved[key] for key in ('time','position','quaternion')}
        wet_volume = saved['immersed_volume'].copy()
        velocity = saved['velocity'].copy()
    t,p,q = (data[key] for key in ('time','position','quaternion'))
    if p.shape != (len(t),3) or q.shape != (len(t),4) or np.any(np.diff(t)<=0):
        raise ValueError('Unexpected coupled pose dimensions or nonmonotone times.')
    matrices = np.stack([matrix(value) for value in q]); normals = matrices[:,:,2]
    tilt = np.rad2deg(np.arccos(np.clip(normals[:,2],-1.,1.)))
    roll = np.rad2deg(np.arctan2(normals[:,0],normals[:,2]))
    pitch = -np.rad2deg(np.arcsin(np.clip(normals[:,1],-1.,1.)))
    steady = np.flatnonzero(np.maximum.accumulate(tilt[::-1])[::-1] <= 12.)
    wet = np.flatnonzero(wet_volume>1.e-8)
    if not len(wet): raise ValueError('No coupled sample becomes submerged.')
    first = wet[0]
    with path.open('rb') as cachefile:
        checksum = hashlib.file_digest(cachefile,'sha256').hexdigest()
    result = dict(source=path.name, source_sha256=checksum, samples=len(t),duration=float(t[-1]-t[0]),
                  initial_roll_deg=float(roll[0]),initial_pitch_deg=float(pitch[0]),
                  first_frame_with_immersed_volume_s=float(t[first]),
                  downward_COM_speed_on_previous_output_frame=float(-velocity[max(first-1,0),2]),
                  end_tilt_from_belly_up_deg=float(tilt[-1]),
                  first_time_stays_within_12deg=float(t[steady[0]]) if len(steady) else None,
                  maximum_quaternion_norm_error=float(np.abs(np.linalg.norm(q,axis=1)-1.).max()),
                  tilt_history_deg={str(round(float(s),2)):float(np.interp(s,t,tilt)) for s in np.arange(0., t[-1]+.001,.25)},
                  **rest_mesh_clearance(data))
    if (not np.isfinite(matrices).all() or result['maximum_quaternion_norm_error']>.0001
            or result['clearance_from_floor_at_minus_1_35'] <= 0):
        raise ValueError(f'Coupled-pose clearance, norm or finiteness check failed: {result}')
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results')
    cli.add_argument('--duration',type=float,default=4.5)
    cli.add_argument('--audit-coupled',type=Path,help='Audit the trajectory emitted by the three-dimensional fluid run')
    args=cli.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    if args.audit_coupled:
        audit = audit_coupled(args.audit_coupled)
        (args.output/'coupled_body_check.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
        print(json.dumps(audit,indent=2),flush=True)
        return
    data,hit,zmin = simulate(args.duration)
    if hit is None: raise ValueError('Clip ends before the body reaches water')
    check_t = min(args.duration,2.6)
    dry,_,_ = simulate(check_t, dry=True)
    fine,_,_ = simulate(args.duration,substeps=16)
    angle = np.degrees(np.arccos(np.clip(1-2*(data['quaternion'][:,1]**2+data['quaternion'][:,2]**2),-1.,1.)))
    dry_end = dry['time'][-1]
    upright_idx = np.flatnonzero(np.maximum.accumulate(angle[::-1])[::-1]<=12.)
    result = {'initial_com_z':float(data['center_of_mass'][0,2]),'initial_lowest_z':float(data['hull_bottom'][0]),
              'first_wetted_volume_sample':hit,'lowest_hull_z':zmin,'peak_immersed_fraction':float(data['immersed_fraction'].max()),
              'first_time_stays_within_12deg':float(data['time'][upright_idx[0]]) if len(upright_idx) else None,
              'end_tilt_from_belly_up_deg':float(angle[-1]),'dry_control_max_quaternion_drift':float(np.abs(dry['quaternion']-dry['quaternion'][0]).max()),
              'dry_control_z_error_vs_analytic':float(abs(dry['center_of_mass'][-1,2]-(2.82-.5*9.81*dry_end**2))),
              'half_dt_max_com_error':float(np.linalg.norm(fine['center_of_mass']-data['center_of_mass'],axis=1).max()),
              'half_dt_max_rotation_difference_deg':float(np.rad2deg(2*np.arccos(np.clip(np.abs((fine['quaternion']*data['quaternion']).sum(axis=1)),0.,1.))).max()),
              'max_drag_relative_power':float(data['drag_power'].max()),'calculation':'quiescent-surface reference with hydrostatic and dissipative drag from distributed immersed volumes; FLIP-coupled runs can sample their own water level and velocity'}
    for array in data.values():
        if not np.isfinite(array).all(): raise ValueError('Non-finite pose or submerged fraction')
    result.update(rest_mesh_clearance(data))
    if dry_end > 0 and result['dry_control_max_quaternion_drift'] > 1.e-8:
        raise ValueError('A dry drop must not produce a spontaneous roll.')
    if result['max_drag_relative_power'] > 1.e-9 or result['clearance_from_floor_at_minus_1_35'] <= 0:
        raise ValueError('The tank-entry control violates its drag or clearance check.')
    np.savez_compressed(args.output/'tank_body.npz',**data)
    (args.output/'body_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
