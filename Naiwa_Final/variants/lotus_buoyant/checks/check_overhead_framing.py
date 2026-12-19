"""Project every recorded solid and liquid state into the fixed vertical camera."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools
import json

import numpy as np

HERE=Path(__file__).resolve().parents[1]
from rendering.entry_camera import rotate
from fluid.tank_bounds import BOTTOM_GLASS_THICKNESS,BOTTOM,GALLERY_FLOOR,GLASS_THICKNESS,HALF_X,HALF_Y,RIM_HEIGHT
from film.lotus_frame_inputs import sha
from rendering.overhead_camera import camera_id,camera_pose
from rendering.plant_mesh import fixed,leaf_shell,stem_rest,tube

WIDTH,HEIGHT=1280,720


def frog_vertices():
    xyz=[];belly=[];part=''
    with (HERE.parents[1]/'assets/naiwa/Naiwa.obj').open() as obj:
        for line in obj:
            if line.startswith('o '):part=line.split()[1]
            elif line.startswith('v '):
                x,y,z=map(float,line.split()[1:4])
                if part=='Belly':belly.append(len(xyz))
                xyz.append((x,y-1.585,z))
    return np.asarray(xyz),np.asarray(belly)


def audit(camera=camera_pose,identity=camera_id,width=WIDTH,height=HEIGHT):
    """Bound every recorded physical state for a zero-roll 36 mm camera."""
    eye,look,lens=camera()
    if camera is camera_pose and (tuple(eye[:2])!=tuple(look[:2]) or eye[2]<=look[2]):
        raise ValueError('Expected a vertical downward camera.')
    forward=np.subtract(look,eye).astype(float)
    if not np.isfinite(forward).all() or forward[2]>=0 or not lens>0.:
        raise ValueError('The camera must look down into the tank.')
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    if np.linalg.norm(right)<1.e-10:right=np.array([1.,0.,0.])
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    window={};minimum_bunny_size={};focal=width*lens/36.
    def project(name,vertices,section='stage',i=0):
        if not len(vertices):return
        rel=vertices-eye
        z=rel@forward
        if not np.all(np.isfinite(rel)) or z.min()<=.1 or z.max()>=1200.:
            raise ValueError(f'Invalid or clipped geometry at {section}/{i} ({name})')
        x=width*.5+focal*(rel@right)/z
        y=height*.5-focal*(rel@up)/z
        rectangle=np.array([x.min(),y.min(),x.max(),y.max()])
        if name.startswith('rabbit '):
            size=rectangle[2:]-rectangle[:2]
            minimum_bunny_size[name]=np.minimum(minimum_bunny_size.get(name,size),size)
        if name not in window:
            window[name]=[rectangle,[[section,i] for _ in range(4)]]
            return
        bounds,when=window[name]
        for j in range(4):
            farther=(j<2 and rectangle[j]<bounds[j]) or (j>=2 and rectangle[j]>bounds[j])
            if farther:
                bounds[j]=rectangle[j];when[j]=[section,i]

    ends=list(itertools.product([-1.,1.],repeat=3))
    signs=np.array(ends)
    glass=np.asarray(list(itertools.product([-(HALF_X+GLASS_THICKNESS),HALF_X+GLASS_THICKNESS],
        [-(HALF_Y+GLASS_THICKNESS),HALF_Y+GLASS_THICKNESS],[GALLERY_FLOOR,BOTTOM-BOTTOM_GLASS_THICKNESS,RIM_HEIGHT])))
    project('glass tank and foot envelope',glass)
    for name,kind,p,_ in fixed():project('complete planter and small plants',p)
    frog,belly=frog_vertices()
    rad=stem_rest()[2]
    with np.load(HERE/'cache/scan_closed.npz') as rabbit:scan=rabbit['vertices']
    state_count={};sources={}
    for section in ('entry','rabbit'):
        entry=section=='entry'
        water=HERE/('cache/entry_water' if entry else 'cache/water')
        poses=water/'body_coupled.npz' if entry else HERE/'cache/contact.npz'
        lotus=water/'lotus.npz' if entry else HERE/'cache/lotus.npz'
        sources[section]={name:sha(path) for name,path in [('track',poses),('leaf',lotus),
                                                           ('optical_manifest',water/'manifest.json')]}
        with np.load(poses) as z:
            keys=('time','position','quaternion') if entry else ('time','position','quaternion','belly_rest','belly_delta',
                                                               'bunny_visible','bunny_pos','bunny_quat','bunny_radius')
            track={k:z[k] for k in keys}
        if not entry and np.max(np.abs(frog[belly]-track['belly_rest']))>2.e-5:
            raise ValueError('The solver and original frog belly are not registered.')
        with np.load(lotus) as leaf:
            blade=leaf['leaf_vertices' if entry else 'vertices']
            stem=leaf['leaf_stem' if entry else 'stem']
            tri=leaf['leaf_triangles' if entry else 'faces']
        state_count[section]=len(track['time'])
        for i in range(state_count[section]):
            if not entry:frog[belly]=track['belly_rest']+track['belly_delta'][i]
            project('Naiwa full body',frog@rotate(track['quaternion'][i]).T+track['position'][i],section,i)
            project('giant lotus, both surfaces',leaf_shell(blade[i],tri)[0],section,i)
            project('complete deforming petiole',tube(stem[i],rad)[0],section,i)
            if not entry:
                for j in np.flatnonzero(track['bunny_visible'][i]):
                    rabbit=scan*track['bunny_radius'][j]@rotate(track['bunny_quat'][i,j]).T+track['bunny_pos'][i,j]
                    project(f'rabbit {j+1}',rabbit,section,i)
            with np.load(water/f'F{i:04d}.npz') as mesh:
                project('free liquid surface',mesh['vertices'],section,i)
                project('connected wet and dry glass panels',mesh['wall_vertices'],section,i)
                visible=mesh['drop_physical']
                if not visible.any():continue
                centres=mesh['drops'][visible];radius=mesh['radii'][visible];axis=mesh['drop_axis'][visible]
                axis/=np.maximum(np.linalg.norm(axis,axis=1)[:,None],1.e-8)
                aspect=mesh['drop_aspect'][visible];minor=radius*aspect**(-1/3);major=radius*aspect**(2/3)
                half=np.sqrt(minor[:,None]**2+(major[:,None]**2-minor[:,None]**2)*axis**2)
                corners=(centres[:,None]+signs[None]*half[:,None]).reshape(-1,3)
                project('measured drops, conservative ellipsoid boxes',corners,section,i)
    limits=np.array([bounds for bounds,_ in window.values()])
    margins=np.r_[limits[:,:2].min(0),[width,height]-limits[:,2:].max(0)]
    if np.any(margins<=0):raise ValueError(f'Geometry outside the camera frame; margins {margins}.')
    return dict(camera_id=identity(),pose=camera(),dimensions=[width,height],
                pixel_coordinates='x right, y down; extrema and margins are left, top, right, bottom',
                recorded_states=state_count,film_frames=sum(n-1 for n in state_count.values()),
                smallest_border_margins_px=margins.tolist(),
                per_bunny_minimum_projected_box_width_height_px={k:v.tolist() for k,v in minimum_bunny_size.items()},
                component_pixel_extents={k:{'rectangle':v[0].tolist(),'at_section_and_frame':v[1]} for k,v in window.items()},
                source_sha256=sources,scope='Direct camera projection before water or glass refraction; rabbit box sizes are geometric and do not account for foreground occlusion.')


if __name__=='__main__':
    report=audit();out=HERE/'results/overhead_framing.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,indent=2));print(out,report['smallest_border_margins_px'])
