"""Photograph the gravity-fed lotus experiment with Cycles and the measured water surface."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import io
import json

sys.dont_write_bytecode=True
import bpy
import numpy as np

HERE=Path(__file__).resolve().parents[1]
from rendering.render_bunnies import base,vessel,move_mesh,register_skin,characters,still_complete
from rendering.tank_stage import studio,optical_water,physical_drops
from film.entry_inputs import entry_files
from fluid.tank_bounds import BOTTOM
from dynamics.lotus_geometry import stem_rest,topology
from rendering.plant_look import Plant
from film.lotus_frame_inputs import common_digest,frame_digest
from dynamics.lotus_binding import inspect as inspect_plant
from rendering.lotus_side_camera import fit_camera

from rendering.showcase_stage import bulk_water, dress_tank, illuminate

KEY=(-1.00,-6.60,6.65)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optics(scene,showcase=False):
    pane=studio(vessel,BOTTOM)
    mats=vessel.water_materials(pane)
    for m in mats[:2]:
        bulk_water(m,showcase=showcase)
    if showcase:dress_tank(scene,base,mats)
    return mats


def lighting(s):
    base.lighting(s)
    s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.45
    for item in s.objects:
        if item.type=='LIGHT':item.data.energy*=.28 if item.data.type=='AREA' else .09
    key='Afternoon window'
    base.area(key,KEY,(-1.28,.88,0),2550,1.0,1.25,'FFF2DE')
    o=bpy.data.objects[key];o.data.specular_factor=.08;o.visible_glossy=False;o.visible_transmission=True
    base.area('Broad north bounce',(.90,5.80,4.10),(-1.,-.3,.0),470,5.,4.2,'DEEFFB')
    base.area('Right edge strip',(4.,-.8,3.7),(-.4,-.3,.5),290,.72,3.2,'F4FFF9')


def camera_pose(kind):
    if kind=='shadow':
        return (-.65,4.3,8.0),(-.85,.18,.48),48.
    if kind=='landing':
        return (1.53,4.42,3.00),(-.74,-.35,1.06),71.
    if kind=='belly':
        return (1.38,4.40,2.43),(.02,-.14,.32),69.
    if kind=='water':
        return (2.70,4.33,2.25),(-.60,-.16,-.16),57.
    if kind=='entry':
        return (1.35,9.60,7.03),(-.52,-.05,.64),40.
    toward=np.array([-.21,.58,.79]) if kind!='side' else np.array([-.47,.69,.54])
    toward/=np.linalg.norm(toward)
    right=np.cross([0.,0.,1.],toward);right/=np.linalg.norm(right)
    up=np.cross(toward,right);dist=12.6
    pts=topology()[0]
    box=np.array([[x,y,z] for x in (-2.73,2.73) for y in (-2.10,2.10) for z in (-1.73,.95)])
    pot=np.array([[x,y,z] for x in (-4.29,-2.83) for y in (-1.49,-.04) for z in (-2.53,-1.91)])
    use=np.vstack((pts,box,pot,stem_rest()[0]));target=np.array([-.7,-.1,-.1])
    for _ in range(3):
        d=use-target-dist*toward;dep=-(d@toward)
        u=d@right/dep;v=d@up/dep
        target+=dist*(right*(min(u)+max(u))*.5+up*(min(v)+max(v))*.5)
    lens=min(.91*36/np.ptp(u),.94*36*9/16/np.ptp(v))
    return tuple(target+dist*toward),tuple(target),lens


def entry_shot(i,source):
    if i<19:
        z=float(source['position'][i,2])
        return (2.9,11.6,5.95),(-.25,-.14,max(.81,.54*z+.25)),34.
    if i<76:
        return (9.9,.85,.12),(.08,.03,-.15),49.
    if i<109:return camera_pose('wide')
    return (1.2,6.08,5.45),(-.65,-.18,.52),49.


def configure(s,width,samples,cpu):
    base.render_settings(s,width,samples,cpu)
    lighting(s);vessel.stable.configure_final(s)
    s.cycles.samples=samples;s.cycles.adaptive_min_samples=min(12,samples)
    s.cycles.volume_bounces=2;s.cycles.max_bounces=14;s.cycles.transmission_bounces=12
    s.cycles.volume_step_rate=.75
    s.cycles.denoiser='OPENIMAGEDENOISE';s.cycles.denoising_use_gpu=not cpu
    s.view_settings.view_transform='Khronos PBR Neutral';s.view_settings.exposure=-.54
    s.render.use_persistent_data=True
    s.render.resolution_y=round(width*9/16)


def receive_top_only(materials,axes,height):
    # Diagnostic receiver. Leave dielectric geometry in place, blacken the
    # ground beneath the glass and keep only scattering in the measured
    # uppermost 24 cm. Thus the transmitted floor shadow cannot form the
    # difference between two otherwise identical direct-visibility runs.
    stage=bpy.data.objects['Continuous studio surround outside the clear glass']
    stage.data.materials.clear();stage.data.materials.append(base.surface('Optical test black backing','010101',1.))
    wx,wy=axes
    tex=bpy.data.images.new('Measured water elevation in world metres',len(wx),len(wy),float_buffer=True)
    tex.colorspace_settings.name='Non-Color'
    rgba=np.repeat(height.T[:,:,None],4,axis=2).astype('f');rgba[:,:,3]=1.
    tex.pixels.foreach_set(rgba.ravel());tex.update()
    for m in materials[:2]:
        n=m.node_tree.nodes;l=m.node_tree.links
        pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(pos.outputs['Position'],sep.inputs[0])
        uv=n.new('ShaderNodeCombineXYZ')
        for j,axis in enumerate(axes):
            extent=float(axis[-1]-axis[0]);normalize=n.new('ShaderNodeMath');normalize.operation='MULTIPLY_ADD'
            normalize.inputs[1].default_value=(len(axis)-1)/(len(axis)*extent)
            normalize.inputs[2].default_value=.5/len(axis)-axis[0]*normalize.inputs[1].default_value
            l.new(sep.outputs[j],normalize.inputs[0]);l.new(normalize.outputs[0],uv.inputs[j])
        smp=n.new('ShaderNodeTexImage');smp.image=tex;smp.interpolation='Linear';smp.extension='EXTEND';l.new(uv.outputs[0],smp.inputs[0])
        sub=n.new('ShaderNodeMath');sub.operation='SUBTRACT'
        l.new(smp.outputs['Color'],sub.inputs[0]);l.new(sep.outputs[2],sub.inputs[1])
        gate=n.new('ShaderNodeMath');gate.operation='LESS_THAN';gate.inputs[1].default_value=.24
        l.new(sub.outputs[0],gate.inputs[0])
        density=next(node for node in n if node.type=='PRINCIPLED_VOLUME').inputs['Density']
        amp=n.new('ShaderNodeMath');amp.operation='MULTIPLY';amp.inputs[1].default_value=density.default_value
        l.new(gate.outputs[0],amp.inputs[0]);l.new(amp.outputs[0],density)


def read_track(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def main(a):
    is_entry=a.section=='entry';cache=HERE/'cache/entry_water' if is_entry or a.proxy_water else a.water
    files=entry_files(cache) if is_entry else None
    source=read_track(cache/'body_coupled.npz' if is_entry else a.contact)
    # The leaf cache is stored independently so each frame can be checked
    # against a source contact and the physical simulation's original mesh.
    leaf_path=cache/'lotus.npz' if is_entry else a.lotus
    leaf=read_track(leaf_path) if leaf_path.is_file() else None
    if is_entry and not a.still and (not (cache/'lotus_ready.json').exists() or leaf is None):
        raise RuntimeError('The coupled entry water and lotus have not been released together.')
    reference=read_track(HERE/'cache/lotus_reference.npz')
    trial=read_track(a.trial) if a.trial else None
    binding=inspect_plant(trial if trial is not None else leaf,reference) if leaf is not None or trial is not None else None
    if trial is not None and (not is_entry or not a.still):raise ValueError('The leaf mechanics proof is a separate still.')
    if leaf is None and not is_entry:raise FileNotFoundError(a.lotus)
    rest,faces,*_=topology()
    if leaf is not None:
        if is_entry:
            leaf['vertices']=leaf['leaf_vertices']
            leaf['faces']=leaf['leaf_triangles']
            leaf['stem']=leaf.get('leaf_stem',leaf.get('leaf_stem_nodes'))
        faces=leaf['faces']
        if not (len(leaf['time'])==len(source['time']) and np.allclose(leaf['time'],source['time'],rtol=0,atol=2.e-6)):
            raise ValueError('Plant and character must have the same physical clock')
        if not is_entry and 'contact_sha256' in leaf and str(leaf['contact_sha256'].item())!=sha(a.contact):
            raise ValueError('Leaf and rigid tracks have different physical source')
    with np.load(cache/'water_gauges.npz') as z:axes=(z['x'],z['y']);heights=z['height']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene;configure(s,a.width,a.samples,a.cpu)
    showcase=a.shot.startswith('showcase_')
    mats=optics(s,showcase)
    if showcase:illuminate(s,base,a.width)
    frog=base.actor()
    initial_v=reference['leaf_vertices'] if leaf is None else leaf['vertices'][0]
    initial_stem=reference['leaf_stem_nodes'] if leaf is None else leaf['stem'][0]
    if trial is not None:
        initial_v,faces,initial_stem=(trial['leaf_vertices'][a.trial_frame],trial['leaf_triangles'],
                                     trial['leaf_stem_nodes'][a.trial_frame])
    plant=Plant(base,initial_v,faces,initial_stem)
    camera=base.camera('Lotus tank',*camera_pose(a.shot));s.camera=camera
    if showcase:
        camera.data.type='PERSP'
        camera.data.sensor_fit='HORIZONTAL'
        camera.data.sensor_width=36.
        camera.data.shift_x=camera.data.shift_y=0.
        camera.data.dof.use_dof=False
    if not is_entry:
        belly=next(o for o in frog.children if o.name=='Belly')
        mapping=register_skin(belly.data,source['belly_rest'])
        bunnies=characters(source['bunny_radius'],base.surface('Rabbit • warm porcelain','C8C8C1',.52))
    if trial is not None:
        from dynamics.bunny_contact import RADII
        bunnies=characters(RADII[:trial['bunny_pos'].shape[1]],base.surface('Rabbit • warm porcelain','C8C8C1',.52))
    template=base.drop_geometry();transient=[];previous=None
    folder=a.output or (HERE/'cache/entry_frames' if is_entry else HERE/'.render_work/film')
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if binding is not None:(folder/'lotus-binding.json').write_text(json.dumps(binding,indent=2))
    frames=a.frames if a.frames is not None else range(len(source['time'])-1)
    report_path=folder/'lotus-render.json'
    report=json.loads(report_path.read_text()) if report_path.exists() else {}
    post='OPENIMAGEDENOISE_CPU' if a.cpu else 'OPENIMAGEDENOISE_GPU'
    common=common_digest(a.section,a.shot,a.width,a.samples,cache,cache/'body_coupled.npz' if is_entry else a.contact,
                         leaf_path if leaf is not None else None,post)
    for i in frames:
        hi=144 if a.proxy_water else i
        water=files[hi] if files is not None else cache/f'F{hi:04d}.npz'
        state=water.read_bytes();water_hash=hashlib.sha256(state).hexdigest()
        signature=frame_digest(common,water_hash,i)
        if not a.still:
            dest=folder/f'frame_{i:04d}.png'
            old=report.get(dest.name,{})
            if old.get('digest')==signature and still_complete(dest) and old.get('png_sha256')==sha(dest):continue
        s.frame_set(i+1);frog.location=source['position'][i];frog.rotation_quaternion=source['quaternion'][i]
        if is_entry and leaf is not None and trial is None:plant.update(move_mesh,leaf['vertices'][i],leaf['stem'][i])
        if not is_entry:
            plant.update(move_mesh,leaf['vertices'][i],leaf['stem'][i])
            move_mesh(belly.data,(source['belly_rest']+source['belly_delta'][i])[mapping])
            for j,rabbit in enumerate(bunnies):
                rabbit.location=source['bunny_pos'][i,j];rabbit.rotation_quaternion=source['bunny_quat'][i,j]
                rabbit.children[0].hide_render=not bool(source['bunny_visible'][i,j])
        if trial is not None:
            k=a.trial_frame
            plant.update(move_mesh,trial['leaf_vertices'][k],trial['leaf_stem_nodes'][k])
            for j,rabbit in enumerate(bunnies):
                rabbit.location=trial['bunny_pos'][k,j];rabbit.rotation_quaternion=trial['bunny_quat'][k,j]
                rabbit.children[0].hide_render=not bool(trial['bunny_visible'][k,j])
        if water!=previous:
            for obj in transient:
                if obj is not None:base.erase(obj)
            with np.load(io.BytesIO(state)) as z:
                transient=optical_water(vessel,z,axes,heights[hi],mats,BOTTOM)
                transient.append(physical_drops(vessel,template,z,mats[-1]))
            previous=water
        if a.shot=='film':
            if is_entry:eye,look,lens=entry_shot(i,source)
            else:
                from rendering.lotus_rabbit_camera import shot
                eye,look,lens=shot(i,source,leaf)
        elif a.shot.startswith('side'):
            eye,look,lens=fit_camera(source,leaf,a.shot if a.shot!='sidestudy' else 'side')
        elif a.shot=='foot':
            p=trial['bunny_pos'][a.trial_frame,0] if trial is not None else source['bunny_pos'][i,0]
            eye,look,lens=p+[1.11,1.95,.75],p+[-.008,0.,.012],68.
        else:eye,look,lens=camera_pose(a.shot)
        camera.location=eye;camera.data.lens=lens;base.aim(camera,look)
        names=['cast','open','surface_cast','surface_open'] if a.shadow_test else ['cast']
        if a.shot=='study':names=['wide','front','shadow','landing']
        if a.shot=='sidestudy':names=['side_d','side_e','side_f']
        for tag in names:
            if a.shot=='study':
                eye,look,lens=camera_pose(tag);camera.location=eye;camera.data.lens=lens;base.aim(camera,look)
            if a.shot=='sidestudy':
                eye,look,lens=fit_camera(source,leaf,tag);camera.location=eye;camera.data.lens=lens;base.aim(camera,look)
            if tag=='surface_cast':
                # Scope the absorbing backing and measured test layer to
                # this pair of diagnostic stills, including multi-frame runs.
                stage=bpy.data.objects['Continuous studio surround outside the clear glass']
                background=stage.data.materials[0]
                receive_top_only(mats,axes,heights[hi])
            plant.cast_blade_shadow(tag not in ('open','surface_open'))
            dest=folder/(f'{a.shot}_{i:04d}_{tag}.png' if a.still else f'frame_{i:04d}.png')
            s.render.filepath=str(dest);bpy.ops.render.render(write_still=True)
            if tag=='surface_open':
                stage.data.materials[0]=background
                for mat in mats[:2]:
                    tree=mat.node_tree
                    density=next(n for n in tree.nodes if n.type=='PRINCIPLED_VOLUME').inputs['Density']
                    for link in list(density.links):tree.links.remove(link)
                plant.cast_blade_shadow(True)
            if not still_complete(dest):raise IOError(dest)
            report[dest.name]=dict(digest=signature,png_sha256=sha(dest),frame=i,water=water.name,water_sha256=water_hash,
                renderer='Cycles',denoiser=post,samples=a.samples,cast_shadow=tag in ('cast','surface_cast'),
                water_upper_24cm_diagnostic=tag.startswith('surface'),camera=list(eye),focus=list(look),lens=lens)
            if trial is not None:report[dest.name].update(mechanics_trial=str(a.trial),mechanics_trial_sha256=sha(a.trial),
                mechanics_frame=a.trial_frame,time_on_leaf=float(trial['time'][a.trial_frame]))
            temp=report_path.with_suffix('.new');temp.write_text(json.dumps(report,indent=2));temp.replace(report_path)
            print('LOTUS FRAME',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--section',choices=('entry','rabbit'),default='entry')
    p.add_argument('--lotus',type=Path,default=HERE/'cache/lotus.npz');p.add_argument('--contact',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--water',type=Path,default=HERE/'cache/water');p.add_argument('--shot',default='film')
    p.add_argument('--trial',type=Path);p.add_argument('--trial-frame',type=int,default=18)
    p.add_argument('--proxy-water',action='store_true',help='Blocking only: pair a preflight trajectory with the terminal entry water frame.')
    p.add_argument('--frames',nargs='+',type=int);p.add_argument('--output',type=Path)
    p.add_argument('--width',type=int,default=1280);p.add_argument('--samples',type=int,default=40);p.add_argument('--cpu',action='store_true')
    p.add_argument('--still',action='store_true');p.add_argument('--shadow-test',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if a.proxy_water and (not a.still or a.section!='rabbit'):p.error('Preflight water is only available for diagnostic rabbit stills.')
    if a.shadow_test and (not a.still or len(a.frames)!=1):p.error('The diagnostic requires one named still frame.')
    main(a)
