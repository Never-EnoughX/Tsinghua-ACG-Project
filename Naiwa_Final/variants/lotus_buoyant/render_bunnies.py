"""Render the 24 fps glass-tank continuation from the independent physics caches."""
import argparse
import hashlib
import importlib.util
import json
import itertools
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True

import bpy
import numpy as np
from mathutils.kdtree import KDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ENTRY=HERE.parent/'tank_entry_v3'
sys.path[:0]=[str(HERE),str(ENTRY),str(ROOT)]
spec=importlib.util.spec_from_file_location('clear_vessel_scene',ENTRY/'render_entry.py')
vessel=importlib.util.module_from_spec(spec)
spec.loader.exec_module(vessel)
base=vessel.base
import studio_prop
from tank_bounds import BOTTOM,GALLERY_FLOOR
from film_camera import camera_at,contact_views,ensemble_view
from frame_inputs import common_digest,frame_digest
from tank_stage import optical_water,physical_drops,studio


def register_skin(mesh,rest):
    xyz=np.empty((len(mesh.vertices),3),np.float32)
    mesh.vertices.foreach_get('co',xyz.ravel())
    if xyz.shape==rest.shape and np.max(np.linalg.norm(xyz-rest,axis=1))<2e-5:
        return np.arange(len(xyz))
    tree=KDTree(len(rest))
    for i,p in enumerate(rest):
        tree.insert(p,i)
    tree.balance()
    mapping=[]; maximum=0.
    for p in xyz:
        _,j,d=tree.find(p)
        mapping.append(j); maximum=max(maximum,d)
    if maximum>2e-5:
        raise ValueError(f'Belly scan and simulated surface differ: {maximum:.6f}')
    return np.asarray(mapping)


def move_mesh(mesh,coords):
    mesh.vertices.foreach_set('co',np.ascontiguousarray(coords,np.float32).ravel())
    mesh.update()


def characters(radii,material):
    with np.load(HERE/'cache/scan_closed.npz',allow_pickle=False) as scan:
        model=base.triangles('Stanford Bunny 1 • restored porcelain',scan['vertices'],scan['faces'],material)
    roots=[]
    for j,radius in enumerate(radii):
        root=bpy.data.objects.new(f'Stanford Bunny {j+1} • measured pivot',None)
        bpy.context.collection.objects.link(root)
        root.rotation_mode='QUATERNION'
        if j:
            obj=bpy.data.objects.new(f'Stanford Bunny {j+1} • restored porcelain',model.data)
            bpy.context.collection.objects.link(obj)
        else:
            obj=model
        obj.parent=root
        obj.scale=(float(radius),)*3
        roots.append(root)
    return roots


def still_complete(path):
    if not path.is_file() or path.stat().st_size<8000:
        return False
    with path.open('rb') as stream:
        stream.seek(-12,2)
        return stream.read()==bytes.fromhex('0000000049454e44ae426082')


def run(args):
    contact=args.contact.resolve(); stage=args.staging.resolve()
    cache=args.water.resolve()
    source_meta=json.loads((stage.parent/'staging.json').read_text(encoding='utf8'))
    if source_meta.get('physics_staging') is not True:
        raise ValueError('The tank requires the simulated infeed and carrier cache')
    with np.load(contact,allow_pickle=False) as z:
        actor={k:z[k] for k in ('time','position','quaternion','belly_rest','belly_delta')}
        measured_position=z['bunny_pos'];measured_orientation=z['bunny_quat']
    with np.load(stage,allow_pickle=False) as z:
        art=dict(z)
    if not np.array_equal(actor['time'],art['time']):
        raise ValueError('The belly and prop clocks disagree')
    for j,departure in enumerate(art['departure']):
        live=actor['time']>=departure-1e-8
        if not np.allclose(measured_position[live,j],art['bunny_pos'][live,j],atol=1e-7,rtol=0):
            raise ValueError(f'Post-release centre of rabbit {j+1} is not its rigid-body history')
        agreement=np.abs(np.sum(measured_orientation[live,j]*art['bunny_quat'][live,j],axis=1))
        if np.max(np.abs(1.-agreement))>2.e-6:
            raise ValueError(f'Post-release attitude of rabbit {j+1} is not its rigid-body history')
    indices=args.frames or range(len(art['time'])-1)
    if max(indices)>=len(art['time'])-1 or min(indices)<0:
        raise ValueError('Requested frame outside the continuation')
    meta=json.loads((cache/'manifest.json').read_text(encoding='utf8')) if not args.layout and not args.stream else None
    source_cache=ENTRY/'cache/water_low' if args.layout else cache
    gauge=args.stream if args.stream else source_cache/'water_gauges.npz'
    with np.load(gauge,allow_pickle=False) as z:
        wx,wy,height=z['x'],z['y'],z['height']
    if not args.layout:
        if len(height)<len(art['time']) or (meta is not None and len(meta['frames'])<len(art['time'])):
            raise ValueError('Incomplete continuation water cache')
        if json.loads((stage.parent/'staging.json').read_text())['contact_sha256']!=hashlib.sha256(contact.read_bytes()).hexdigest():
            raise ValueError('Rerun stage_rabbits.py on the delivered contact trajectory')
    folder=HERE/'.render_work'/args.label
    folder.mkdir(parents=True,exist_ok=True)
    stamp_file=folder/'render-inputs.json'
    stamps=json.loads(stamp_file.read_text()) if stamp_file.is_file() else {}
    plan=args.camera_plan.resolve()
    with np.load(plan,allow_pickle=False) as z:
        cinema={k:z[k] for k in ('time','eye','focus','lens','shot')}
    if not np.allclose(cinema['time'],art['time'][:-1]):
        raise ValueError('The camera and actor clocks disagree')
    if args.legacy_water and args.label=='film':
        raise ValueError('Original wall optics may only be used for separate diagnostics')
    current=common_digest(stage,contact,gauge,args.width,args.samples,args.angle,args.layout,plan,args.legacy_water)
    def pending_frames():
        through=-1
        live=getattr(args,'live',None)
        frozen=hashlib.sha256(contact.read_bytes()).hexdigest()
        for i in indices:
            if live is not None and i>through:
                deadline=time.monotonic()+1800
                while time.monotonic()<deadline:
                    try:
                        claim=json.loads(live.read_text(encoding='utf8'))
                        if claim.get('contact_sha256')==frozen:
                            through=claim['through']
                    except (FileNotFoundError,json.JSONDecodeError):
                        pass
                    if i<=through:
                        break
                    time.sleep(2)
                if i>through:
                    raise TimeoutError(f'Water cache has not released continuation frame {i}')
            if args.layout:
                source=source_cache/'F0144.npz'
            else:
                source=cache/f'F{i:04d}.npz' if args.stream else cache/meta['frames'][i]['file']
            signature=frame_digest(current,source)
            dest=folder/f'frame_{i:04d}.png'
            if stamps.get(str(i))!=signature or not still_complete(dest):
                yield (i,source,dest,signature)
    sequence=pending_frames()
    first=next(sequence,None)
    if first is None:
        print('Requested frames already verified.',flush=True)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    base.render_settings(s,args.width,args.samples,args.cpu)
    base.lighting(s)
    base.area('Glass display fill',(5.85,1.15,1.3),(-.1,0.,-.45),350.,4.,2.8,'F1F8F8')
    pane=studio(vessel,BOTTOM)
    mats=vessel.water_materials(pane)
    frog=base.actor()
    belly=next(c for c in frog.children if c.name=='Belly')
    mapping=register_skin(belly.data,actor['belly_rest'])
    band=studio_prop.build(base,art)
    porcelain=base.surface('Porcelain • soft white','C8C9C7',.49)
    shader=porcelain.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Coat Weight'].default_value=.045
    shader.inputs['Coat Roughness'].default_value=.31
    # A hint of darker ceramic slip in the original scan's recesses keeps
    # the ear roots, cheek and haunch readable against Naiwa's cream belly.
    ao=porcelain.node_tree.nodes.new('ShaderNodeAmbientOcclusion')
    ao.only_local=True;ao.samples=8
    ao.inputs['Distance'].default_value=.095
    ao.inputs['Color'].default_value=porcelain.diffuse_color
    tint=porcelain.node_tree.nodes.new('ShaderNodeMixRGB')
    tint.inputs[0].default_value=.57
    tint.inputs[1].default_value=porcelain.diffuse_color
    porcelain.node_tree.links.new(ao.outputs['Color'],tint.inputs[2])
    porcelain.node_tree.links.new(tint.outputs[0],shader.inputs['Base Color'])
    bunnies=characters(art['bunny_radius'],porcelain)
    template=base.drop_geometry()
    vessel.stable.configure_final(s)
    s.cycles.adaptive_min_samples=min(args.samples,10)
    s.cycles.max_bounces=14; s.cycles.transmission_bounces=12
    s.render.use_persistent_data=False
    def view(i):
        if args.angle in ('film','event_detail'):
            return cinema['eye'][i],cinema['focus'][i],cinema['lens'][i]*(1.12 if args.angle=='event_detail' else 1.)
        return camera_at(i,args.angle,art['bunny_pos'])
    camera=base.camera('Photograph tank and toy performance',*view(first[0]))
    s.camera=camera
    old=[]; previous=None
    for i,source,dest,signature in itertools.chain((first,),sequence):
        s.frame_set(i+1)
        eye,look,lens=view(i)
        camera.location=eye;camera.data.lens=lens;base.aim(camera,look)
        frog.location=actor['position'][i];frog.rotation_quaternion=actor['quaternion'][i]
        move_mesh(belly.data,(actor['belly_rest']+actor['belly_delta'][i])[mapping])
        move_mesh(band.data,art['ribbon'][i])
        for j,bunny in enumerate(bunnies):
            bunny.location=art['bunny_pos'][i,j]
            bunny.rotation_quaternion=art['bunny_quat'][i,j]
            bunny.children[0].hide_render=not bool(art['bunny_visible'][i,j])
        if source!=previous:
            for obj in old:
                base.erase(obj)
            with np.load(source,allow_pickle=False) as water:
                hi=-1 if args.layout else i
                old=optical_water(vessel,water,(wx,wy),height[hi],mats,BOTTOM,args.legacy_water)
                old.append(physical_drops(vessel,template,water,mats[-1]))
            previous=source
        s.render.filepath=str(dest)
        bpy.ops.render.render(write_still=True)
        if not still_complete(dest):
            raise IOError(dest)
        stamps[str(i)]=signature
        temp=stamp_file.with_suffix('.new')
        temp.write_text(json.dumps(stamps,indent=2),encoding='utf8')
        temp.replace(stamp_file)
        print('BUNNY FRAME',i,dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contact',type=Path,default=HERE/'cache/contact.npz')
    p.add_argument('--staging',type=Path,default=HERE/'cache/staging.npz')
    p.add_argument('--water',type=Path,default=HERE/'cache/water')
    p.add_argument('--camera-plan',type=Path,default=HERE/'cache/camera.npz')
    p.add_argument('--legacy-water',action='store_true',help='Compare the original optical algorithm at identical poses')
    p.add_argument('--frames',nargs='+',type=int)
    p.add_argument('--width',type=int,default=1280)
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--label',default='film')
    p.add_argument('--angle',choices=('film','event_detail','wide','seat','impact','support','flank','support_motion','physical_support'),default='film')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--layout',action='store_true',help='Check framing against the approved end-state liquid')
    p.add_argument('--stream',type=Path,help='Completed 24 fps water gauge archive for selected final meshes during reconstruction')
    p.add_argument('--live',type=Path,help='Wait within the existing Cycles scene for each validated liquid frame')
    run(p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []))
