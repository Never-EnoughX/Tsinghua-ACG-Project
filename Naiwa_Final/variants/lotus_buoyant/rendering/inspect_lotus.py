"""Scrub the exact published Naiwa, rabbit, lotus and liquid caches in Blender's solid viewport."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
import json
from time import perf_counter

sys.dont_write_bytecode=True
import bpy
import numpy as np
from mathutils import Vector

HERE=Path(__file__).resolve().parents[1]
from rendering.render_bunnies import base,characters,move_mesh,register_skin
from rendering.plant_look import Plant
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT
from dynamics.lotus_geometry import topology
from film.playback_timing import set_display_clock


def fields(path,keys):
    with np.load(path,allow_pickle=False) as data:return {key:data[key] for key in keys}


def source_frame(frame):
    # Last entry sample (F144) is the first continuation sample (F0).
    index=max(1,frame)-1
    return ('entry',index) if index<144 else ('rabbit',index-144)


def coordinates(mesh):
    points=np.empty(3*len(mesh.vertices),np.float32)
    mesh.vertices.foreach_get('co',points)
    return points.reshape(-1,3)


def mesh_object(name,material):
    mesh=bpy.data.meshes.new(name)
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(material)
    return obj


def triangles(mesh,xyz,faces):
    # C-side array transfer keeps changing water topology out of Python loops.
    mesh.clear_geometry()
    count=len(faces)
    if not count:return
    mesh.vertices.add(len(xyz));mesh.loops.add(count*3);mesh.polygons.add(count)
    mesh.vertices.foreach_set('co',np.asarray(xyz,dtype=np.float32,order='C').ravel())
    mesh.loops.foreach_set('vertex_index',np.asarray(faces,dtype=np.int32,order='C').ravel())
    mesh.polygons.foreach_set('loop_start',np.arange(0,3*count,3,dtype=np.int32))
    mesh.polygons.foreach_set('use_smooth',np.ones(count,dtype=bool))
    mesh.update(calc_edges=True)


def tank_outline():
    corners=[(x,y,z) for z in (BOTTOM,RIM_HEIGHT) for y in (-HALF_Y,HALF_Y) for x in (-HALF_X,HALF_X)]
    edges=[(i,i^bit) for bit in (1,2,4) for i in range(8) if not i&bit]
    mesh=bpy.data.meshes.new('Glass boundaries')
    mesh.from_pydata(corners,edges,[]);mesh.update()
    obj=bpy.data.objects.new('玻璃缸 · 内部边界',mesh);bpy.context.collection.objects.link(obj)


class Inspector:
    def __init__(self):
        start=perf_counter();cache=HERE/'cache'
        self.files={}
        for name,path in [('entry',cache/'entry_water'),('rabbit',cache/'water')]:
            rows=json.loads((path/'manifest.json').read_text(encoding='utf8'))['frames']
            self.files[name]=[path/r['file'] for r in rows]
            if len(rows)<2 or (name=='entry' and len(rows)!=145) or any(r['index']!=i for i,r in enumerate(rows)):
                raise ValueError(f'Incomplete {name} water manifest')
        self.entry=fields(cache/'entry_water/body_coupled.npz',['position','quaternion'])
        self.solid=fields(cache/'contact.npz',['position','quaternion','belly_rest','belly_delta',
                         'bunny_radius','bunny_quat','bunny_pos','bunny_visible'])
        early=fields(cache/'entry_water/lotus.npz',['leaf_vertices','leaf_stem','leaf_triangles'])
        late=fields(cache/'lotus.npz',['vertices','stem','faces','contact_sha256'])
        if len(late['vertices'])!=len(self.solid['position']) or len(self.files['rabbit'])!=len(late['vertices']):
            raise ValueError('Water, plant and rigid-body sample counts differ')
        if str(late['contact_sha256'])!=hashlib.sha256((cache/'contact.npz').read_bytes()).hexdigest():
            raise ValueError('Leaf and rigid-body caches have different source trajectories')
        faces=early['leaf_triangles']
        if not np.array_equal(faces,late['faces']) or not np.array_equal(faces,topology()[1]):
            raise ValueError('The physical and visible lotus triangle indices must match')
        self.leaves={'entry':(early['leaf_vertices'],early['leaf_stem']),'rabbit':(late['vertices'],late['stem'])}
        self.scene=bpy.data.scenes.new('奶蛙与荷叶 · 仿真检查')
        bpy.context.window.scene=self.scene
        self.scene.frame_start=1;self.scene.frame_end=sum(len(files)-1 for files in self.files.values())
        set_display_clock(self.scene)
        self.scene.sync_mode='FRAME_DROP';self.scene.render.engine='BLENDER_WORKBENCH'
        self.frog=base.actor()
        self.belly=next(o for o in self.frog.children if o.name.startswith('Belly'))
        self.rest=coordinates(self.belly.data)
        self.map=register_skin(self.belly.data,self.solid['belly_rest'])
        self.toys=characters(self.solid['bunny_radius'],base.surface('Bunny porcelain','CDCBC6',.55))
        self.plant=Plant(base,early['leaf_vertices'][0],faces,early['leaf_stem'][0])
        self.water=mesh_object('水面 · 实测 FLIP',base.surface('水面 · 青蓝','55AEC2',.35))
        self.water.data.materials[0].diffuse_color=(*base.rgb('55AEC2')[:3],.45)
        self.water.show_transparent=True
        self.drops=mesh_object('飞溅 · 分离液滴',base.surface('飞溅 · 青蓝','87C8D5',.35))
        self.drop_template=base.drop_geometry()
        tank_outline()
        self.last=None;self.elapsed=0.;self.drop_count=0
        self.scene.timeline_markers.new('奶蛙下落',frame=1)
        self.scene.timeline_markers.new('兔子段开始',frame=145)
        events_file=HERE/'results/resurfacing.json'
        if events_file.is_file():
            events=json.loads(events_file.read_text(encoding='utf8'))
            if events['track_sha256']!=str(late['contact_sha256']):
                raise ValueError('Surfacing markers refer to a different simulation')
            from measurements.immersion_timing import profile
            for event in events['bunnies']:
                if not event['passed']:continue
                water=profile(HERE/'results',event,events['track_sha256'])
                for field,label in [('first_covered','完全没入'),('visible_return','浮回水面')]:
                    self.scene.timeline_markers.new(f"{event['bunny']} 号{label}",frame=145+water[field])
        timeline=HERE/'results/lotus_timeline.json'
        if timeline.is_file():
            track=json.loads(timeline.read_text(encoding='utf8'))
            if track['contact_sha256']!=str(late['contact_sha256']):raise ValueError('Wrong impact markers')
            for actor in track['bunnies']:
                for key,label in [('touch_leaf','触叶'),('touch_belly','触腹')]:
                    self.scene.timeline_markers.new(f"{actor['bunny']} 号{label}",
                        frame=1+actor[key]['nearest_source_frame_zero_based'])
            for event in track['pair_impacts']:
                if {event['a'],event['b']}=={4,5}:
                    self.scene.timeline_markers.new('4、5 号相撞',frame=1+event['moment']['nearest_source_frame_zero_based'])
                    break
        for o in self.scene.objects:
            if o.type=='EMPTY':o.empty_display_size=.001
            if o.select_get():o.select_set(False)
        self.viewport()
        self.water_source=None
        self.seek(1);self.open_seconds=perf_counter()-start

    def viewport(self):
        for area in bpy.context.screen.areas:
            if area.type=='DOPESHEET_EDITOR' and area.ui_type=='TIMELINE':
                window=next((r for r in area.regions if r.type=='WINDOW'),None)
                if window:
                    with bpy.context.temp_override(area=area,region=window):
                        if bpy.ops.action.view_all.poll():bpy.ops.action.view_all()
            if area.type!='VIEW_3D':continue
            space=area.spaces.active
            space.shading.type='SOLID';space.shading.light='STUDIO';space.shading.color_type='TEXTURE'
            space.shading.show_shadows=True;space.shading.show_specular_highlight=True
            space.overlay.show_floor=False;space.overlay.show_axis_x=False;space.overlay.show_axis_y=False
            space.overlay.show_relationship_lines=False;space.overlay.show_cursor=False
            rv=space.region_3d;rv.view_distance=11.6;rv.view_location=(-.5,0,.7)
            rv.view_rotation=Vector((-4.6,-8.1,-4.2)).to_track_quat('-Z','Y')
            rv.view_perspective='PERSP'
        # Workbench uses the active image node, independently of the Cycles shader.
        for mat in bpy.data.materials:
            if mat.node_tree is None:continue
            for node in mat.node_tree.nodes:
                if node.type=='TEX_IMAGE' and node.image and node.image.colorspace_settings.name=='sRGB':
                    mat.node_tree.nodes.active=node;break

    def seek(self,frame):
        if frame==self.last:return
        start=perf_counter();section,i=source_frame(frame);entry=section=='entry'
        body=self.entry if entry else self.solid
        self.frog.location=body['position'][i];self.frog.rotation_quaternion=body['quaternion'][i]
        if not entry:move_mesh(self.belly.data,(self.solid['belly_rest']+self.solid['belly_delta'][i])[self.map])
        elif self.last is None or source_frame(self.last)[0]!='entry':move_mesh(self.belly.data,self.rest)
        for j,root in enumerate(self.toys):
            visible=not entry and bool(self.solid['bunny_visible'][i,j])
            mesh=root.children[0];mesh.hide_viewport=not visible;mesh.hide_render=not visible
            if visible:
                root.location=self.solid['bunny_pos'][i,j];root.rotation_quaternion=self.solid['bunny_quat'][i,j]
        leaf,stem=self.leaves[section]
        self.plant.update(move_mesh,leaf[i],stem[i])
        if getattr(self.scene,'lotus_inspect_water','SURFACE')!='HIDE':self.read_water(section,i)
        self.last=frame;self.elapsed=perf_counter()-start

    def read_water(self,section,i):
        path=self.files[section][i]
        # The still-water opening contains hardlinked repetitions of one measured mesh.
        stat=path.stat();identity=(stat.st_dev,stat.st_ino) if stat.st_ino else path
        if self.water_source==identity:return
        with np.load(path,allow_pickle=False) as z:
            triangles(self.water.data,z['vertices'],z['faces'])
            mask=z['drop_physical'].astype(bool);self.drop_count=int(mask.sum())
            if self.drop_count:
                center=z['drops'][mask];radius=z['radii'][mask]
                axis=z['drop_axis'][mask];axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1.e-6)
                aspect=z['drop_aspect'][mask];v,f=self.drop_template
                along=(v@axis.T).T[:,:,None]*axis[:,None]
                long=radius*aspect**(2/3);short=radius*aspect**(-1/3)
                xyz=center[:,None]+short[:,None,None]*v+(long-short)[:,None,None]*along
                ids=f[None]+len(v)*np.arange(self.drop_count,dtype='i')[:,None,None]
                triangles(self.drops.data,xyz.reshape(-1,3),ids.reshape(-1,3))
            else:self.drops.data.clear_geometry()
        self.water_source=identity


viewer=None


def change_frame(scene,*unused):
    if viewer and scene==viewer.scene:viewer.seek(max(1,min(scene.frame_current,scene.frame_end)))


def water_view(scene,context):
    if not viewer or scene!=viewer.scene:return
    mode=scene.lotus_inspect_water
    viewer.water.hide_viewport=mode=='HIDE'
    viewer.water.display_type='WIRE' if mode=='WIRE' else 'SOLID'
    viewer.drops.hide_viewport=mode=='HIDE'
    if mode!='HIDE':viewer.read_water(*source_frame(scene.frame_current))


def header(self,context):
    if viewer and context.scene==viewer.scene:self.layout.prop(context.scene,'lotus_inspect_water',text='水面')


def self_check():
    checks=[];mesh_ids=set()
    last=viewer.scene.frame_end
    events=[m.frame for m in viewer.scene.timeline_markers if 145<=m.frame<=last]
    for frame in (1,29,79,144,145,*events,last,145,1,last):
        viewer.scene.frame_set(frame);section,i=source_frame(frame)
        body=viewer.entry if section=='entry' else viewer.solid
        np.testing.assert_allclose(viewer.frog.location,body['position'][i],atol=2.e-6)
        np.testing.assert_allclose(viewer.frog.rotation_quaternion,body['quaternion'][i],atol=2.e-6)
        belly=viewer.rest if section=='entry' else (body['belly_rest']+body['belly_delta'][i])[viewer.map]
        np.testing.assert_allclose(coordinates(viewer.belly.data),belly,atol=2.e-6)
        leaf,stem=viewer.leaves[section]
        np.testing.assert_allclose(coordinates(viewer.plant.objects[0].data)[:leaf.shape[1]],leaf[i],atol=2.e-6)
        tube=coordinates(viewer.plant.objects[1].data)[:-2].reshape(len(stem[i]),-1,3)
        np.testing.assert_allclose(tube.mean(axis=1),stem[i],atol=2.e-6)
        visible=0
        for j,root in enumerate(viewer.toys):
            present=section=='rabbit' and bool(body['bunny_visible'][i,j])
            assert present!=root.children[0].hide_viewport
            if present:
                np.testing.assert_allclose(root.location,body['bunny_pos'][i,j],atol=2.e-6)
                np.testing.assert_allclose(root.rotation_quaternion,body['bunny_quat'][i,j],atol=2.e-6)
            visible+=int(present)
        with np.load(viewer.files[section][i]) as z:
            np.testing.assert_array_equal(coordinates(viewer.water.data),z['vertices'])
            ids=np.empty(len(viewer.water.data.loops),dtype='i');viewer.water.data.loops.foreach_get('vertex_index',ids)
            np.testing.assert_array_equal(ids.reshape(-1,3),z['faces'])
            assert viewer.drop_count==np.count_nonzero(z['drop_physical'])
        mesh_ids.add(viewer.water.data.as_pointer())
        checks.append(dict(frame=frame,section=section,index=i,visible=visible,water_vertices=len(viewer.water.data.vertices),ms=round(1000*viewer.elapsed,1)))
    assert len(mesh_ids)==1 and viewer.scene.frame_end==144+len(viewer.solid['position'])-1
    assert hashlib.sha256(viewer.files['entry'][144].read_bytes()).digest()==hashlib.sha256(viewer.files['rabbit'][0].read_bytes()).digest()
    viewer.scene.lotus_inspect_water='HIDE';prior=viewer.water_source;fast=[]
    for frame in (29,last,145,(145+last)//2):
        viewer.scene.frame_set(frame);fast.append(round(viewer.elapsed*1000,1))
        assert viewer.water.hide_viewport and viewer.water_source==prior
    viewer.scene.lotus_inspect_water='SURFACE'
    with np.load(viewer.files['rabbit'][source_frame(viewer.scene.frame_current)[1]]) as z:
        np.testing.assert_array_equal(coordinates(viewer.water.data),z['vertices'])
    print('LOTUS_INSPECT_QA '+json.dumps(dict(open_seconds=round(viewer.open_seconds,2),frames=checks,
                                              hidden_water_seek_ms=fast,renderer=viewer.scene.render.engine)),flush=True)


if __name__=='__main__':
    viewer=Inspector()
    bpy.types.Scene.lotus_inspect_water=bpy.props.EnumProperty(name='水面显示',items=[
        ('SURFACE','实面','显示实测自由液面'),('WIRE','线框','查看水面下的角色'),('HIDE','隐藏','快速拖动角色；显示水面时读取当前帧')],update=water_view)
    bpy.app.handlers.frame_change_pre.append(change_frame)
    bpy.types.VIEW3D_HT_header.append(header)
    if '--check' in sys.argv:self_check()
