"""Build the playable Blender scene and render the Naiwa short from its numerical cache.

blender -b -P build_film.py -- --render
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
OUT = ROOT / "film"
TIMELINE = np.empty(0, dtype=int)


def frame_of(sample):
    return int(TIMELINE[sample])


def linearize_keys():
    # Set real F-curves explicitly. Blender can override the user preference
    # when an action is created for the shape-key animation clock.
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        sampled = curve.data_path in {"hide_render","hide_viewport"} or "Ripple tile offset" in curve.data_path
                        interpolation = "CONSTANT" if sampled else "LINEAR"
                        for point in curve.keyframe_points:
                            point.interpolation=interpolation
                        curve.update()


def linear(c):
    n = int(c, 16) / 255.0
    return n / 12.92 if n < 0.04045 else ((n + 0.055) / 1.055) ** 2.4


def rgb(hexcode):
    return tuple(linear(hexcode[i:i + 2]) for i in (0, 2, 4)) + (1.0,)


def surface(name, swatch, roughness=0.48, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = rgb(swatch)
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = m.diffuse_color
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metal
    return m


def mesh_obj(name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(mat)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    return obj


def sphere(name, pos, size, mat, parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=18)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.location = pos
    obj.scale = size
    obj.data.materials.append(mat)
    for f in obj.data.polygons:
        f.use_smooth = True
    return obj


def block(name, pos, dimensions, mat, bevel):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=pos)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    mod = obj.modifiers.new("Rounded edges", "BEVEL")
    mod.width, mod.segments = bevel, 4
    obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return obj


def stroke(name, points, radius, mat, widths=None):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 12
    curve.bevel_depth = radius
    curve.bevel_resolution = 4
    curve.use_fill_caps = True
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for i, (pt, coord) in enumerate(zip(spline.bezier_points, points)):
        pt.co = coord
        pt.handle_left_type = pt.handle_right_type = "AUTO"
        if widths:
            pt.radius = widths[i]
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def empty(name):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.empty_display_type = "PLAIN_AXES"
    obj.empty_display_size = 0.15
    return obj


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def animated_surface(obj, xyz):
    """Absolute shape keys embed all cache samples without playback scripts."""
    basis = obj.shape_key_add(name="Rest")
    obj.data.shape_keys.use_relative = False
    basis.interpolation = "KEY_LINEAR"
    total=len(TIMELINE)
    written=0
    for i, positions in enumerate(xyz):
        if i>=total: raise ValueError(f"Extra surface samples for {obj.name}")
        key = obj.shape_key_add(name=f"Sample {i:03d}", from_mix=False)
        key.interpolation = "KEY_LINEAR"
        key.data.foreach_set("co", np.ascontiguousarray(positions, dtype="f").ravel())
        # Blender stores absolute key times as floats. Recording each actual
        # key.frame avoids drift during long clips and keeps retiming exact.
        obj.data.shape_keys.eval_time = key.frame
        obj.data.shape_keys.keyframe_insert(data_path="eval_time", frame=frame_of(i))
        written+=1
    if written!=total: raise ValueError(f"Missing surface samples for {obj.name}: {written}/{total}")


def scanned_bunny(radius, idx):
    root = empty(f"Bunny {idx+1} • proxy center")
    shared_name=f"Stanford scan • {radius:.4f}"
    shared=bpy.data.meshes.get(shared_name)
    if shared is not None:
        obj=bpy.data.objects.new(f"Stanford Bunny {idx+1}",shared)
        bpy.context.collection.objects.link(obj)
        obj.parent=root
        obj.rotation_euler.z=math.radians((0,-14,14,-6,8)[idx%5])
        return root
    bpy.ops.wm.ply_import(filepath=str(ROOT/"assets/bunny/bunny.ply"),
                          forward_axis="Y",up_axis="Z")
    obj=bpy.context.selected_objects[0]
    obj.name=f"Stanford Bunny {idx+1}"
    mesh=obj.data
    mesh.name=shared_name
    mesh.transform(obj.matrix_world.copy())
    obj.matrix_world=Matrix.Identity(4)
    xyz=np.empty(3*len(mesh.vertices),dtype="f")
    mesh.vertices.foreach_get("co",xyz)
    scan=xyz.reshape(-1,3)
    # Stanford position data is Y-up. Rotate rigidly; the photographed
    # surface and ear shapes are preserved by a single uniform scale.
    p=np.column_stack((scan[:,0],-scan[:,2],scan[:,1])).astype(np.float64)
    z=p[:,2]-p[:,2].min()
    h=z.max()
    sole=p[z<.07*h,:2].mean(axis=0)
    head=p[(z>.55*h)&(z<.72*h),:2].mean(axis=0)
    hips=p[(z>.18*h)&(z<.39*h),:2].mean(axis=0)
    heading=head-hips
    yaw=-math.pi/2-math.atan2(heading[1],heading[0])
    p[:,:2]-=sole
    p[:,:2]=p[:,:2]@np.array(((math.cos(yaw),math.sin(yaw)),(-math.sin(yaw),math.cos(yaw))))
    p[:,2]=z
    p*=2.80*radius/h
    p[:,2]-=radius
    mesh.vertices.foreach_set("co",np.ascontiguousarray(p,dtype="f").ravel())
    # The Stanford range scan has open patches on its underside. Cap the
    # existing boundary loops so tumbling exposes porcelain instead of holes.
    import bmesh
    bm=bmesh.new(); bm.from_mesh(mesh)
    boundary=[e for e in bm.edges if e.is_boundary]
    filled=bmesh.ops.holes_fill(bm,edges=boundary,sides=0)['faces'] if boundary else []
    if filled:
        bmesh.ops.triangulate(bm,faces=filled)
        bm.normal_update(); bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth",np.ones(len(mesh.polygons),dtype=bool))
    mesh.materials.clear()
    mesh.materials.append(surface("Cool porcelain • scan", "AAB5C0",.58))
    mesh.update()
    obj.parent=root
    return root


def load_skin_lift(cache_path,cache):
    """Optional render-only clearance between the rigid proxy and scan soles."""
    path=cache_path.with_name("skin_binding.npz")
    if not path.exists():
        from skin_binding import compute_lifts
        return compute_lifts(cache)
    with np.load(path,allow_pickle=False) as binding:
        lift=np.asarray(binding["lift"])
        if lift.shape!=cache["bunny_pos"].shape[:2]:
            raise ValueError("Visual sole binding does not match the number of poses")
        if "time" in binding and not np.array_equal(binding["time"],cache["time"]):
            raise ValueError("Visual sole binding uses a different time base")
        if "cache_sha256" in binding:
            digest=hashlib.sha256(cache_path.read_bytes()).hexdigest()
            if digest!=str(binding["cache_sha256"]): raise ValueError("Skin binding belongs to a different cache")
        if not np.isfinite(lift).all() or np.any(lift<0):
            raise ValueError("Invalid visual sole clearance")
        return lift.copy()


def band_binding(cache,actor,idx,rotations):
    """Clear the visible scan from the current triangulated, moving sheet."""
    r=cache["ribbon_pos"]
    tri=cache["ribbon_tri"]
    initial=r[0,tri].astype(float)
    normals=np.cross(initial[:,1]-initial[:,0],initial[:,2]-initial[:,0])
    n=normals.sum(axis=0)
    n/=np.linalg.norm(n)
    if n[2]<0: n=-n
    # Only the projection basis is fixed. All triangle vertices and their
    # barycentric coordinates are evaluated anew as the sheet deforms in 3D.
    u=np.cross((0.,1.,0.),n)
    if np.linalg.norm(u)<1e-6: u=np.cross((1.,0.,0.),n)
    u/=np.linalg.norm(u)
    basis=np.column_stack((u,np.cross(n,u),n))
    model=actor.children[0]
    vertices=np.empty(len(model.data.vertices)*3,dtype=np.float32)
    model.data.vertices.foreach_get("co",vertices)
    points=vertices.reshape(-1,3)@np.asarray(model.rotation_euler.to_matrix()).T
    offset=np.zeros((len(r),3))
    pos=cache["bunny_pos"][:,idx]
    eligible=cache["bunny_supported"][:,idx].copy()
    eligible[1:]|=eligible[:-1].copy()
    for f in np.flatnonzero(eligible):
        sheet=(r[f]-pos[f])@basis
        p=points@(rotations[f].T@basis)
        gap=sheet_clearance(sheet,tri,p)
        offset[f]=n*gap
    return offset


def sheet_clearance(sheet,faces,points):
    """Furthest positive ray separation in projected (u,v,normal) space."""
    pad=.011
    low=sheet.min(axis=0); high=sheet.max(axis=0)
    keep=np.all((points[:,:2]>=low[:2])&(points[:,:2]<=high[:2]),axis=1)
    p=points[keep&(points[:,2]<high[2]+pad)]
    gap=0.
    for a,b,c in sheet[faces]:
        if not len(p): break
        lo=np.minimum(np.minimum(a,b),c); hi=np.maximum(np.maximum(a,b),c)
        q=p[(p[:,0]>=lo[0])&(p[:,0]<=hi[0])&(p[:,1]>=lo[1])&(p[:,1]<=hi[1])&(p[:,2]<hi[2]+pad-gap)]
        if not len(q): continue
        ab,ac=b-a,c-a
        det=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-12: continue
        x,y=q[:,0]-a[0],q[:,1]-a[1]
        ub=(x*ac[1]-y*ac[0])/det
        vc=(ab[0]*y-ab[1]*x)/det
        inside=(ub>=-1e-8)&(vc>=-1e-8)&(ub+vc<=1.+1e-8)
        if np.any(inside):
            height=a[2]+ub[inside]*ab[2]+vc[inside]*ac[2]
            gap=max(gap,float(np.max(height+pad-q[inside,2])))
    return gap


def transfer_map(points, cage, triangles):
    xy = points[:, :2]
    indices = np.zeros((len(xy),3), dtype=int)
    weights = np.zeros_like(indices,dtype=float)
    for tri in triangles:
        p = cage[tri,:2]
        matrix = np.stack((p[1]-p[0],p[2]-p[0]),axis=1)
        if abs(np.linalg.det(matrix)) < 1e-9:
            continue
        within = np.nonzero(np.all((xy >= p.min(axis=0)-1e-6) & (xy <= p.max(axis=0)+1e-6),axis=1))[0]
        uv = (xy[within]-p[0]) @ np.linalg.inv(matrix).T
        bary = np.column_stack((1-uv.sum(axis=1), uv))
        valid = np.all(bary >= -1e-6,axis=1)
        indices[within[valid]] = tri
        weights[within[valid]] = bary[valid]
    return indices, weights


def bind_floating_body(parts,parent,cache):
    """Skin every character surface to the same mass-bearing float nodes."""
    from float_body import weights_for
    xy=cache['body_node_xy']
    rest_z=cache['body_node_rest_z']
    delta=cache['body_node_delta']
    skeleton=bpy.data.armatures.new('Distributed buoyancy nodes')
    rig=bpy.data.objects.new('Naiwa • floating body deformation',skeleton)
    bpy.context.collection.objects.link(rig)
    rig.parent=parent
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True); bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    names=[]
    for j,(x,y) in enumerate(xy):
        bone=skeleton.edit_bones.new(f'Float node {j+1:02d}')
        bone.head=(float(x),float(y),float(rest_z[j])); bone.tail=bone.head+Vector((0,.12,0))
        names.append(bone.name)
    bpy.ops.object.mode_set(mode='OBJECT')
    skeleton.display_type='STICK'
    for sample,heights in enumerate(delta):
        for name,value in zip(names,heights):
            bone=rig.pose.bones[name]
            bone.location.z=float(value)
            bone.keyframe_insert(data_path='location',index=2,frame=frame_of(sample))
    for ob in parts:
        points=np.empty(3*len(ob.data.vertices),dtype=np.float32)
        ob.data.vertices.foreach_get('co',points); points=points.reshape(-1,3)
        points_xy=np.column_stack((points[:,0],points[:,2]-1.585))
        weights=weights_for(points_xy)
        for j,name in enumerate(names):
            group=ob.vertex_groups.new(name=name)
            column=weights[:,j]
            unit=np.flatnonzero(column==1.)
            if len(unit): group.add(unit.tolist(),1.,'REPLACE')
            for index in np.flatnonzero((column>0.)&(column<1.)):
                group.add([int(index)],float(column[index]),'REPLACE')
        skin=ob.modifiers.new('Floating body nodes','ARMATURE')
        skin.object=rig
        skin.use_vertex_groups=True; skin.use_bone_envelopes=False
    cage_weights=weights_for(cache['belly_rest'][:,:2])
    return delta@cage_weights.T


def frog(cache):
    path = ROOT / "assets/naiwa/Naiwa.obj"
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    parts = list(bpy.context.selected_objects)
    parent = empty("Naiwa • vertical flotation")
    belly = next(p for p in parts if p.name=="Belly")
    for p in parts:
        # The current OBJ importer stores its axis conversion on the object.
        # Bake the standing, Z-up mesh before applying the belly-up rotation.
        p.data.transform(p.matrix_world.copy())
        p.matrix_world = Matrix.Identity(4)
        p.parent = parent
        p.rotation_euler = (-math.pi/2,0,0)
        p.location = (0,-1.585,0)
    for i,z in enumerate(cache["torso_z"]):
        parent.location.z = float(z)
        parent.keyframe_insert(data_path="location",frame=frame_of(i))
    cage_body_z=bind_floating_body(parts,parent,cache) if 'body_node_delta' in cache else None
    rest = np.empty(len(belly.data.vertices)*3,dtype="f")
    belly.data.vertices.foreach_get("co", rest)
    rest = rest.reshape(-1,3)
    oriented = np.column_stack((rest[:,0],rest[:,2]-1.585,-rest[:,1]))
    idx, weight = transfer_map(oriented, cache["belly_rest"], cache["belly_faces"])
    # Force exact zero displacement at the seam shared with Body.
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(belly.data)
    rim=[v.index for v in bm.verts if v.is_boundary]
    bm.free()
    weight[rim]=0
    def frames():
        for sample,delta in enumerate(cache["belly_delta"]):
            if cage_body_z is not None:
                delta=delta.copy()
                delta[:,2]-=cage_body_z[sample]
            d = (delta[idx]*weight[:,:,None]).sum(axis=1)
            yield rest+np.column_stack((d[:,0],-d[:,2],d[:,1]))
    animated_surface(belly, frames())
    return parent


def pond(cache, cache_path):
    x, y = cache["water_x"], cache["water_y"]
    xx, yy = np.meshgrid(x,y)
    flat = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    nx=len(x)
    faces=[(j*nx+i,j*nx+i+1,(j+1)*nx+i+1,(j+1)*nx+i) for j in range(len(y)-1) for i in range(nx-1)]
    mat = surface("Pond water • dielectric surface","B4E5DA",.063)
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    position=nodes.new("ShaderNodeNewGeometry")
    sep=nodes.new("ShaderNodeSeparateXYZ")
    links.new(position.outputs["Position"],sep.inputs[0])
    scale=nodes.new("ShaderNodeMath")
    scale.operation="MULTIPLY_ADD"
    scale.inputs[1].default_value=9.0
    scale.inputs[2].default_value=.5
    links.new(sep.outputs["Z"],scale.inputs[0])
    ramp=nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color=rgb("91C5BB")
    ramp.color_ramp.elements[1].color=rgb("DCF1E6")
    ramp.color_ramp.elements.new(.5).color=rgb("B5DBD0")
    links.new(scale.outputs[0],ramp.inputs[0])
    links.new(ramp.outputs["Color"],nodes["Principled BSDF"].inputs["Base Color"])
    shader=nodes["Principled BSDF"]
    shader.inputs["Transmission Weight"].default_value=.97
    shader.inputs["IOR"].default_value=1.333
    shader.inputs["Specular IOR Level"].default_value=.55
    # Fine capillary-scale texture sits on the unchanged long-wave mesh.
    stretch=nodes.new("ShaderNodeVectorMath")
    stretch.operation="MULTIPLY"
    stretch.inputs[1].default_value=(1.4,3.8,.7)
    links.new(position.outputs["Position"],stretch.inputs[0])
    grain=nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value=2.2
    grain.inputs["Detail"].default_value=1.4
    links.new(stretch.outputs[0],grain.inputs["Vector"])
    bump=nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value=.09
    bump.inputs["Distance"].default_value=.016
    links.new(grain.outputs["Fac"],bump.inputs["Height"])
    links.new(bump.outputs["Normal"],shader.inputs["Normal"])
    if cache_path.with_name("ripple_index.json").is_file():
        from ripple_material import attach_ripple_field
        attach_ripple_field(mat,position.outputs["Position"],bump.outputs["Normal"],cache_path,TIMELINE)
    water=mesh_obj("Pond • simulated free surface",flat,faces,mat)
    def water_steps():
        coords=np.ascontiguousarray(flat,dtype=np.float32)
        for z in cache["water_z"]:
            coords[:,2]=z.ravel()
            yield coords
    animated_surface(water,water_steps())
    return water


def add_impact_surface(scene,cache,manifest_path,water):
    """Embed time-varying Taichi free-surface topology in native Blender meshes."""
    if not manifest_path.is_file(): return False
    data=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    collection=bpy.data.collections.new("Taichi • local 3D water surface")
    scene.collection.children.link(collection)
    t=cache['time']
    step=float(np.median(np.diff(t)))
    frames_seen=set()
    peak=(-np.inf,None)
    source_material=water.data.materials[0]
    feather_material=None
    for item in data['frames']:
        seconds=float(item['time'])
        if seconds<t[0]-.51*step or seconds>t[-1]+.51*step: continue
        sample=int(np.argmin(np.abs(t-seconds)))
        if sample in frames_seen: raise ValueError(f'Duplicate water surface for simulation sample {sample}')
        frames_seen.add(sample)
        with np.load(manifest_path.parent/item['file'],allow_pickle=False) as frame:
            points=np.ascontiguousarray(frame['vertices'],dtype=np.float32).reshape(-1,3)
            faces=np.ascontiguousarray(frame['faces'],dtype=np.int32).reshape(-1,3)
            blend=np.ascontiguousarray(frame['blend'],dtype=np.float32).ravel() if 'blend' in frame else None
        if not len(faces): continue
        if len(points)==0 or faces.min()<0 or faces.max()>=len(points) or not np.isfinite(points).all():
            raise ValueError(f'Invalid detailed water geometry at {seconds:.3f}s')
        # A high percentile follows the raised water sheet without being led
        # by an isolated spray particle. Use the same frame for the report still.
        high=points[blend>.6,2] if blend is not None else points[:,2]
        if len(high):
            triangle=points[faces]
            area=.5*np.linalg.norm(np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]),axis=1)
            if blend is not None: area*=blend[faces].mean(axis=1)
            crest=float(np.quantile(high,.97)*np.sqrt(area.sum()))
        else: crest=-np.inf
        if crest>peak[0]: peak=crest,seconds
        name=f'3D water • {seconds:.3f}s'
        mesh=bpy.data.meshes.new(name)
        mesh.vertices.add(len(points)); mesh.vertices.foreach_set('co',points.ravel())
        mesh.loops.add(3*len(faces)); mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set('loop_start',np.arange(0,3*len(faces),3,dtype=np.int32))
        mesh.polygons.foreach_set('vertices',faces.ravel())
        mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
        mesh.update(calc_edges=True)
        if blend is None:
            mesh.materials.append(source_material)
        else:
            if len(blend)!=len(points) or not np.isfinite(blend).all(): raise ValueError('Invalid water overlap weights')
            attr=mesh.attributes.new('impact_blend','FLOAT','POINT')
            attr.data.foreach_set('value',np.clip(blend,0.,1.))
            if feather_material is None:
                feather_material=source_material.copy()
                feather_material.name='3D water • seamless transition'
                nodes=feather_material.node_tree.nodes; links=feather_material.node_tree.links
                output=next(node for node in nodes if node.type=='OUTPUT_MATERIAL' and node.is_active_output)
                original=output.inputs['Surface'].links[0].from_socket
                mask=nodes.new('ShaderNodeAttribute'); mask.attribute_name='impact_blend'
                clear=nodes.new('ShaderNodeBsdfTransparent'); fade=nodes.new('ShaderNodeMixShader')
                links.new(mask.outputs['Fac'],fade.inputs[0]);links.new(clear.outputs[0],fade.inputs[1])
                links.new(original,fade.inputs[2]);links.new(fade.outputs[0],output.inputs['Surface'])
            mesh.materials.append(feather_material)
        obj=bpy.data.objects.new(name,mesh); collection.objects.link(obj)
        start=frame_of(sample); end=frame_of(sample+1) if sample+1<len(t) else start+1
        for film_frame,hidden in ((start-1,True),(start,False),(end,True)):
            obj.hide_render=hidden; obj.hide_viewport=hidden
            obj.keyframe_insert(data_path='hide_render',frame=film_frame)
            obj.keyframe_insert(data_path='hide_viewport',frame=film_frame)
    scene['local_water_3d_frames']=len(collection.objects)
    if not len(collection.objects): raise ValueError('The detailed water manifest contains no nonempty frames')
    scene['local_water_3d_peak_s']=peak[1]
    print('EMBEDDED LOCAL WATER',len(collection.objects),'meshes',flush=True)
    return True


def entry_spray(cache,volume_surface=False):
    from splash import build_splash
    spl=build_splash(cache)
    cold=surface("Airborne pond water","E0F1E9",.060)
    cold_shader=cold.node_tree.nodes["Principled BSDF"]
    cold_shader.inputs["Transmission Weight"].default_value=.98
    cold_shader.inputs["IOR"].default_value=1.333
    froth=surface("Aerated rim","D8EDE4",.30)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1)
    obj=bpy.context.object
    verts=np.array([tuple(v.co) for v in obj.data.vertices])
    faces=np.array([tuple(p.vertices) for p in obj.data.polygons])
    bpy.data.objects.remove(obj,do_unlink=True)
    for name, centers,radius,zscale,mat in (
        ("Entry spray",spl["splash_pos"],.65*spl["splash_radius"],spl["splash_stretch"],cold),
        ("Surface foam",spl["foam_pos"],spl["foam_radius"]*np.sqrt(spl["foam_opacity"]),np.full_like(spl["foam_radius"],.19),froth)
    ):
        if volume_surface and name=='Entry spray': continue
        count=centers.shape[1]
        if not count:
            continue
        xyz=radius[:,:,None,None]*verts[None,None,:,:]
        if name == "Entry spray":
            # Elongation follows each drop's motion, including the turn at its apex.
            prev=np.roll(centers,1,axis=0)
            after=np.roll(centers,-1,axis=0)
            prev=np.where((np.roll(radius,1,axis=0)>0)[:,:,None],prev,centers)
            after=np.where((np.roll(radius,-1,axis=0)>0)[:,:,None],after,centers)
            motion=after-prev
            direction=motion/np.maximum(np.linalg.norm(motion,axis=-1,keepdims=True),1.e-8)
            long_axis=np.einsum("vi,fni->fnv",verts,direction)
            xyz+=((radius*(zscale-1.))[:,:,None]*long_axis)[:,:,:,None]*direction[:,:,None,:]
        else:
            xyz[:,:,:,2]*=zscale[:,:,None]
        xyz+=centers[:,:,None,:]
        frames=xyz.reshape(len(radius),-1,3)
        polys=(faces[None,:,:]+len(verts)*np.arange(count)[:,None,None]).reshape(-1,3)
        obj=mesh_obj(name,frames[0],polys.tolist(),mat)
        animated_surface(obj,frames)
    if volume_surface: return
    crest=mesh_obj("Displaced water • broken splash lip",spl["crest_pos"][0],spl["crest_tri"].tolist(),cold)
    animated_surface(crest,spl["crest_pos"])
    rounded=crest.modifiers.new("Smooth the reconstructed spray lip","SUBSURF")
    rounded.levels=1
    rounded.render_levels=2


def stage(cache):
    # Ribbon endpoints are pinned. The Y midpoint and X midpoint determine
    # the set anchor independently of the changing center-sheet displacement.
    strip=cache["ribbon_pos"][0]
    ymin,ymax=np.min(strip[:,1]),np.max(strip[:,1])
    ends=strip[(np.isclose(strip[:,1],ymin))|(np.isclose(strip[:,1],ymax))]
    mount_x=float(ends[:,0].mean())
    dock_offset=mount_x+2.85
    x0,x1=cache["water_x"][[0,-1]]
    y0,y1=cache["water_y"][[0,-1]]
    bank=surface("Olivine shoreline","6C8B70",.76)
    tray=surface("Mineral pool bed","769B87",.85)
    nodes, links=tray.node_tree.nodes,tray.node_tree.links
    position=nodes.new("ShaderNodeNewGeometry")
    drift=nodes.new("ShaderNodeTexNoise")
    drift.inputs["Scale"].default_value=.83
    drift.inputs["Detail"].default_value=3.0
    links.new(position.outputs["Position"],drift.inputs["Vector"])
    palette=nodes.new("ShaderNodeValToRGB")
    palette.color_ramp.elements[0].color=rgb("173F4F")
    palette.color_ramp.elements[1].color=rgb("558786")
    links.new(drift.outputs["Fac"],palette.inputs[0])
    links.new(palette.outputs[0],nodes["Principled BSDF"].inputs["Base Color"])
    leaf=surface("Lily cuticle","376D56",.39)
    vein=surface("Leaf vein","658366",.50)
    reed=surface("Reed green","73945B",.62)
    reedhead=surface("Russet seed head","9F6949",.68)
    stone=surface("Wet river stone","66766E",.42)
    wood=surface("Pier timbers","7C614B",.65)
    grain=surface("Weathered dock boards","BD9B73",.66)
    nd,lk=grain.node_tree.nodes,grain.node_tree.links
    geo=nd.new("ShaderNodeNewGeometry")
    scale=nd.new("ShaderNodeVectorMath"); scale.operation="MULTIPLY"
    scale.inputs[1].default_value=(36,2.7,14)
    lk.new(geo.outputs["Position"],scale.inputs[0])
    noise=nd.new("ShaderNodeTexNoise");noise.inputs["Scale"].default_value=1.8;noise.inputs["Detail"].default_value=3.
    lk.new(scale.outputs[0],noise.inputs["Vector"])
    tint=nd.new("ShaderNodeValToRGB")
    tint.color_ramp.elements[0].color=rgb("705948")
    tint.color_ramp.elements[1].color=rgb("C8B093")
    lk.new(noise.outputs["Fac"],tint.inputs[0]);lk.new(tint.outputs[0],nd["Principled BSDF"].inputs["Base Color"])
    micro=nd.new("ShaderNodeBump");micro.inputs["Strength"].default_value=.17;micro.inputs["Distance"].default_value=.009
    lk.new(noise.outputs["Fac"],micro.inputs["Height"]);lk.new(micro.outputs[0],nd["Principled BSDF"].inputs["Normal"])
    depth=float(cache["pond_depth"]) if "pond_depth" in cache else 1.40
    block("Deep pond",((x0+x1)/2,(y0+y1)/2,-depth-.145),(x1-x0+.06,y1-y0+.06,.29),tray,.13)
    rng=random.Random(39)
    pebbles=[surface("Submerged stone "+str(i),c,.76) for i,c in enumerate(("587F80","829990","4C7377"))]
    for k in range(67):
        a=rng.uniform(0,2*math.pi); d=rng.uniform(1.24,min(x1,y1))
        xx,yy=d*math.cos(a),d*math.sin(a)
        r=rng.uniform(.045,.18)
        rock=sphere("Submerged pebble",(xx,yy,-depth+.015),(r*1.25,r,r*.60),rng.choice(pebbles))
        rock.rotation_euler.z=a
        for vertex in rock.data.vertices:
            vx,vy,vz=vertex.co
            vertex.co*=1+.082*math.sin(3*vx+vy+1.6*a)*math.cos(4*vy-2*vz)
    # A continuous low bank conceals the edges of the rectangular solver grid.
    nd,lk=bank.node_tree.nodes,bank.node_tree.links
    geom=nd.new("ShaderNodeNewGeometry")
    soil=nd.new("ShaderNodeTexNoise");soil.inputs["Scale"].default_value=4.5;soil.inputs["Detail"].default_value=4.0
    lk.new(geom.outputs["Position"],soil.inputs["Vector"])
    moss=nd.new("ShaderNodeValToRGB")
    moss.color_ramp.elements[0].color=rgb("384F41")
    moss.color_ramp.elements[1].color=rgb("89946D")
    lk.new(soil.outputs["Fac"],moss.inputs[0]);lk.new(moss.outputs[0],nd["Principled BSDF"].inputs["Base Color"])
    bump=nd.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.21;bump.inputs["Distance"].default_value=.041
    lk.new(soil.outputs["Fac"],bump.inputs["Height"]);lk.new(bump.outputs[0],nd["Principled BSDF"].inputs["Normal"])
    # At the foot of the slope use the very same sediment palette as the
    # deep floor. Blend by elevation so the join under clear water disappears.
    floor_noise=nd.new("ShaderNodeTexNoise")
    floor_noise.inputs["Scale"].default_value=.83
    floor_noise.inputs["Detail"].default_value=3.
    lk.new(geom.outputs["Position"],floor_noise.inputs["Vector"])
    silt=nd.new("ShaderNodeValToRGB")
    silt.color_ramp.elements[0].color=rgb("173F4F")
    silt.color_ramp.elements[1].color=rgb("558786")
    lk.new(floor_noise.outputs["Fac"],silt.inputs[0])
    height=nd.new("ShaderNodeSeparateXYZ");lk.new(geom.outputs["Position"],height.inputs[0])
    damp=nd.new("ShaderNodeMapRange");damp.interpolation_type="SMOOTHERSTEP"
    damp.inputs["From Min"].default_value=-depth+.06;damp.inputs["From Max"].default_value=.16
    lk.new(height.outputs["Z"],damp.inputs["Value"])
    color=nd.new("ShaderNodeMixRGB")
    lk.new(damp.outputs["Result"],color.inputs[0]);lk.new(silt.outputs[0],color.inputs[1]);lk.new(moss.outputs[0],color.inputs[2])
    lk.new(color.outputs[0],nd["Principled BSDF"].inputs["Base Color"])
    def shore_point(angle,distance):
        co,si=math.cos(angle),math.sin(angle)
        rx=(x1 if co>=0 else -x0)-1.15
        ry=(y1 if si>=0 else -y0)-1.20
        edge=1/math.hypot(co/rx,si/ry)+.36*math.sin(3*angle+.2)+.28*math.cos(5*angle)+.16*math.sin(11*angle)
        r=edge+distance
        z=-.33+.84*(1-math.exp(-.91*distance))+.075*math.sin(9*angle+.32*distance)+.029*math.sin(17*angle+1.62*distance)
        return r*co,r*si,z
    shore=[];faces=[]
    sectors=180
    distances=(-1.35,-.98,-.70,-.43,-.22,0.,.18,.37,.62,.91,1.28,1.7,2.2,2.9,3.8,5.3,7.8,11.5,16.)
    for j,distance in enumerate(distances):
        for i in range(sectors):
            shore.append(shore_point(2*math.pi*i/sectors,distance))
            if j:
                a=(j-1)*sectors+i;b=(j-1)*sectors+(i+1)%sectors
                faces.append((a,a+sectors,b+sectors,b))
    mesh_obj("Mossy far bank",shore,faces,bank)
    # Slender tapered blades break up the far-bank horizon in the low shots.
    grassmat=surface("Shore grasses","637952",.67)
    grass=[];tri=[]
    for i in range(1250):
        a=rng.uniform(0,2*math.pi); d=.44+4.3*rng.random()**1.65
        x,y,z=shore_point(a,d)
        density=max(0.,.34+.34*math.sin(3.*a+.44*d)+.29*math.sin(8.*a-d))
        height_scale=rng.uniform(.55,.92)+1.18*density**2
        for k in range(rng.randrange(5,10)):
            tilt=rng.uniform(0,2*math.pi); h=rng.uniform(.10,.29)*height_scale; w=rng.uniform(.008,.024)*height_scale
            c,s=math.cos(tilt),math.sin(tilt)
            b=len(grass)
            grass.extend(((x-w*s,y+w*c,z),(x+w*s,y-w*c,z),
                          (x+.12*h*c-.68*w*s,y+.12*h*s+.68*w*c,z+.55*h),
                          (x+.12*h*c+.68*w*s,y+.12*h*s-.68*w*c,z+.55*h),
                          (x+.44*h*c,y+.44*h*s,z+h)))
            tri.extend(((b,b+1,b+3,b+2),(b+2,b+3,b+4)))
    mesh_obj("Shore grasses",grass,tri,grassmat)
    for i,(xb,yb) in enumerate([(-3.8,3.68),(-1.85,4.12),(1.68,4.15),(3.65,3.4),(-4.18,.95),(4.2,1.3)]):
        x,y=xb*(x1-x0)/9.6,yb*(y1-y0)/9.6
        for k in range(4):
            xx=x+rng.uniform(-.19,.19); yy=y+rng.uniform(-.18,.18); h=rng.uniform(.35,.86)
            sway=rng.uniform(-.12,.12)
            stroke("Reed",[(xx,yy,-.10),(xx+sway*.2,yy,.18),(xx+sway,yy+.07,h)],.018,reed,[1.15,.84,.55])
            sph=sphere("Cattail",(xx+sway,yy+.07,h),(.028,.030,.115),reedhead)
            sph.rotation_euler.y=sway*.7
        sphere("Bank pebble",(x-.19,y+.08,-.042),(.18,.13,.095),stone)
    water_z=cache["water_z"]
    water_x,water_y=cache["water_x"],cache["water_y"]
    pads=[(-1.9,1.7,.32),(-2.32,1.65,.17),(1.5,2.22,.31),(1.84,2.17,.17),
          (2.04,-1.25,.23),(2.30,-1.33,.13),(-1.08,-2.57,.21),
          (3.48,.88,.19),(3.78,.98,.11),(-3.32,3.42,.20),(1.10,4.98,.21),(1.39,5.10,.13)]
    for i,(x,y,r) in enumerate(pads):
        # Radial fan with a narrow notch. Rim keys ride a nearby water sample.
        points=[(0,0,.007)];faces=[]
        for ring in range(1,5):
            u=ring/4
            for j in range(49):
                a=-2.7+5.96*j/48
                radius=r*u*(1+.042*math.sin(5*a+.61*i)+.021*math.cos(8*a))*min(1.,.64+.16*min(j,48-j))
                points.append((radius*math.cos(a),radius*.86*math.sin(a),.007+.013*u*u*math.sin(3*a+1.5*i)+.009*u**3))
                b=len(points)-1
                if j>0:
                    faces.append((0,b-1,b) if ring==1 else (b-50,b-1,b,b-49))
        pad=mesh_obj("Water lily pad",points,faces,leaf)
        pad.location=(x,y,.014)
        for j in range(3):
            a=.35+j*1.76
            v=stroke("Lily vein",[(0,0,.010),(r*.38*math.cos(a),r*.35*math.sin(a),.012),(r*.78*math.cos(a),r*.66*math.sin(a),.013)],.0032,vein,[1,.58,.16])
            v.parent=pad
        iy=int(np.clip(np.abs(water_y-y).argmin(),1,len(water_y)-2))
        ix=int(np.clip(np.abs(water_x-x).argmin(),1,len(water_x)-2))
        slope_x=(water_z[:,iy,ix+1]-water_z[:,iy,ix-1])/(water_x[ix+1]-water_x[ix-1])
        slope_y=(water_z[:,iy+1,ix]-water_z[:,iy-1,ix])/(water_y[iy+1]-water_y[iy-1])
        for i,h in enumerate(water_z[:,iy,ix]):
            pad.location.z=.013+float(h)
            pad.keyframe_insert(data_path="location",frame=frame_of(i))
            pad.rotation_euler=(math.atan(slope_y[i]),-math.atan(slope_x[i]),0.)
            pad.keyframe_insert(data_path="rotation_euler",frame=frame_of(i))
    for i in range(9):
        block("Dock plank",(-5.03+i*.263+dock_offset,.16,.24),(.255,1.45,.13),grain,.028)
    for y in [-.39,.69]:
        block("Dock stringer",(-3.97+dock_offset,y,.14),(2.55,.12,.12),wood,.024)
        for x in [-4.64,-3.03]:
            block("Dock pier",(x+dock_offset,y,-.15),(.12,.12,.60),wood,.020)
    from prop_art import build_prop,rubber_material
    build_prop()
    ribbon=mesh_obj("Ribbon • simulated elastic surface",cache["ribbon_pos"][0],cache["ribbon_tri"].tolist(),rubber_material())
    animated_surface(ribbon,cache["ribbon_pos"])
    solid=ribbon.modifiers.new("Hem thickness","SOLIDIFY")
    solid.thickness=.022
    solid.offset=0.0


def light(name, pos, power, size, target, color, shape="DISK"):
    data=bpy.data.lights.new(name,"AREA")
    data.energy=power
    data.shape=shape
    data.size=size
    data.color=rgb(color)[:3]
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.location=pos
    aim(obj,target)


def camera(name, pos, target, width):
    data=bpy.data.cameras.new(name)
    distance=(Vector(pos)-Vector(target)).length
    data.type="PERSP"
    data.sensor_fit="HORIZONTAL"
    data.lens=36.0*distance/width
    data.dof.use_dof=True
    data.dof.focus_distance=distance
    data.dof.aperture_fstop=3.8
    obj=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(obj)
    obj.location=pos
    aim(obj,target)
    return obj


def fit_wide_shot(cam,cache,start,end,anchor_x):
    """Keep the actual sampled flight visible for the full duration of a wide shot."""
    times=cache["time"]
    subset=(times>=start)&(times<=end)
    centers=cache["bunny_pos"][subset].reshape(-1,3)
    if not len(centers): return
    radius=float(np.max(cache["bunny_radius"]))
    extents=np.array([(0,0,2*radius),(0,0,-radius),(radius,0,0),(-radius,0,0)])
    points=(centers[:,None,:]+extents[None,:,:]).reshape(-1,3)
    points=np.vstack((points,[[anchor_x,.16,.9],[.82,.2,.75],[-.82,.2,.75],[0,1.61,.66],[0,-1.6,.23]]))
    local=(points-np.array(cam.location))@np.asarray(cam.rotation_euler.to_matrix())
    depth=np.maximum(-local[:,2],1e-4)
    # Sensor fit is horizontal. Scale the lens once, keeping the shot static.
    span=2*cam.data.lens/cam.data.sensor_width
    x=np.abs(span*local[:,0]/depth)
    y=np.abs((16/9)*span*local[:,1]/depth)
    overflow=max(float(x.max()/.94),float(y.max()/.89),1.)
    cam.data.lens/=overflow


def setup_cameras(scene,cache):
    times=cache["time"]
    rabbits=cache["bunny_pos"]
    source=rabbits[0,0] if rabbits.shape[1] else np.array([-2.85,.16,.97])
    depart=np.nonzero(np.abs(rabbits[:,0,0]-source[0])>.08)[0] if rabbits.shape[1] else []
    if "bunny_supported" in cache and rabbits.shape[1]:
        supported=cache["bunny_supported"][:,0]
        release=np.flatnonzero(supported[:-1] & ~supported[1:])+1
        if len(release): depart=release
    leave=float(times[depart[0]]) if len(depart) else 4.05
    launch_x=float(np.mean(cache["ribbon_pos"][0][:,0]))
    gap=abs(launch_x)
    center=launch_x*.48
    if "belly_impulse" in cache and np.any(cache["belly_impulse"]>1e-4):
        arrive=float(times[np.nonzero((cache["belly_impulse"]>1e-4).any(axis=1))[0][0]])
    else:
        arrive=float(times[np.argmin(np.abs(rabbits[:,0,0]-.0))]) if rabbits.shape[1] else 5.
    def shot(t,obj):
        sample=np.abs(times-t).argmin()
        m=scene.timeline_markers.new(obj.name,frame=frame_of(sample))
        m.camera=obj
    peak=float(np.max(cache["torso_z"]))
    wide=camera("01 • Arrival",(center+3.4,-9.1,8.7),(center+.10,.0,max(.59,.5*peak)),max(gap+3.55,6.8))
    shot(0,wide)
    scene.camera=wide
    shore=camera("02 • Water entry",(3.68,4.37,3.18),(.0,.19,.32),4.54)
    shot(.50,shore)
    pool_width=float(np.ptp(cache['water_x']))
    pool_depth=float(np.ptp(cache['water_y']))
    basin=camera('02b • To the far bank',(2.4,15.4,6.55),(-.23,.1,.05),pool_width*1.23)
    basin.data.type='ORTHO';basin.data.dof.use_dof=False
    basin.data.ortho_scale=max(1.21*pool_width,1.1*pool_depth)
    shot(1.40,basin)
    band=camera("03 • At the ribbon",(launch_x+3.22,-3.05,2.80),(launch_x-.05,.16,.84),2.60)
    shot(max(.3,leave-1.05),band)
    flight=camera("04 • Across the pond",(center+1.35,-10.8,7.65),(center,.13,1.15),gap+3.0)
    fit_wide_shot(flight,cache,leave-.1,arrive-.26,launch_x)
    shot(leave-.10,flight)
    focus=camera("05 • The landing",(4.45,-2.38,2.17),(.0,.27,.86),3.65)
    shot(max(leave+.48,arrive-.26),focus)
    last=arrive
    water_contact=None
    if rabbits.shape[1]>1:
        volleys=camera("06 • Across the whole pond",(-5.2,-14.6,6.3),(-.24,.1,.05),1.30*pool_width)
        volleys.data.type='ORTHO'; volleys.data.dof.use_dof=False
        volleys.data.ortho_scale=max(1.21*pool_width,1.10*pool_depth)
        shot(arrive+.32,volleys)
        hit_times=[]
        if 'bunny_first_contact_s' in cache:
            hit_times=[float(v) for v in cache['bunny_first_contact_s'] if np.isfinite(v) and 0<v<=times[-1]]
        else:
            for impulses in cache["belly_impulse"].T:
                hit_frames=np.flatnonzero(impulses>1e-4)
                if hit_frames.size: hit_times.append(float(times[hit_frames[0]]))
        middle=hit_times[2]+.32 if len(hit_times)>=3 else float(times[-1])
        if len(hit_times)>=3:
            reverse=camera("07 • Crossing traces",(center+4.4,-10.4,5.8),(center-.13,.10,1.10),gap+3.73)
            fit_wide_shot(reverse,cache,middle,hit_times[-1]+.45,launch_x)
            shot(hit_times[2]+.32,reverse)
        last=max(hit_times,default=arrive)
        if "bunny_quat" in cache and len(hit_times)==rabbits.shape[1]:
            cluster=camera('08 • Chain reaction',(3.55,-3.2,3.05),(.18,.18,.69),3.72)
            shot(last-.20,cluster)
            field=cache["water_z"]
            for i,hit in enumerate(hit_times):
                trajectory=rabbits[:,i]
                x_index=np.abs(cache["water_x"]-trajectory[:,0,None]).argmin(axis=1)
                y_index=np.abs(cache["water_y"]-trajectory[:,1,None]).argmin(axis=1)
                water_level=field[np.arange(len(times)),y_index,x_index]
                below=trajectory[:,2]-cache["bunny_radius"][i]<=water_level
                crossing=np.flatnonzero(below&(times>hit+.18))
                if not len(crossing): continue
                t=float(times[crossing[0]])
                center_xy=trajectory[crossing[0],:2]*.46
                look_at=(float(center_xy[0]),float(center_xy[1]),.44)
                rolling=camera("09 • Over the waterline",(look_at[0]+3.25,-3.18,3.25),look_at,3.85)
                resume=t+.18
                starts=cache["bunny_departure_s"]
                upcoming=starts[starts>t-.18]
                if len(upcoming): resume=min(resume,float(upcoming[0])-.09)
                if resume>t-.55:
                    shot(t-.68,rolling)
                    if len(upcoming): shot(resume,reverse if len(hit_times)>=3 and resume>middle else volleys)
                    water_contact=t
                    break
    final_time=min(float(times[-1])-.6,max(last+.48,(water_contact or 0)+.48))
    bounds=np.array([[-.82,-1.6],[.82,1.6]])
    if rabbits.shape[1]:
        bounds=np.vstack((bounds,rabbits[times>=final_time,:,:2].reshape(-1,2)))
    target=np.append(.5*(bounds.min(axis=0)+bounds.max(axis=0)),.15)
    finish=camera("10 • Ripples",target+np.array((4.15,-2.85,7.95)),target,4.62)
    fit_wide_shot(finish,cache,final_time,float(times[-1]),0.)
    shot(final_time,finish)
    if water_contact is not None:
        scene["bunny_water_contact_shot_s"]=water_contact
    return leave,arrive


def studio(scene,size,samples):
    scene.world=bpy.data.worlds.new("Pond skylight")
    scene.world.use_nodes=True
    background=scene.world.node_tree.nodes.get("Background")
    env=scene.world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image=bpy.data.images.load(str(ROOT/"assets/lighting/forest.exr"))
    scene.world.node_tree.links.new(env.outputs["Color"],background.inputs["Color"])
    background.inputs[1].default_value=.73
    light("Softbox",(-3.7,-3.24,7.2),375,5.5,(0,0,0),"FFF3E0")
    light("Cool fill",(4.5,-1,5.2),165,4.4,(0,0,0),"DFEEFC")
    # Use the outdoor sky and vegetation for glossy reflections. Studio
    # fill lights illuminate the character without painting panels on the pond.
    for fill in bpy.data.lights:
        fill.specular_factor=.0
    scene.render.engine="CYCLES"
    try:
        prefs=bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type="OPTIX"
        prefs.refresh_devices()
        for dev in prefs.devices:
            dev.use=dev.type=="OPTIX"
        scene.cycles.device="GPU" if any(d.use for d in prefs.devices) else "CPU"
    except (RuntimeError,TypeError):
        scene.cycles.device="CPU"
    scene.cycles.samples=samples
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.adaptive_threshold=.018
    scene.cycles.use_denoising=True
    scene.cycles.denoising_use_gpu=scene.cycles.device=="GPU"
    if scene.cycles.device=="GPU":
        try:
            scene.cycles.denoiser="OPTIX"
        except TypeError:
            pass
    scene.cycles.max_bounces=8
    scene.cycles.transmission_bounces=6
    scene.cycles.diffuse_bounces=3
    scene.cycles.glossy_bounces=3
    scene.render.use_persistent_data=True
    scene.render.resolution_x=size
    scene.render.resolution_y=round(size*9/16/2)*2
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform="Khronos PBR Neutral"
    scene.sync_mode="FRAME_DROP"


def main():
    global OUT, TIMELINE
    p=argparse.ArgumentParser()
    p.add_argument("--render",action="store_true")
    p.add_argument("--stills",action="store_true")
    p.add_argument("--proof",action="store_true",help="Render three short review clips")
    p.add_argument("--size",type=int,default=1920)
    p.add_argument("--samples",type=int,default=64)
    p.add_argument("--cache",type=Path,default=ROOT/"results/scene.npz")
    p.add_argument("--impact-water",type=Path,help="Manifest of world-space, per-frame Taichi free surfaces")
    p.add_argument("--output",type=Path,default=OUT)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    OUT=args.output.resolve()
    cache=np.load(args.cache,allow_pickle=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.edit.keyframe_new_interpolation_type="LINEAR"
    bpy.context.preferences.filepaths.save_version=0
    scene=bpy.context.scene
    scene.name="Naiwa Falls from the Sky"
    scene.render.fps=round(1/np.median(np.diff(cache["time"])))
    time=cache["time"]
    hits=np.flatnonzero((cache["belly_impulse"]>1e-4).any(axis=1)) if "belly_impulse" in cache else []
    hit=float(time[hits[0]]) if len(hits) else 5.2
    spacing=np.where((time[1:]>=hit-.19)&(time[1:]<=hit+.48),3,1)
    TIMELINE=np.r_[1,1+np.cumsum(spacing)]
    scene.frame_end=frame_of(-1)
    studio(scene,args.size,args.samples)
    frog(cache)
    water=pond(cache,args.cache)
    stage(cache)
    local_water=add_impact_surface(scene,cache,args.impact_water or args.cache.parent/'impact_water/manifest.json',water)
    entry_spray(cache,volume_surface=local_water)
    lift=load_skin_lift(args.cache,cache)
    solved_rotations="bunny_quat" in cache
    if not solved_rotations:
        from skin_binding import mesh_pitch
        pitch=mesh_pitch(cache)
    for i,radius in enumerate(cache["bunny_radius"]):
        bunny=scanned_bunny(float(radius),i)
        model=bunny.children[0]
        if solved_rotations:
            quats=np.array(cache["bunny_quat"][:,i],dtype=float,copy=True)
            quats/=np.maximum(np.linalg.norm(quats,axis=1,keepdims=True),1e-12)
            for f in range(1,len(quats)):
                if np.dot(quats[f-1],quats[f])<0: quats[f]*=-1
            rotations=np.array([np.asarray(Quaternion(q).to_matrix()) for q in quats])
            model.rotation_euler.z=0.
            bunny.rotation_mode="QUATERNION"
        else:
            rotations=np.array([np.asarray(Matrix.Rotation(float(a),3,"Y")) for a in pitch[:,i]])
        support_offset=band_binding(cache,bunny,i,rotations)
        for sample,position in enumerate(cache["bunny_pos"][:,i]):
            bunny.location=position
            bunny.keyframe_insert(data_path="location",frame=frame_of(sample))
            if "bunny_visible" in cache:
                scale=float(cache["bunny_visible"][sample,i])
                bunny.scale=(scale,scale,scale)
                bunny.keyframe_insert(data_path="scale",frame=frame_of(sample))
            if solved_rotations:
                bunny.rotation_quaternion=Quaternion(quats[sample])
                bunny.keyframe_insert(data_path="rotation_quaternion",frame=frame_of(sample))
            else:
                bunny.rotation_euler.y=pitch[sample,i]
                bunny.keyframe_insert(data_path="rotation_euler",frame=frame_of(sample))
            render_offset=support_offset[sample].copy()
            render_offset[2]+=lift[sample,i]
            model.location=rotations[sample].T@render_offset
            model.keyframe_insert(data_path="location",frame=frame_of(sample))
    leave,arrive=setup_cameras(scene,cache)
    linearize_keys()
    scene.frame_set(1)
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.region_3d.view_perspective="CAMERA"
            area.spaces.active.overlay.show_overlays=False
            area.spaces.active.shading.color_type="TEXTURE"
    OUT.mkdir(parents=True,exist_ok=True)
    scene.render.image_settings.media_type="VIDEO"
    scene.render.image_settings.file_format="FFMPEG"
    scene.render.ffmpeg.format="MPEG4"
    scene.render.ffmpeg.codec="H264"
    scene.render.ffmpeg.constant_rate_factor="HIGH"
    scene.render.ffmpeg.ffmpeg_preset="GOOD"
    scene.render.filepath="//Naiwa_Falls.mp4"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"Naiwa_Pond.blend"),compress=True)
    print("SCENE SAVED",scene.frame_end,scene.render.fps,flush=True)
    if args.stills:
        scene.render.image_settings.media_type="IMAGE"
        scene.render.image_settings.file_format="PNG"
        flight_midpoint=(leave+arrive)/2
        if cache["bunny_pos"].shape[1]:
            eligible=(time>=leave)&(time<arrive)
            if eligible.any():
                xs=cache["bunny_pos"][eligible,0,0]
                mid_x=(xs[0]+xs[-1])/2
                flight_midpoint=float(time[eligible][np.abs(xs-mid_x).argmin()])
        selected=[("ribbon",leave-.25),("flight",flight_midpoint),("arrival",.12),("entry",min(scene.get('local_water_3d_peak_s',.83),1.30)),('basin_entry',2.50),("approach",arrive-.125),("contact",arrive),("rebound",arrive+.25),("waves",arrive+.79),("pond_wave",min(arrive+2.20,float(time[-1]))),("finale",float(time[-1])-.25)]
        if 'bunny_water_contact_shot_s' in scene:
            selected.append(('rolloff',scene['bunny_water_contact_shot_s']-.14))
        for name,t in selected:
            scene.frame_set(frame_of(np.abs(time-t).argmin()))
            bpy.ops.render.render()
            bpy.data.images["Render Result"].save_render(str(OUT/(name+".png")),scene=scene)
    if args.proof or args.render:
        scene.render.image_settings.media_type="VIDEO"
        scene.render.image_settings.file_format="FFMPEG"
    if args.proof:
        for name,start,end in (("First_flight",leave-.42,arrive+.2),("Water_entry",.25,2.50),("Belly_impact",arrive-.44,arrive+.88)):
            scene.frame_start=frame_of(np.abs(time-start).argmin())
            scene.frame_end=frame_of(np.abs(time-end).argmin())
            scene.render.filepath=str(OUT/(name+".mp4"))
            bpy.ops.render.render(animation=True)
        scene.frame_start=1
        scene.frame_end=frame_of(-1)
    if args.render:
        scene.render.filepath=str(OUT/"Naiwa_Falls.mp4")
        bpy.ops.render.render(animation=True)


if __name__=="__main__":
    main()
