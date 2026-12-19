"""Blender scene, character, lighting and mesh primitives for the glass tank."""
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from build_film import rgb, surface

SIZE_X, SIZE_Y, FLOOR = 2.700, 2.070, -1.350
FPS = 24


def glass(name, tint, ior, roughness):
    mat = surface(name, tint, roughness)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    # Approximate unbent shadow transmittance for this short preview. With
    # low sample budgets, forward-caustic paths otherwise black out the
    # submerged tile and erase the contrast behind separated droplets.
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    path=nodes.new("ShaderNodeLightPath")
    transmitted=nodes.new("ShaderNodeBsdfTransparent")
    transmitted.inputs["Color"].default_value=(.70,.85,.88,1.) if ior<1.4 else (.94,.96,.96,1.)
    mix=nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Shadow Ray"],mix.inputs[0])
    links.new(bsdf.outputs[0],mix.inputs[1])
    links.new(transmitted.outputs[0],mix.inputs[2])
    links.new(mix.outputs[0],nodes.get("Material Output").inputs["Surface"])
    return mat

def box(name, position, size, material, bevel=.0):
    bpy.ops.mesh.primitive_cube_add(size=1., location=position)
    obj = bpy.context.object
    obj.name = name
    obj.data.transform(Matrix.Diagonal((*size, 1.)))
    obj.data.materials.append(material)
    if bevel:
        mod = obj.modifiers.new("Edge radius", "BEVEL")
        mod.width, mod.segments = bevel, 3
        obj.modifiers.new("Corner normals", "WEIGHTED_NORMAL")
    return obj

def actor():
    path = PROJECT / "assets/naiwa/Naiwa.obj"
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    parts = list(bpy.context.selected_objects)
    parent = bpy.data.objects.new("Naiwa • buoyant body",None)
    bpy.context.collection.objects.link(parent)
    transform = Matrix.Translation((0.,-1.585,0.)) @ Matrix.Rotation(-math.pi/2,4,"X")
    for part in parts:
        part.data.transform(transform @ part.matrix_world)
        part.matrix_world = Matrix.Identity(4)
        part.parent = parent
    if not any(p.name=="Belly" for p in parts):
        raise ValueError("Missing separately grouped belly in original mesh")
    parent.rotation_mode = "QUATERNION"
    return parent


def aim(obj, target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()


def camera(name, pos, target, lens):
    data = bpy.data.cameras.new(name)
    obj = bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location, data.lens = pos, lens
    data.clip_end=1200.
    aim(obj,target)
    return obj


def area(name, pos, target, power, w, h, swatch):
    data = bpy.data.lights.new(name, "AREA")
    obj = bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = pos
    aim(obj,target)
    data.shape, data.size, data.size_y = "RECTANGLE", w, h
    data.energy = power
    data.color = rgb(swatch)[:3]
    data.specular_factor=.025
    obj.visible_glossy=False
    obj.visible_transmission=False


def lighting(scene):
    world = bpy.data.worlds.new("North-light studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    # A soft bank of skylights provides continuous gradients on the water
    # even when a rippled reflection is seen at a grazing angle.
    width,height=768,384
    u=(np.arange(width)+.5)/width*2*math.pi
    v=(np.arange(height)+.5)/height*math.pi-math.pi/2
    phi,lat=np.meshgrid(u,v)
    directions=np.stack((np.cos(lat)*np.cos(phi),np.cos(lat)*np.sin(phi),np.sin(lat)),axis=-1)
    sky=np.clip(.5+directions[:,:,2,None],0.,1.)
    radiance=np.array([.075,.085,.090])+sky*np.array([.35,.43,.50])
    for center,across,spread,power in (
        ((-.29,-.81,.51),.22,.65,(4.7,4.6,4.36)),
        ((.82,-.41,.39),.11,.45,(1.35,1.65,1.75)),
        ((.05,.76,.65),.22,.45,(1.15,1.28,1.4)),
    ):
        center=np.array(center); center=center/np.linalg.norm(center)
        tangent=np.cross([0.,0.,1.],center)
        tangent/=np.linalg.norm(tangent)
        across_axis=np.cross(center,tangent)
        axial=directions@center
        streak=np.exp(-.5*((directions@tangent/across)**2+(directions@across_axis/spread)**2))
        radiance+=(streak*np.clip(axial,0.,1.)**4)[:,:,None]*np.array(power)
    env_image=bpy.data.images.new("Soft skylight gradients",width,height,float_buffer=True)
    env_image.colorspace_settings.name="Non-Color"
    rgba=np.concatenate((radiance,np.ones((height,width,1))),axis=-1)
    env_image.pixels.foreach_set(np.ascontiguousarray(rgba,dtype=np.float32).ravel())
    env_image.update()
    env=world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image=env_image
    world.node_tree.links.new(env.outputs["Color"],bg.inputs["Color"])
    bg.inputs["Strength"].default_value=.72
    area("Window • west",(-4.3,1.1,7.5),(0,0,0),660,3.7,3.2,"FFF1DA")
    area("Cool fill",(3.1,4.8,5.3),(0,0,.3),320,4.1,4.0,"D6ECFF")
    area("Rear window • reflection",(-2.8,-3.8,4.9),(0,.0,.05),390,.72,3.25,"F7FCFF")
    area("Rear mullion • reflection",(-1.60,-4.65,5.05),(.25,.0,.05),245,.37,2.9,"F4FAFF")
    data = bpy.data.lights.new("Sun through studio", "SUN")
    obj = bpy.data.objects.new("Sun through studio", data)
    scene.collection.objects.link(obj)
    obj.location = (-4.,-2.,7.)
    aim(obj,(0,0,0))
    data.energy, data.angle, data.color = 1.05, math.radians(7.0), rgb("FFF1DC")[:3]


def render_settings(scene, width, samples, cpu):
    scene.render.engine = "CYCLES"
    if not cpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        gpu = [d.name for d in prefs.devices if d.use]
        if not gpu:
            raise RuntimeError("OptiX rendering requested but no compatible GPU found")
        print("RENDER DEVICE:",gpu,flush=True)
    scene.cycles.device = "CPU" if cpu else "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .035
    scene.cycles.adaptive_min_samples = min(6,samples)
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = not cpu
    if not cpu:
        scene.cycles.denoiser="OPTIX"
    scene.cycles.max_bounces=8
    scene.cycles.transmission_bounces=7
    scene.cycles.glossy_bounces=4
    scene.cycles.diffuse_bounces=2
    scene.render.resolution_x=width
    scene.render.resolution_y=round(width*9/32)*2
    scene.render.resolution_percentage=100
    scene.render.fps=FPS
    scene.render.use_persistent_data=True
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGB"
    scene.render.image_settings.compression=25
    scene.render.threads_mode="FIXED"
    scene.render.threads=5
    scene.view_settings.view_transform="Khronos PBR Neutral"


def triangles(name, points, faces, material):
    mesh = bpy.data.meshes.new(name)
    points=np.ascontiguousarray(points,dtype=np.float32)
    faces=np.ascontiguousarray(faces,dtype=np.int32)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co",points.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index",faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start",np.arange(0, faces.size, 3,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    mesh.materials.append(material)
    mesh.update(calc_edges=True)
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def drop_geometry():
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2)
    template=bpy.context.object
    verts=np.array([list(v.co) for v in template.data.vertices],np.float32)
    faces=np.array([tuple(f.vertices) for f in template.data.polygons],np.int32)
    erase(template)
    return verts,faces


def droplets(template, positions, r, mat):
    v,f=template
    if not len(positions):
        return None
    coords=(np.asarray(positions)[:,None,:]+np.asarray(r).reshape(-1,1,1)*v).reshape(-1,3)
    triangles_index=(f[None,:,:]+(len(v)*np.arange(len(positions),dtype=np.int32))[:,None,None]).reshape(-1,3)
    return triangles("Separated fluid droplets",coords,triangles_index,mat)


def erase(obj):
    if obj:
        mesh=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        if mesh.users==0:
            bpy.data.meshes.remove(mesh)
