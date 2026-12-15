"""Render the tank-entry experiment from measured body and full-volume water caches.

Run in Blender 5.2 with --background -P render_entry.py. Use -- --draft for
two quick CPU layout frames using a planar water surface.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from build_film import rgb, surface

WATER_CACHE = HERE / "cache/water"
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


def tiled(name, color, alternate, mortar, axes, tile, seam):
    mat = surface(name, color, .33)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    pos = nodes.new("ShaderNodeNewGeometry")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(pos.outputs["Position"], sep.inputs[0])
    vector = nodes.new("ShaderNodeCombineXYZ")
    for i, axis in enumerate(axes):
        links.new(sep.outputs[axis], vector.inputs[i])
    brick = nodes.new("ShaderNodeTexBrick")
    links.new(vector.outputs[0], brick.inputs["Vector"])
    brick.inputs["Scale"].default_value = 1.
    brick.inputs["Mortar Size"].default_value = seam
    brick.inputs["Mortar Smooth"].default_value = .75
    brick.inputs["Brick Width"].default_value = tile
    brick.inputs["Row Height"].default_value = tile
    brick.inputs["Color1"].default_value = rgb(color)
    brick.inputs["Color2"].default_value = rgb(alternate)
    brick.inputs["Mortar"].default_value = rgb(mortar)
    brick.offset = 0.
    bsdf = nodes.get("Principled BSDF")
    links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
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


def tank():
    floor_tile = tiled("Pool • glazed celadon", "3A8382", "569792", "628C86", "XY", .30, .0035)
    long_tile = tiled("Pool • rear tile", "8ABEB1", "A5CEC0", "89AFA5", "XZ", .30, .0035)
    side_tile = tiled("Pool • end tile", "8ABEB1", "A5CEC0", "89AFA5", "YZ", .30, .0035)
    stone = surface("Pale mineral coping", "D2C5A9", .51)
    inset = surface("Depth marker • glaze", "345C58", .34)
    glass_mat = glass("Optical tank glass", "F7FFFD", 1.46, .014)
    bottom, top, thick = FLOOR-.035, .83, .085
    level = (bottom + top)/2
    box("Tank • ceramic bed", (0,0,FLOOR-.075),(2*SIZE_X+.23,2*SIZE_Y+.23,.15),floor_tile,.014)
    box("Tank • rear ceramic wall", (0,-SIZE_Y-thick/2,level),(2*SIZE_X+2*thick,thick,top-bottom),long_tile,.009)
    box("Tank • left ceramic wall", (-SIZE_X-thick/2,0,level),(thick,2*SIZE_Y,top-bottom),side_tile,.009)
    box("Tank • rear coping", (0,-SIZE_Y-thick/2,top+.018),(2*SIZE_X+.25,.16,.05),stone,.013)
    box("Tank • end coping", (-SIZE_X-thick/2,0,top+.018),(.16,2*SIZE_Y+.09,.05),stone,.013)
    # The two viewing faces have a lower freeboard; observed wall gauges in
    # the solver stay below +0.225 on all four faces during this experiment.
    window_top=.39
    box("Tank • front viewing pane", (0,SIZE_Y+.016,(bottom+window_top)/2),(2*SIZE_X+.065,.032,window_top-bottom),glass_mat,.002)
    box("Tank • right viewing pane", (SIZE_X+.016,-.006,(bottom+window_top)/2),(.032,2*SIZE_Y+.02,window_top-bottom),glass_mat,.002)
    # Marks fixed to the far wall make the moving waterline readable.
    for x in (-1.83,.84,1.97):
        for j in range(-10,7):
            box("Ceramic graduation", (x,-SIZE_Y+.002,j*.1),(.11 if j%5==0 else .05,.005,.009),inset)
    plinth = surface("Plinth • limestone", "BBAE94", .6)
    box("Plinth", (0,0,FLOOR-.23),(2*SIZE_X+.32,2*SIZE_Y+.32,.26),plinth,.035)
    ground = tiled("Studio • limestone pavers", "C6B89A","BCAC8E","A2947A","XY",1.4,.005)
    box("Studio floor", (0,0,FLOOR-.43),(1500,1500,.12),ground)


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


def wetted_sides(verts,faces,mat):
    """Continue the sampled wall waterline down to the optical tank bottom."""
    boundary=[]
    for axis,limit in ((0,SIZE_X),(1,SIZE_Y)):
        for sign in (-1,1):
            on=np.abs(verts[:,axis]-sign*limit)<.006
            wall_faces=faces[np.count_nonzero(on[faces],axis=1)>=2]
            candidates=[]
            for corner in range(3):
                edge=wall_faces[:,[corner,(corner+1)%3]]
                edge=edge[on[edge].all(axis=1)]
                if len(edge):
                    candidates.append(edge)
            if candidates:
                pairs,counts=np.unique(np.sort(np.concatenate(candidates),axis=1),axis=0,return_counts=True)
                edge=pairs[counts==1]
                points=verts[edge]
                low=points.copy()
                low[:,:,2]=FLOOR-.015
                quads=np.stack((points[:,0],points[:,1],low[:,1],low[:,0]),axis=1)
                norm=np.cross(quads[:,1]-quads[:,0],quads[:,3]-quads[:,0])[:,axis]*sign
                quads[norm<0]=quads[norm<0,::-1]
                boundary.append(quads)
    if not boundary:
        raise ValueError("Cannot close the water volume: no perimeter edges on simulated walls")
    quads=np.concatenate(boundary)
    indices=4*np.arange(len(quads),dtype=np.int32)[:,None,None]+np.array([[0,1,2],[0,2,3]])
    return triangles("Liquid • wetted walls",quads.reshape(-1,3),indices.reshape(-1,3),mat)


def water_geometry(filename,material,template):
    with np.load(filename,allow_pickle=False) as src:
        points,faces=src["vertices"],src["faces"]
        top=triangles("Free surface",points,faces,material)
        sides=wetted_sides(points,faces,material)
        drops=droplets(template,src["drops"],src["radii"],material)
    return top,sides,drops


def stamp(flags, body, manifest):
    h=hashlib.sha256()
    for f in (Path(__file__),body,manifest):
        h.update(f.read_bytes())
    h.update(str((flags.width,flags.samples)).encode())
    return h.hexdigest()


def assemble(frames, output, width):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.resolution_x=width
    scene.render.resolution_y=round(width*9/32)*2
    scene.render.resolution_percentage=100
    scene.render.fps=FPS
    scene.frame_end=len(frames)
    scene.view_settings.view_transform="Standard"
    scene.view_settings.look="None"
    scene.render.dither_intensity=0.
    seq=scene.sequence_editor_create()
    strip=seq.strips.new_image("Cycles frames",str(frames[0]),channel=1,frame_start=1)
    for f in frames[1:]:
        strip.elements.append(f.name)
    strip.frame_final_duration=len(frames)
    scene.render.use_sequencer=True
    scene.render.image_settings.media_type="VIDEO"
    scene.render.image_settings.file_format="FFMPEG"
    scene.render.ffmpeg.format="MPEG4"
    scene.render.ffmpeg.codec="H264"
    scene.render.ffmpeg.constant_rate_factor="HIGH"
    scene.render.ffmpeg.ffmpeg_preset="GOOD"
    tmp=output.with_name(output.stem+"-encoding.mp4")
    scene.render.filepath=str(tmp)
    bpy.ops.render.render(animation=True)
    check=bpy.data.scenes.new("Decoder check")
    clip=check.sequence_editor_create().strips.new_movie("Entry preview",str(tmp),channel=1,frame_start=1)
    media=clip.elements[0]
    if (clip.frame_duration, round(clip.fps), media.orig_width, media.orig_height) != (len(frames),FPS,width,round(width*9/32)*2):
        raise RuntimeError("Encoded video failed the resolution/fps/frame-count check")
    bpy.data.scenes.remove(check)
    tmp.replace(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft",action="store_true")
    parser.add_argument("--width",type=int,default=1280)
    parser.add_argument("--samples",type=int,default=26)
    parser.add_argument("--body",type=Path,default=WATER_CACHE/"body_coupled.npz")
    parser.add_argument("--view-frames",type=int,nargs="+",help="Render selected full-quality frame indices only")
    parser.add_argument("--layout-water",action="store_true",help="Inspect extracted fluid meshes before the final manifest exists (CPU)")
    flags=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    work=HERE/".render_work"
    work.mkdir(parents=True,exist_ok=True)
    body_src=flags.body
    if flags.draft:
        flags.width,flags.samples=640,4
        indices=(0,24)
        folder=work/"layout"
    else:
        meta=WATER_CACHE/"manifest.json"
        with np.load(body_src,allow_pickle=False) as archive:
            bt=archive["time"].copy()
            pp=archive["position"].copy()
            qq=archive["quaternion"].copy()
        count=round(float(bt[-1])*FPS)
        if flags.layout_water:
            folder=work/"real-layout"
            flags.width,flags.samples=640,5
        else:
            folder=work/stamp(flags,body_src,meta)[:14]
            records=json.loads(meta.read_text(encoding="utf8"))["frames"]
        indices=flags.view_frames or range(count)
    folder.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    render_settings(scene,flags.width,flags.samples,flags.draft or flags.layout_water)
    lighting(scene)
    tank()
    actor_root=actor()
    water=glass("Water • dielectric", "F3FCFD",1.333,.027)
    template=drop_geometry()
    wide=camera("Fall",(4.65,8.8,4.80),(.07,0.,1.31),34)
    close=camera("Entry",(2.95,5.12,3.95),(.17,.02,.21),45)
    old_geo=[]
    if flags.draft:
        old_geo=[box("Test surface",(0,0,FLOOR/2),(SIZE_X*2,SIZE_Y*2,-FLOOR),water)]
    for index in indices:
        dest=folder/f"frame_{index:04d}.png"
        if not (flags.draft or flags.layout_water) and dest.is_file():
            with dest.open("rb") as check:
                check.seek(-12,2)
                if check.read()==bytes.fromhex("0000000049454e44ae426082"):
                    continue
        t=index/FPS
        scene.camera=wide if t < .65 else close
        scene.frame_set(index+1)
        if flags.draft:
            actor_root.location=(.40,0.,2.82 if index==0 else .08)
            actor_root.rotation_quaternion=Quaternion((0,1,0),math.radians(53 if index==0 else 25))
        else:
            nearest=int(np.argmin(np.abs(bt-t)))
            if abs(bt[nearest]-t)>.51/FPS:
                raise ValueError("Missing body pose for frame "+str(index))
            actor_root.location=pp[nearest]
            actor_root.rotation_quaternion=qq[nearest]
            for obj in old_geo:
                erase(obj)
            if flags.layout_water:
                src=WATER_CACHE/".pre_mesh"/f"M{index:04}.npz"
            else:
                src=WATER_CACHE/records[index]["file"]
            old_geo=water_geometry(src,water,template)
        scene.render.filepath=str(dest)
        bpy.ops.render.render(write_still=True)
        print("FRAME",index,dest,flush=True)
    if not flags.draft and not flags.view_frames:
        paths=[folder/f"frame_{i:04}.png" for i in range(count)]
        out=HERE/"tank_entry.mp4"
        current=(HERE/"entry_render.json")
        for name,index in (("entry-impact",round(.95*FPS)),("entry-afloat",round(2.8*FPS))):
            shutil.copyfile(paths[min(index,count-1)],HERE/f"{name}.png")
        assemble(paths,out,flags.width)
        current.write_text(json.dumps({"file":out.name,"frames":count,"fps":FPS,"width":flags.width,
            "height":round(flags.width*9/32)*2,"seconds":count/FPS,"samples":flags.samples,
            "frame_source":folder.name,"body_cache":body_src.name,"water_cache":str(WATER_CACHE.relative_to(HERE)),
            "device":"OptiX","size_bytes":out.stat().st_size},indent=2),encoding="utf8")
        print("WROTE",out,flush=True)


if __name__=="__main__":
    main()
