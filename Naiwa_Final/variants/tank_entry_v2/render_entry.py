"""Render the revised tank optics and tracked free droplets from the cached solve."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import bmesh
import bpy
import numpy as np


HERE=Path(__file__).resolve().parent
FIRST=HERE.parent/"tank_entry"
OLD_CACHE=FIRST/"cache/water"
NEW_CACHE=HERE/"cache/water"
spec=importlib.util.spec_from_file_location("original_tank_render", FIRST/"render_entry.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def remove_inner_face(obj, axis):
    mesh=obj.data
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    bm=bmesh.new()
    bm.from_mesh(mesh)
    inside=[f for f in bm.faces if f.normal[axis]<-.99]
    if len(inside)!=1:
        raise ValueError(f"Cannot identify the interior of {obj.name}")
    bmesh.ops.delete(bm,geom=inside,context="FACES_ONLY")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def optical_media():
    for name,axis in (("Tank • front viewing pane",1),("Tank • right viewing pane",0)):
        remove_inner_face(bpy.data.objects[name],axis)
    pane=bpy.data.materials["Optical tank glass"]
    wet=base.glass("Glass in contact with water", "FAFEFF",1.46/1.333,.012)
    return wet,pane


def wall_profile(vertices,faces,axis,limit,along,incident):
    # The isosurface can have several boundary segments at one coordinate
    # when a splash folds back. Only the bulk liquid meets the viewing pane.
    on=np.abs(vertices[:,axis]-limit)<.006
    fs=faces[np.count_nonzero(on[faces],axis=1)>=2]
    sides=np.concatenate((fs[:,[0,1]],fs[:,[1,2]],fs[:,[2,0]]))
    sides=sides[on[sides].all(axis=1)]
    pairs,counts=np.unique(np.sort(sides,axis=1),axis=0,return_counts=True)
    edges=vertices[pairs[counts==1]]
    samples=[[] for _ in along]
    for a,b in edges:
        lo,hi=a[1-axis],b[1-axis]
        if abs(hi-lo)<1.e-8:
            continue
        low,high=sorted((lo,hi))
        beg=along.searchsorted(low-.00005)
        end=along.searchsorted(high+.00005,side="right")
        for i in range(beg,min(end,len(along))):
            u=np.clip((along[i]-lo)/(hi-lo),0,1)
            samples[i].append(float(a[2]+u*(b[2]-a[2])))
    z=np.array([min(candidates,key=lambda q:abs(q-reference)) if candidates else np.nan
               for candidates,reference in zip(samples,incident)])
    covered=np.isfinite(z)
    if np.count_nonzero(covered)<.80*len(z):
        raise ValueError(f"Perimeter misses the moving waterline along axis {axis}")
    z[~covered]=np.interp(along[~covered],along[covered],z[covered])
    return z


def panel_interiors(points,faces,axes,gauges,materials):
    """Exactly one inner pane face at every elevation; normals point into the tank."""
    bottom,top=base.FLOOR-.035,.39
    wet,dry=materials
    result=[]
    for axis,limit,span in ((0,base.SIZE_X,base.SIZE_Y),(1,base.SIZE_Y,base.SIZE_X)):
        along=np.linspace(-span,span,1+round(2*span/.015))
        measured=gauges[-1,:] if axis==0 else gauges[:,-1]
        incident=np.interp(along,axes[1-axis],measured)
        level=np.clip(wall_profile(points,faces,axis,limit,along,incident),bottom,top)
        for label,mat,lo,hi in (("wet",wet,bottom,level),("dry",dry,level,top)):
            verts=np.empty((len(along),2,3),dtype=np.float32)
            verts[:,:,axis]=limit
            verts[:,:,1-axis]=along[:,None]
            verts[:,0,2]=lo
            verts[:,1,2]=hi
            # Paired columns share the same edge with the adjacent column.
            pattern=np.array(((0,2,3),(0,3,1)))
            if axis==0:
                pattern=pattern[:,[0,2,1]]
            tri=pattern[None,:,:]+(2*np.arange(len(along)-1))[:,None,None]
            result.append(base.triangles(f"Viewing pane {axis} {label}",verts.reshape(-1,3),tri.reshape(-1,3),mat))
    return result


def tracked_drops(template,cache,material):
    points,r=cache["drops"],cache["radii"]
    if not len(points):
        return None
    if "drop_axis" not in cache:
        return base.droplets(template,points,r,material)
    v,f=template
    axes=np.asarray(cache["drop_axis"],dtype=np.float32)
    axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1e-6)
    aspect=np.asarray(cache["drop_aspect"],dtype=np.float32)
    long=r*aspect**(2/3)
    short=r*aspect**(-1/3)
    stretch=(v@axes.T).T[:,:,None]*axes[:,None,:]
    coords=points[:,None,:]+short[:,None,None]*v+(long-short)[:,None,None]*stretch
    triangles=f[None,:,:]+(len(v)*np.arange(len(points),dtype=np.int32))[:,None,None]
    return base.triangles("Detached droplets",coords.reshape(-1,3),triangles.reshape(-1,3),material)


def configure_final(scene):
    scene.cycles.seed=0
    scene.cycles.use_animated_seed=False
    scene.cycles.adaptive_min_samples=10
    scene.cycles.sample_clamp_indirect=3.
    scene.cycles.caustics_reflective=False
    scene.cycles.caustics_refractive=False
    # Soft skylight already supplies the specular pattern. The small direct
    # sun disc otherwise turns moving surface normals into isolated white flashes.
    sun=bpy.data.objects["Sun through studio"]
    sun.visible_glossy=False
    sun.visible_transmission=False


def motion(scene,t,wide,close,continuous):
    if not continuous:
        scene.camera=wide if t<.65 else close
        return
    # Hold the wide framing through the first third of a second. The
    # original full mesh then remains inside frame throughout the continuous
    # dolly, which settles by the peak water crown.
    if not hasattr(motion,"moving"):
        motion.moving=base.camera("Continuous fall",wide.location,(.07,0,1.31),34)
    u=min(1.,max(0.,(t-.34)/(.96-.34)))
    u=u*u*u*(10-15*u+6*u*u)
    scene.camera=motion.moving
    scene.camera.location=wide.location.lerp(close.location,u)
    target=(1-u)*np.array([.07,0.,1.31])+u*np.array([.17,.02,.21])
    scene.camera.data.lens=(1-u)*34+u*45
    base.aim(scene.camera,target)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=NEW_CACHE)
    p.add_argument("--mode",choices=("interface","final"),default="final")
    p.add_argument("--frames",type=int,nargs="+")
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--samples",type=int,default=32)
    p.add_argument("--work-label",help="Override the cache folder name for a controlled trial")
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    cache=args.cache.resolve()
    manifest=cache/"manifest.json"
    archive=json.loads(manifest.read_text(encoding="utf8"))
    geometry=archive["frames"]
    with np.load(OLD_CACHE/"body_coupled.npz",allow_pickle=False) as pose:
        time,pos,q=pose["time"],pose["position"],pose["quaternion"]
    with np.load(OLD_CACHE/"water_gauges.npz",allow_pickle=False) as measurement:
        grid=(measurement["x"],measurement["y"])
        levels=measurement["height"]
    count=round(time[-1]*base.FPS)
    settings=(args.mode,args.width,args.samples)
    signature=hashlib.sha256(manifest.read_bytes()+Path(__file__).read_bytes()+str(settings).encode()).hexdigest()
    folder=HERE/".render_work"/(args.work_label or signature[:15])
    folder.mkdir(exist_ok=True,parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    base.render_settings(s,args.width,args.samples,False)
    base.lighting(s)
    base.tank()
    interface=optical_media()
    body=base.actor()
    water=base.glass("Water", "F3FCFD",1.333,.075 if args.mode=="final" else .027)
    drop_mat=base.glass("Detached water surface","F3FCFD",1.333,.04) if args.mode=="final" else water
    template=base.drop_geometry()
    wide=base.camera("Wide",(4.65,8.8,4.80),(.07,0.,1.31),34)
    close=base.camera("Entry",(2.95,5.12,3.95),(.17,.02,.21),45)
    if args.mode=="final":
        configure_final(s)
    previous=[]
    for i in args.frames or range(count):
        dest=folder/f"frame_{i:04d}.png"
        if dest.is_file():
            with dest.open("rb") as existing:
                existing.seek(-12,2)
                if existing.read()==bytes.fromhex("0000000049454e44ae426082"):
                    continue
        s.frame_set(i+1)
        motion(s,i/base.FPS,wide,close,args.mode=="final")
        body.location=pos[i]
        body.rotation_quaternion=q[i]
        for obj in previous:
            base.erase(obj)
        with np.load(cache/geometry[i]["file"],allow_pickle=False) as data:
            verts,faces=data["vertices"],data["faces"]
            previous=[base.triangles("Free surface",verts,faces,water),
                      tracked_drops(template,data,drop_mat)]
            previous.extend(panel_interiors(verts,faces,grid,levels[i],interface))
        s.render.filepath=str(dest)
        bpy.ops.render.render(write_still=True)
        print("FRAME",i,dest,flush=True)
    if not args.frames:
        paths=[folder/f"frame_{i:04d}.png" for i in range(count)]
        out=HERE/"tank_entry_v2.mp4"
        base.assemble(paths,out,args.width)
        shutil.copyfile(paths[23],HERE/"entry-impact.png")
        shutil.copyfile(paths[71],HERE/"entry-return.png")
        (HERE/"entry_render.json").write_text(json.dumps(dict(file=out.name,
            frames=count,fps=base.FPS,width=args.width,height=round(args.width*9/32)*2,
            seconds=count/base.FPS,frame_source=folder.name,samples=args.samples,
            optics="one glass/water interface; fixed ceramic wall",size_bytes=out.stat().st_size),indent=2),encoding="utf8")


if __name__=="__main__":
    run()
