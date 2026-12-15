"""Render the deep submersion experiment through an optically continuous tank window."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import bpy
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from entry_camera import HALF_X, HALF_Y, TOP_WINDOW, camera_pose, verify_framing

old_path=HERE.parent/"tank_entry_v2/render_entry.py"
spec=importlib.util.spec_from_file_location("tank_optics_v2",old_path)
stable=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stable)
base=stable.base
from tank_bounds import BOTTOM, RIM_HEIGHT, GLASS_THICKNESS, BOTTOM_GLASS_THICKNESS, GALLERY_FLOOR


def quads_as_mesh(name,quads,material):
    quad=np.asarray(quads,dtype=np.float32)
    faces=4*np.arange(len(quad))[:,None,None]+np.array(((0,1,2),(0,2,3)))
    return base.triangles(name,quad.reshape(-1,3),faces.reshape(-1,3),material)


def tank(floor, back_top=RIM_HEIGHT):
    if abs(back_top-RIM_HEIGHT)>1e-6:
        raise ValueError("The glass rim and the fluid solver must have the same height")
    # This continuous studio sweep lies well outside the clear tank. The
    # horizontal section receives the transmitted shadow below the base.
    backdrop=base.surface("Seamless studio sweep", "B9C3C6",.76)
    ground=GALLERY_FLOOR
    theta=np.linspace(0,np.pi/2,41)
    profile=[(35.,ground),(-6.,ground)]
    profile.extend(zip(-6.-4*np.sin(theta[1:]),ground+4*(1.-np.cos(theta[1:]))))
    profile.append((-10.,30.))
    points=np.array([(x,y,z) for x,z in profile for y in (-42.,42.)])
    faces=(2*np.arange(len(profile)-1)[:,None,None]+np.array(((0,1,3),(0,3,2)))).reshape(-1,3)
    base.triangles("Matte studio cyclorama outside the glass",points,faces,backdrop)

    pane=base.glass("Clear tank glass to air","FFFFFF",1.46,.004)
    inner=np.array([[-HALF_X,-HALF_Y],[HALF_X,-HALF_Y],[HALF_X,HALF_Y],[-HALF_X,HALF_Y]])
    outer=inner+np.sign(inner)*GLASS_THICKNESS
    lower=floor-BOTTOM_GLASS_THICKNESS
    def ring(c,h):
        return (*c,h)
    quads=[]
    for i in range(4):
        j=(i+1)%4
        a,b=outer[i],outer[j]; c,d=inner[i],inner[j]
        h=RIM_HEIGHT
        quads.extend([[ring(a,lower),ring(b,lower),ring(b,h),ring(a,h)],
                      [ring(c,h),ring(a,h),ring(b,h),ring(d,h)]])
    # A bonded glass foot at each corner supports the base. The underside
    # is partitioned around each bond, so it has no fictitious glass-air
    # face over the foot. The remaining 99% of the base is visible from below.
    width=.15
    bx0,by0=outer[0]; bx1,by1=outer[2]
    xs=[bx0,bx0+width,bx1-width,bx1]
    ys=[by0,by0+width,by1-width,by1]
    for i in range(3):
        for j in range(3):
            foot=np.array([[xs[i],ys[j]],[xs[i+1],ys[j]],
                           [xs[i+1],ys[j+1]],[xs[i],ys[j+1]]])
            if i!=1 and j!=1:
                center=foot.mean(axis=0)
                sole=center+(foot-center)*.88
                for a in range(4):
                    b=(a+1)%4
                    quads.append([ring(sole[a],ground),ring(sole[b],ground),
                                  ring(foot[b],lower),ring(foot[a],lower)])
                # At the support contact the solid studio surface terminates
                # light paths; do not duplicate the studio's contact plane.
            else:
                quads.append([ring(c,lower) for c in foot[::-1]])
    quads_as_mesh("Bonded clear vessel, underside and four glass feet",quads,pane)
    return pane


def absorption(mat,strength):
    nodes,links=mat.node_tree.nodes,mat.node_tree.links
    volume=nodes.new("ShaderNodeVolumeAbsorption")
    # Red attenuates fastest; a submerged golden mesh remains visible through
    # the observation glass, with a tint dependent on the actual ray path.
    volume.inputs["Color"].default_value=(.40,.83,.93,1.)
    volume.inputs["Density"].default_value=strength
    links.new(volume.outputs[0],nodes.get("Material Output").inputs["Volume"])


def wall_strip(axis,coord,along,lo,hi,outward):
    points=np.zeros((len(along),2,3),dtype=np.float32)
    points[:,:,axis]=coord
    points[:,:,1-axis]=along[:,None]
    points[:,0,2]=lo; points[:,1,2]=hi
    tri=np.array(((0,2,3),(0,3,1)))
    if (axis==0 and outward<0) or (axis==1 and outward>0):
        tri=tri[:,[0,2,1]]
    faces=(2*np.arange(len(along)-1)[:,None,None]+tri).reshape(-1,3)
    return points.reshape(-1,3),faces


def make_water(data,axes,gauges,materials,floor,flat=False):
    verts=np.asarray(data["vertices"]); faces=np.asarray(data["faces"])
    top_mat,wet_mat,pane,drop_mat=materials
    pieces=[(verts,faces,0)]
    dry=[]
    for axis,half,span in ((0,HALF_X,HALF_Y),(1,HALF_Y,HALF_X)):
        along=np.linspace(-span,span,1+round(2*span/.015))
        for sign in (-1,1):
            edge=gauges[-1,:] if axis==0 and sign==1 else (gauges[0,:] if axis==0 else
                 (gauges[:,-1] if sign==1 else gauges[:,0]))
            measured=np.interp(along,axes[1-axis],edge)
            level=np.zeros_like(along) if flat else stable.wall_profile(verts,faces,axis,sign*half,along,measured)
            crest=RIM_HEIGHT
            # Beyond the real rim there is no glass to share with the
            # liquid. Airborne fluid is still shown from its physical mesh
            # or droplet trajectory.
            level=np.minimum(level,crest)
            coord=sign*half
            vs,fs=wall_strip(axis,coord,along,floor,level,sign)
            pieces.append((vs,fs,1))
            vs,fs=wall_strip(axis,coord,along,level,crest,-sign)
            dry.append(base.triangles("Glass with air behind",vs,fs,pane))
    bottom=np.array([[-HALF_X,-HALF_Y,floor],[-HALF_X,HALF_Y,floor],
                     [HALF_X,HALF_Y,floor],[HALF_X,-HALF_Y,floor]])
    pieces.append((bottom,np.array(((0,1,2),(0,2,3))),1))
    ix=0; tris=[]; mids=[]
    for vertices,triangle,material in pieces:
        tris.append(triangle+ix); ix+=len(vertices)
        mids.append(np.full(len(triangle),material,np.int32))
    liquid=base.triangles("Water • free surface and optical volume",np.concatenate([a[0] for a in pieces]),
                          np.concatenate(tris),top_mat)
    liquid.data.materials.append(wet_mat)
    liquid.data.polygons.foreach_set("material_index",np.concatenate(mids))
    liquid.data.update()
    return [liquid,*dry]


def water_materials(pane):
    water=base.glass("Water to air","FFFFFF",1.333,.035)
    wet=base.glass("Water seen from glass","FFFFFF",1.333/1.46,.006)
    drops=base.glass("Separated droplets","FFFFFF",1.333,.028)
    # Place spectral attenuation in bulk water. A repeat tint at each
    # submerged interface would make a folded white sheet unnaturally blue.
    for mat in (water,wet,drops):
        transparent=next(n for n in mat.node_tree.nodes if n.type=="BSDF_TRANSPARENT")
        transparent.inputs["Color"].default_value=(.98,.99,.995,1.)
    for mat in (water,wet):
        absorption(mat,.115)
    return water,wet,pane,drops


def flat_surface():
    x=np.linspace(-HALF_X,HALF_X,121); y=np.linspace(-HALF_Y,HALF_Y,93)
    xx,yy=np.meshgrid(x,y); xyz=np.stack((xx,yy,np.zeros_like(xx)),axis=-1).reshape(-1,3)
    ids=np.arange(xx.size).reshape(xx.shape)[:-1,:-1]
    fa=np.concatenate((np.stack((ids,ids+1,ids+len(x)+1),axis=-1).reshape(-1,3),
                       np.stack((ids,ids+len(x)+1,ids+len(x)),axis=-1).reshape(-1,3)))
    return {"vertices":xyz,"faces":fa},(x,y),np.zeros((len(x),len(y)))


def initial_wet_time(data):
    wet=np.flatnonzero(data["immersed_volume"]>1e-5)
    return float(data["time"][wet[0]]) if len(wet) else .74


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=HERE/"cache/water_low")
    ap.add_argument("--physics-index",type=Path,
                    help="For selected frames only, use the completed solver index while final surface files are being exported")
    ap.add_argument("--layout-pose",type=Path,help="CPU only: choose sample framing on flat water")
    ap.add_argument("--preview-physics",type=Path,help="Pose and gauges used by a partially reconstructed CPU preview")
    ap.add_argument("--layout-raw",type=Path,help="CPU only: preview physical frames before surface finishing")
    ap.add_argument("--frames",type=int,nargs="+")
    ap.add_argument("--width",type=int,default=1280)
    ap.add_argument("--samples",type=int,default=34)
    ap.add_argument("--angle",choices=("film","legs","splash","vessel"),default="film")
    ap.add_argument("--work-label")
    args=ap.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    if args.physics_index and not args.frames:
        raise ValueError("A complete movie requires the final reconstructed manifest")
    layout=args.layout_pose is not None or args.layout_raw is not None
    index_dir=args.physics_index or args.cache
    meta={} if layout else json.loads((index_dir/"manifest.json").read_text(encoding="utf8"))
    floor=float(meta.get("bottom",BOTTOM))
    pose_path=args.layout_pose or ((args.preview_physics or args.layout_raw or index_dir)/"body_coupled.npz")
    data=np.load(pose_path,allow_pickle=False)
    times=data["time"]; pos=data["position"]; qs=data["quaternion"]
    wet_time=initial_wet_time(data)
    count=round((times[-1]-times[0])*base.FPS)
    if len(times)!=count+1:
        raise ValueError("A pose for each 24fps sample is required")
    if args.layout_pose:
        if not args.frames:
            raise ValueError("Choose the desired CPU layout frames")
        static,axes,empty_gauges=flat_surface()
    else:
        with np.load((args.preview_physics or args.layout_raw or index_dir)/"water_gauges.npz",allow_pickle=False) as gauge:
            axes=(gauge["x"],gauge["y"])
            gauges=gauge["height"]
    if args.work_label:
        label=args.work_label
    else:
        h=hashlib.sha256()
        for p in (Path(__file__),HERE/"entry_camera.py",pose_path if layout else index_dir/"manifest.json"):
            h.update(p.read_bytes())
        h.update(str((args.width,args.samples,args.angle)).encode())
        label=h.hexdigest()[:15]
    folder=HERE/".render_work"/label
    folder.mkdir(exist_ok=True,parents=True)
    common=hashlib.sha256()
    for path in (Path(__file__),HERE/"entry_camera.py",HERE/"tank_bounds.py",old_path,
                 Path(base.__file__),pose_path):
        common.update(path.read_bytes())
    if not args.layout_pose:
        common.update(((args.preview_physics or args.layout_raw or index_dir)/"water_gauges.npz").read_bytes())
    common.update(str((args.width,args.samples,args.angle,layout)).encode())
    stamp_path=folder/"render-inputs.json"
    stamps=json.loads(stamp_path.read_text(encoding="utf8")) if stamp_path.exists() else {}
    if not layout and not args.frames:
        bounds=verify_framing(times,pos,qs,pos[0,2],wet_time)
        if min(bounds["projected_image_uv_min"])<.01 or max(bounds["projected_image_uv_max"])>.99:
            raise ValueError(f"Camera clips the original character: {bounds}")
        if bounds["min_actor_sightline_below_glass_top_after_entry"]<.08:
            raise ValueError(f"The viewing glass top can cross the original character: {bounds}")
        (HERE/"camera_check.json").write_text(json.dumps(bounds,indent=2),encoding="utf8")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    base.render_settings(s,args.width,args.samples,layout)
    base.lighting(s)
    base.area("Viewing window diffuse fill",(5.85,1.15,1.3),(-.1,0.,-.45),350.,4.,2.8,"F1F8F8")
    back_top=RIM_HEIGHT
    pane=tank(floor,back_top)
    mats=water_materials(pane)
    body=base.actor()
    template=base.drop_geometry()
    stable.configure_final(s)
    s.cycles.max_bounces=14; s.cycles.transmission_bounces=12
    camera=base.camera("Observe immersion",*camera_pose(0.,pos[0,2],wet_time))
    s.camera=camera
    previous=[]
    previous_src=None
    for i in args.frames or range(count):
        dest=folder/f"frame_{i:04d}.png"
        if args.layout_pose:
            src=None
        elif args.layout_raw:
            src=args.layout_raw/f"F{i:04d}.npz"
            if not src.exists() and times[i]<wet_time:
                src=args.layout_raw/"F0000.npz"
        else:
            src=args.cache/meta["frames"][i]["file"]
        key=common.copy()
        if src is not None:
            key.update(src.read_bytes())
        digest=key.hexdigest()
        if stamps.get(str(i))==digest and dest.is_file() and dest.stat().st_size>50000:
            with dest.open("rb") as f:
                f.seek(-12,2)
                if f.read()==bytes.fromhex("0000000049454e44ae426082"):
                    continue
        s.frame_set(i+1)
        eye,look,lens=camera_pose(times[i],pos[0,2],wet_time)
        if args.angle=="legs":
            from entry_camera import rotate
            rotation=rotate(qs[i])
            foot=rotation@np.array([0.,-1.00,.13])+pos[i]
            eye=np.array([7.62,-1.37,.08])
            look=foot+np.array([0.,.01,.08])
            lens=112.
        elif args.angle=="vessel":
            eye=np.array([11.30,2.45,1.60]); look=np.array([0.,-.24,-1.045]); lens=37.
        elif args.angle=="splash":
            eye=np.array([2.95,3.30,5.90])
            look=np.array([.23,.05,.03])
            lens=42.
        camera.location=eye; camera.data.lens=lens
        base.aim(camera,look)
        body.location=pos[i]; body.rotation_quaternion=qs[i]
        if not previous or src!=previous_src:
            for obj in previous:
                base.erase(obj)
            if args.layout_pose:
                previous=make_water(static,axes,empty_gauges,mats,floor,flat=True)
            else:
                with np.load(src,allow_pickle=False) as payload:
                    previous=make_water(payload,axes,gauges[i],mats,floor)
                    previous.append(stable.tracked_drops(template,payload,mats[-1]))
            previous_src=src
        s.render.filepath=str(dest)
        bpy.ops.render.render(write_still=True)
        stamps[str(i)]=digest
        temporary=stamp_path.with_suffix(".next")
        temporary.write_text(json.dumps(stamps,indent=2),encoding="utf8")
        temporary.replace(stamp_path)
        print("FRAME",i,dest,flush=True)
    if not args.frames:
        frames=[folder/f"frame_{i:04d}.png" for i in range(count)]
        out=HERE/"tank_entry_v3.mp4"
        base.assemble(frames,out,args.width)
        (HERE/"entry_render.json").write_text(json.dumps(dict(
            file=out.name,frames=count,fps=base.FPS,width=args.width,height=round(args.width*9/32)*2,
            seconds=count/base.FPS,frame_source=folder.name,samples=args.samples,
            optics="Path-length-dependent water absorption, one wet/dry glass interface and continuous L corner",
            pane_rim_z=dict(west=back_top,south=back_top,east=TOP_WINDOW,north=TOP_WINDOW),
            glass_thickness=dict(west=GLASS_THICKNESS,south=GLASS_THICKNESS,east=GLASS_THICKNESS,north=GLASS_THICKNESS,base=BOTTOM_GLASS_THICKNESS),
            transparent_glass_floor_top=floor,external_studio_floor=GALLERY_FLOOR,size_bytes=out.stat().st_size,
            water_manifest_sha256=hashlib.sha256((args.cache/"manifest.json").read_bytes()).hexdigest()),indent=2),encoding="utf8")


if __name__=="__main__":
    main()
