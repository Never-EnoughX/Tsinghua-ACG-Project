"""Compare detail cameras against posed triangles with Blender's CPU BVH."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from mathutils.bvhtree import BVHTree
import numpy as np

HERE = Path(__file__).resolve().parents[1]
from rendering.detail_camera import POSES, PRODUCTION_POSE
from rendering.entry_camera import rotate
from film.lotus_frame_inputs import sha
from rendering.plant_mesh import leaf_shell
from fluid.tank_bounds import GLASS_THICKNESS, HALF_X, HALF_Y, RIM_HEIGHT

WIDTH, HEIGHT = 1920, 1080
EVENTS = [(10, 1), (24, 1), (27, 1), (34, 1), (38, 1), (51, 1),
          (68, 1), (81, 1), (98, 1), (110, 1), (198, 4), (199, 4),
          (199, 5), (208, 4), (232, 4), (237, 4), (247, 4), (250, 4), (260, 4)]


def camera_basis(pose):
    eye, target, lens = pose
    eye = np.asarray(eye)
    forward = np.asarray(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, np.array([right, up, forward]), WIDTH*lens/36.


def pixels(vertices, basis):
    eye, axes, focal = basis
    x, y, z = ((vertices-eye) @ axes.T).T
    return np.column_stack((WIDTH*.5+focal*x/z, HEIGHT*.5-focal*y/z))


def bvh(vertices, faces):
    return BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)


def frog_source():
    vertices, triangles, belly_faces, belly_ids = [], [], [], []
    belly = False
    with (HERE.parents[1] / "assets/naiwa/Naiwa.obj").open() as stream:
        for line in stream:
            if line.startswith("o "):
                belly = line.split()[1] == "Belly"
            elif line.startswith("v "):
                x,y,z = map(float, line.split()[1:4])
                if belly:
                    belly_ids.append(len(vertices))
                vertices.append((x,y-1.585,z))
            elif line.startswith("f "):
                ids = [int(term.split("/")[0])-1 for term in line.split()[1:]]
                for q in range(1,len(ids)-1):
                    (belly_faces if belly else triangles).append((ids[0],ids[q],ids[q+1]))
    xyz = np.asarray(vertices)
    return xyz, np.asarray(belly_ids), np.asarray(belly_faces)-belly_ids[0], bvh(xyz,np.asarray(triangles))


def intersect(tree, origin, ray):
    distance = tree.ray_cast(origin, ray)[3]
    return float("inf") if distance is None else distance


def rectangle(vertices, basis):
    coords = pixels(vertices,basis)
    return np.array([*coords.min(0),*coords.max(0)])


def measure(basis, scan, subject, rabbits, frog, body, leaf, blade, poses):
    eye,axes,focal = basis
    i, number = subject
    j = number-1
    position, rotation, radius = poses[j]
    bounds = rectangle(scan*radius@rotation.T+position, basis)
    x0,y0,x1,y1 = bounds
    xy = np.linspace(.5/20,1-.5/20,20)
    gx,gy = np.meshgrid(x0+(x1-x0)*xy, y0+(y1-y0)*xy)
    coords = np.stack([(gx.ravel()-WIDTH/2)/focal,(HEIGHT/2-gy.ravel())/focal,np.ones(gx.size)],axis=1)
    rays = coords@axes
    rays /= np.linalg.norm(rays,axis=1)[:,None]
    fp,fr,static_skin,belly = frog
    counts = dict(samples=0, clear=0, leaf=0, frog=0, rabbit=0, rim=0, on_screen=0, clear_on_screen=0)
    for ray,x_pixel,y_pixel in zip(rays,gx.ravel(),gy.ravel()):
        hit = intersect(rabbits,(eye-position)@rotation/radius,ray@rotation)*radius
        if not np.isfinite(hit):
            continue
        counts["samples"]+=1
        frog_hit=min(intersect(static_skin,(eye-fp)@fr,ray@fr),intersect(belly,eye,ray))
        leaf_hit=intersect(blade,eye,ray)
        rabbit_hit=float("inf")
        for k,(p,r,scale) in poses.items():
            if j!=k:
                rabbit_hit=min(rabbit_hit,intersect(rabbits,(eye-p)@r/scale,ray@r)*scale)
        depths={"leaf":leaf_hit,"frog":frog_hit,"rabbit":rabbit_hit}
        first=min(depths,key=depths.get)
        occluded=depths[first]<hit-.0002
        counts[first if occluded else "clear"]+=1
        if 0<=x_pixel<WIDTH and 0<=y_pixel<HEIGHT:
            counts["on_screen"]+=1
            if not occluded:
                counts["clear_on_screen"]+=1
        if ray[2]<-.00001:
            t=(RIM_HEIGHT-eye[2])/ray[2]
            x,y=abs(eye[:2]+t*ray[:2])
            on_rim=(HALF_X<=x<=HALF_X+GLASS_THICKNESS and y<=HALF_Y+GLASS_THICKNESS
                    or HALF_Y<=y<=HALF_Y+GLASS_THICKNESS and x<=HALF_X+GLASS_THICKNESS)
            if 0<t<hit and on_rim:
                counts["rim"]+=1
    return dict(rabbit=number, frame=i, width_height_px=(bounds[2:]-bounds[:2]).round(1).tolist(),
                projected_bounds_px=bounds.round(1).tolist(),
                frog_bounds_px=rectangle(body,basis).round(1).tolist(),
                leaf_exit_px=pixels(leaf[np.argsort(leaf[:,0])[-5:]].mean(0)[None],basis)[0].round(1).tolist(),
                probe_counts=counts,clear_fraction=round(counts["clear"]/max(1,counts["samples"]),3),
                in_frame_clear_fraction=round(counts["clear_on_screen"]/max(1,counts["samples"]),3),
                foreground_glass_rim_fraction=round(counts["rim"]/max(1,counts["samples"]),3))


def audit():
    with np.load(HERE/"cache/contact.npz") as z:
        track={k:z[k] for k in ("position","quaternion","bunny_visible","bunny_pos","bunny_quat",
                                "bunny_radius","belly_rest","belly_delta")}
    with np.load(HERE/"cache/lotus.npz") as z:
        blades,faces=z["vertices"],z["faces"]
    with np.load(HERE/"cache/scan_closed.npz") as z:
        scan=z["vertices"]; rabbits=bvh(scan,z["faces"])
    base,belly_ids,belly_triangles,static_skin=frog_source()
    np.testing.assert_allclose(base[belly_ids],track["belly_rest"],atol=2.e-5)
    report={k:{"pose":POSES[k],"events":[]} for k in POSES}
    basis={k:camera_basis(p) for k,p in POSES.items()}
    for i,number in EVENTS:
        fp,fr=track["position"][i],rotate(track["quaternion"][i])
        body=base.copy()
        body[belly_ids]=track["belly_rest"]+track["belly_delta"][i]
        body=body@fr.T+fp
        belly=bvh(body[belly_ids],belly_triangles)
        vertices,triangles=leaf_shell(blades[i],faces)
        blade=bvh(vertices,triangles)
        poses={j:(track["bunny_pos"][i,j],rotate(track["bunny_quat"][i,j]),track["bunny_radius"][j])
               for j in np.flatnonzero(track["bunny_visible"][i])}
        for name in POSES:
            event=measure(basis[name],scan,(i,number),rabbits,(fp,fr,static_skin,belly),
                          body,blades[i],blade,poses)
            report[name]["events"].append(event)
    with np.load(HERE/"cache/entry_water/body_coupled.npz") as z:
        pos,quat=z["position"],z["quaternion"]
    for name in POSES:
        eye,axes,focal=basis[name]
        any_visible=[];fully_visible=[];bounds={}
        for i in range(len(pos)-1):
            body=base@rotate(quat[i]).T+pos[i]
            coords=pixels(body,basis[name])
            on=((coords[:,0]>=0)&(coords[:,0]<WIDTH)&(coords[:,1]>=0)&(coords[:,1]<HEIGHT))
            if on.any():any_visible.append(i)
            if on.all():fully_visible.append(i)
            if i in (0,6,12,18,24,34,72,143):
                bounds[i]=np.r_[coords.min(0),coords.max(0)].round(1).tolist()
        report[name]["entry_framing"]=dict(first_frame_with_a_mesh_vertex_in_view=any_visible[0],
                                          first_frame_showing_complete_body=fully_visible[0] if fully_visible else None,
                                          sampled_frog_bounds_px=bounds)
    return dict(raster=[WIDTH,HEIGHT], production_pose=PRODUCTION_POSE,
                projected_coords="x right, y down, before glass and fluid refraction",
                sampling="20x20 evenly spaced pinhole rays per projected scan bounding box; sample counts exclude rays missing the chosen rabbit. Rim is an independent count of rays through its top glass surface.",
                sources={k:sha(HERE/k) for k in ("cache/contact.npz","cache/lotus.npz","cache/scan_closed.npz","cache/entry_water/body_coupled.npz",
                                                  "../../assets/naiwa/Naiwa.obj")}, cameras=report)


if __name__=="__main__":
    out=HERE/"results/detail_framing.json"
    report=audit()
    out.write_text(json.dumps(report,indent=2))
    print(out,flush=True)
    for name,row in report["cameras"].items():
        print(name,[(x["frame"],x["clear_fraction"],x["foreground_glass_rim_fraction"])
                    for x in row["events"]],flush=True)
