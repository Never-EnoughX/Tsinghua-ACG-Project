"""Check the simulated Stanford scan against the four finite glass walls and bottom."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
from itertools import islice
import json

import numpy as np


HERE = Path(__file__).resolve().parents[1]
from fluid.tank_bounds import HALF_X, HALF_Y, RIM_HEIGHT, GLASS_THICKNESS, BOTTOM, BOTTOM_GLASS_THICKNESS


def stanford_mesh():
    path=HERE.parents[1]/"assets/bunny/bunny.ply"
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("element vertex "):
                vertex_count=int(line.split()[2])
            elif line.startswith("element face "):
                face_count=int(line.split()[2])
            elif line.strip()=="end_header":
                break
        faces=np.loadtxt(islice(stream,vertex_count,vertex_count+face_count),
                         dtype=np.int32,usecols=(1,2,3))
    with np.load(HERE/"cache/skin.npz",allow_pickle=False) as skin:
        points=skin["scan"].astype(float)
    if len(points)!=vertex_count:
        raise ValueError("Scan vertex count differs from the source PLY")
    return points,faces


def closed_stanford_mesh():
    with np.load(HERE/"cache/scan_closed.npz",allow_pickle=False) as scan:
        points=scan["vertices"].astype(float)
        faces=scan["faces"]
    return points,faces


def rot(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def walls():
    x,y,z=HALF_X,HALF_Y,RIM_HEIGHT
    d=GLASS_THICKNESS; b=BOTTOM; u=b-BOTTOM_GLASS_THICKNESS
    return {name:(np.array(lo),np.array(hi)) for name,lo,hi in (
        ("west",(-x-d,-y-d,u),(-x,y+d,z)),("east",(x,-y-d,u),(x+d,y+d,z)),
        ("south",(-x-d,-y-d,u),(x+d,-y,z)),("north",(-x-d,y,u),(x+d,y+d,z)),
        ("floor",(-x-d,-y-d,u),(x+d,y+d,b)))}


def triangle_hits(points,faces,lo,hi):
    # First reject faces with no box overlap on the three coordinate axes.
    p=points[faces]
    keep=np.all((p.max(axis=1)>=lo)&(p.min(axis=1)<=hi),axis=1)
    t=p[keep]-.5*(lo+hi)
    if not len(t): return 0
    h=.5*(hi-lo)
    edges=np.roll(t,-1,axis=1)-t
    # Exact triangle/AABB separating-axis test, including the plane normal.
    axes=[np.cross(edges[:,0],edges[:,1])]
    for axis in np.eye(3):
        axes.extend(np.cross(edges[:,i],axis) for i in range(3))
    kept=np.ones(len(t),bool)
    for axis in axes:
        limit=np.abs(axis)@h
        s=np.einsum("nkj,nj->nk",t,axis)
        kept&=(s.max(axis=1)>=-limit-1.e-10)&(s.min(axis=1)<=limit+1.e-10)
    return int(np.sum(kept))


def surfaces_json(time,position,quaternion,visible,radii):
    ref,faces=closed_stanford_mesh()
    bounds=walls()
    envelope=float(np.linalg.norm(ref,axis=1).max())
    worst={}; counts={n:0 for n in bounds}
    passes=[]; previous_side=[None]*5; min_ground=np.inf
    for i,t in enumerate(time):
        for k in np.flatnonzero(visible[i]):
            p=position[i,k]; radius=float(radii[k]); outer=radius*envelope
            if not np.isfinite(p).all() or not np.isfinite(quaternion[i,k]).all():
                raise ValueError(f"Invalid visible pose at {t} for Bunny {k+1}")
            if p[2]+outer<BOTTOM-BOTTOM_GLASS_THICKNESS:
                raise ValueError("Active Bunny underneath the tank bottom")
            inside=bool(abs(p[0])<=HALF_X and abs(p[1])<=HALF_Y)
            if previous_side[k] is False and inside:
                passes.append(dict(bunny=int(k+1),time=float(t)))
            previous_side[k]=inside
            candidates=[(name,lo,hi) for name,(lo,hi) in bounds.items()
                        if np.all(p+outer>=lo) and np.all(p-outer<=hi)]
            if not candidates and (not inside or p[2]-outer-BOTTOM>=min_ground):
                continue
            xyz=radius*(ref@rot(quaternion[i,k]).T)+p
            if inside:
                min_ground=min(min_ground,float(xyz[:,2].min()-BOTTOM))
            low,high=xyz.min(axis=0),xyz.max(axis=0)
            for name,lo,hi in candidates:
                if np.any(high<lo) or np.any(low>hi):
                    continue
                hits=triangle_hits(xyz,faces,lo,hi)
                if hits:
                    counts[name]+=hits
                    if name not in worst or hits>worst[name]["triangles"]:
                        worst[name]=dict(time=float(t),bunny=int(k+1),triangles=hits)
    return dict(visible_pose_samples=int(visible.sum()),time_samples=len(time),source_vertices=len(ref),
                source_triangles=len(faces),glass_triangle_hits=counts,worst=worst,
                entering_tank=passes,lowest_scan_clearance_above_tank_floor=float(min_ground),
                scope="Finite panes and bottom, using the rendered watertight scan including the curved sole patches. Above-rim flight is allowed.")


def sample_display_frames(times,positions,quats,visible,subdivisions=4):
    # Probe pane crossings between output frames as well. This interpolation
    # audits the path between rendered poses, independent of the integrator.
    rows=[]; poses=[]; rotations=[]; masks=[]
    for i,dt in enumerate(np.diff(times)):
        sign=np.where((quats[i]*quats[i+1]).sum(axis=1,keepdims=True)<0.,-1.,1.)
        for j in range(subdivisions):
            a=j/subdivisions
            rows.append(times[i]+a*dt)
            poses.append((1.-a)*positions[i]+a*positions[i+1] if j else positions[i])
            rotations.append((1.-a)*quats[i]+a*sign*quats[i+1] if j else quats[i])
            masks.append(visible[i]&visible[i+1] if j else visible[i])
    return (np.r_[rows,times[-1]],np.concatenate((poses,positions[-1:])),
            np.concatenate((rotations,quats[-1:])),np.concatenate((masks,visible[-1:])))


def physical_poses(track,leaf):
    with np.load(track,allow_pickle=False) as data, np.load(leaf,allow_pickle=False) as plant:
        expected=hashlib.sha256(track.read_bytes()).hexdigest()
        if str(plant['contact_sha256'].item())!=expected:
            raise ValueError('The leaf release record and the rigid body track differ')
        t=data['rabbit_sub_time']
        positions=data['rabbit_sub_pos']
        rotations=data['rabbit_sub_quat']
        # Release is applied at the beginning of the integration interval. The
        # state at that exact boundary still contains the inactive storage pose.
        visible=t[:,None]>plant['leaf_spawn_time'][None,:]+1e-9
        display=np.searchsorted(t,data['time']-1e-8)
        if (not np.allclose(t[display],data['time'],atol=1e-8,rtol=0) or
                not np.array_equal(visible[display],data['bunny_visible'])):
            raise ValueError('The physical substeps and visible output frames disagree')
        return t,positions,rotations,visible,data['bunny_radius']


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses",type=Path,nargs="?",default=HERE/"cache/contact.npz")
    parser.add_argument("--leaf",type=Path,default=HERE/"cache/lotus.npz")
    parser.add_argument("--floor-tolerance-mm",type=float,default=0.)
    parser.add_argument("--output",type=Path,default=HERE/"results/bunny_glass.json")
    args=parser.parse_args()
    times,poses,rotations,visible,radii=physical_poses(args.poses,args.leaf)
    result=surfaces_json(times,poses,rotations,visible,radii)
    result["sample_rate_hz"]=float(1/np.median(np.diff(times)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    result["pose_sha256"]=hashlib.sha256(args.poses.read_bytes()).hexdigest()
    if not np.isfinite(args.floor_tolerance_mm) or args.floor_tolerance_mm<0:
        raise ValueError('A nonnegative floor-contact tolerance is required')
    counts=result["glass_triangle_hits"]
    result["strict_zero_crossings"]=not any(counts.values())
    result["floor_tolerance_m"]=args.floor_tolerance_mm*.001
    result["passed"]=bool(all(counts[k]==0 for k in ('west','east','south','north'))
                          and result["lowest_scan_clearance_above_tank_floor"]>=-result["floor_tolerance_m"]
                          and visible.any(axis=0).all())
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(result),flush=True)
    if not result["passed"]:
        raise ValueError("A visible sculpt intersects the tank or a figure is missing")
