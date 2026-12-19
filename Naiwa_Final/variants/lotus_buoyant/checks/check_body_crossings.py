"""Intersect visible closed rabbit triangles with the skinned frog from any direction."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parents[1]
from checks.check_glass import closed_stanford_mesh, rot


def frog_mesh():
    vertices, triangles, names, groups, belly_ids = [], [], [], [], []
    with (HERE.parents[1]/"assets/naiwa/Naiwa.obj").open(encoding="utf8") as stream:
        for line in stream:
            if line.startswith("o "):
                names.append(line.split()[1])
            elif line.startswith("v "):
                x,y,z = map(float,line.split()[1:4])
                if names[-1] == "Belly":
                    belly_ids.append(len(vertices))
                vertices.append((x,y-1.585,z))
            elif line.startswith("f "):
                face=[int(token.split("/")[0])-1 for token in line.split()[1:]]
                for j in range(1,len(face)-1):
                    triangles.append((face[0],face[j],face[j+1]))
                    groups.append(len(names)-1)
    return np.asarray(vertices),np.asarray(triangles),names,np.asarray(groups),np.asarray(belly_ids)


def check(source,output,tolerance_m=0.):
    if not np.isfinite(tolerance_m) or not 0<=tolerance_m<=.024:
        raise ValueError("Tolerance must be between zero and the 24 mm separation search limit")
    v,tri,labels,groups,belly_idx = frog_mesh()
    scan,scan_faces = closed_stanford_mesh()
    rabbit_tree=BVHTree.FromPolygons(scan.tolist(),scan_faces.tolist(),all_triangles=True)
    # XY coordinates are fixed in frog space even when the soft belly is loaded.
    xy=v[tri,:2]
    lo,hi=xy.min(axis=1),xy.max(axis=1)
    step=.22
    origin=lo.min(axis=0)
    tiles={}
    for i in range(int(np.ptp(xy[:,:,0])/step)+1):
        for j in range(int(np.ptp(xy[:,:,1])/step)+1):
            left=origin+step*np.array([i,j])
            ids=np.flatnonzero(((lo<=left+step)&(hi>=left)).all(axis=1))
            if len(ids):
                tiles[i,j]=ids
    with np.load(source,allow_pickle=False) as track:
        positions,quats,toy_pos,toy_quat,visible,radii,clock=(
            track[k] for k in ("position","quaternion","bunny_pos","bunny_quat","bunny_visible",
                               "bunny_radius","time"))
        if "belly_delta_z" in track:
            delta=track["belly_delta_z"]
        else:
            deformation=track["belly_delta"]
            if np.any(deformation[:,:,:2]):
                raise ValueError("Horizontal skin motion requires rebuilding the spatial index per step")
            delta=deformation[:,:,2]
    if not (len(clock)==len(delta)==len(positions)==len(quats)==len(toy_pos)==len(toy_quat)==len(visible)):
        raise ValueError("Body and rabbit timestamps do not match")
    if len(belly_idx)!=delta.shape[1]:
        raise ValueError("Wrong frog skin")
    if (not all(np.all(np.isfinite(a)) for a in (clock,positions,quats,toy_pos,toy_quat,radii,delta))
            or np.any(np.diff(clock)<=0.) or not len(clock) or np.any(radii<=0)):
        raise ValueError("Invalid geometry samples or physical time")
    rest=v[belly_idx].copy()
    probes=0
    hits=[]
    for f,now in enumerate(clock):
        v[belly_idx,2]=rest[:,2]+delta[f]
        frog=rot(quats[f])
        for j in np.flatnonzero(visible[f]):
            transform=rot(toy_quat[f,j]).T @ frog
            relative=(toy_pos[f,j]-positions[f]) @ frog
            rabbit=radii[j]*scan@transform+relative
            a,b=rabbit.min(axis=0)-.025,rabbit.max(axis=0)+.025
            low,high=np.floor((np.array([a[:2],b[:2]])-origin)/step).astype(int)
            blocks=[tiles[i,k] for i in range(low[0],high[0]+1) for k in range(low[1],high[1]+1)
                    if (i,k) in tiles]
            if not blocks:
                continue
            ids=np.unique(np.concatenate(blocks))
            ids=ids[((lo[ids]<=b[:2])&(hi[ids]>=a[:2])).all(axis=1)]
            z=v[tri[ids],2]
            ids=ids[(z.min(axis=1)<=b[2])&(z.max(axis=1)>=a[2])] if len(z) else ids
            if not len(ids):
                continue
            idx,faces=np.unique(tri[ids],return_inverse=True)
            local=((v[idx]-relative)@transform.T)/radii[j]
            polys=faces.reshape(-1,3).tolist()
            part=BVHTree.FromPolygons(local.tolist(),polys,all_triangles=True)
            intersections=rabbit_tree.overlap(part)
            probes+=1
            if intersections:
                cut=np.unique([ii for _,ii in intersections])
                group,counts=np.unique(groups[ids[[ii for _,ii in intersections]]],return_counts=True)
                source_faces=v[tri[ids[cut]]]
                n=np.cross(source_faces[:,1]-source_faces[:,0],source_faces[:,2]-source_faces[:,0])
                normal=n.sum(axis=0);normal/=max(np.linalg.norm(normal),1.e-12)
                if normal@(relative-source_faces.mean(axis=(0,1)))<0:normal=-normal
                bounds=[]
                for direction in (normal,np.array([0.,0.,1.])):
                    dl=direction@transform.T/radii[j]
                    def overlaps(distance):
                        tree=BVHTree.FromPolygons((local-distance*dl).tolist(),polys,all_triangles=True)
                        return bool(rabbit_tree.overlap(tree))
                    left=0.;right=.024
                    if overlaps(right):continue
                    for _ in range(10):
                        mid=(right+left)/2
                        if overlaps(mid):left=mid
                        else:right=mid
                    bounds.append(right)
                hits.append(dict(frame=f,time=float(now),bunny=int(j+1),
                                 triangle_pairs={labels[k]:int(n) for k,n in zip(group,counts)},
                                 separating_translation_upper_bound_m=min(bounds) if bounds else None))
    bounds=[h['separating_translation_upper_bound_m'] for h in hits]
    passed=all(value is not None and value<=tolerance_m for value in bounds)
    out=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),passed=passed,
             strict_zero_crossings=not hits,tolerance_m=tolerance_m,
             maximum_separating_translation_upper_bound_m=None if None in bounds else max(bounds,default=0.),
             sampled_frames=len(clock),exact_bvh_candidates=probes,intersections=hits,
             method="All recorded visible physics poses. Exact triangle intersection with the deforming belly and the complete original body, eyes and mouth. Bbox and static XY tiles only remove disjoint triangles.")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2),encoding="utf8")
    print(f"{probes} narrow-phase tests, {len(hits)} intersecting poses. First six: {hits[:6]}",flush=True)
    if not passed:
        raise ValueError(f'An intersection exceeds the requested contact tolerance; inspect {output}')


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=HERE/"cache/contact.npz")
    p.add_argument("--output",type=Path,default=HERE/"results/whole_frog_contacts.json")
    p.add_argument("--tolerance-mm",type=float,default=0.)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    check(args.source,args.output,args.tolerance_mm*.001)
