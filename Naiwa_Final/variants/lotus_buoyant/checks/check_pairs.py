"""Check the closed rabbit meshes at film poses, between frames and on recorded impacts."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.check_glass import rot,closed_stanford_mesh,physical_poses


def check(leaf,track,out):
    times,pos,qs,on,radii=physical_poses(track,leaf)
    scan,faces=closed_stanford_mesh()
    triangles=faces.tolist()
    fixed=BVHTree.FromPolygons(scan.tolist(),triangles,all_triangles=True)
    bounds=(scan.min(axis=0),scan.max(axis=0))
    # Cached convex supporting planes reduce the expensive tree construction.
    az=np.arange(20)*np.pi/10
    dirs=np.r_[np.c_[np.cos(az),np.sin(az),np.zeros(20)],np.eye(3)]
    s=scan@dirs.T
    lower,upper=s.min(axis=0),s.max(axis=0)
    reach=np.max(np.linalg.norm(scan,axis=1))
    total=trees=0; hits=[]
    for f,t in enumerate(times):
        active=np.flatnonzero(on[f])
        mats={j:rot(qs[f,j]) for j in active}
        for m,a in enumerate(active):
            for b in active[m+1:]:
                total+=1
                offset=pos[f,b]-pos[f,a]
                if np.linalg.norm(offset)>(radii[a]+radii[b])*reach:
                    continue
                local=(radii[b]/radii[a])*(scan@(mats[b].T@mats[a]))+(offset@mats[a])/radii[a]
                if np.any(local.max(axis=0)<bounds[0]) or np.any(local.min(axis=0)>bounds[1]):
                    continue
                # Test small groups, exiting at the first separating plane.
                separated=False
                for k in range(0,len(dirs),4):
                    projected=local@dirs[k:k+4].T
                    if np.any(projected.max(axis=0)<lower[k:k+4]) or np.any(projected.min(axis=0)>upper[k:k+4]):
                        separated=True;break
                if separated:continue
                other=BVHTree.FromPolygons(local.tolist(),triangles,all_triangles=True)
                overlap=fixed.overlap(other);trees+=1
                if overlap:
                    hits.append(dict(time=float(t),ids=[int(a+1),int(b+1)],triangle_pairs=len(overlap)))
    result=dict(passed=not hits,time_samples=len(times),visible_pair_samples=total,
                exact_bvh_candidates=trees,actual_surface_hits=hits,scan_triangles=len(triangles),
                leaf_sha256=hashlib.sha256(leaf.read_bytes()).hexdigest(),
                contact_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),
                scope="Closed rendered scans, including the sole. Every recorded 384 Hz physics substep for each visible actor from its actual release time.")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result),flush=True)
    if hits:
        raise ValueError("Visible Stanford scans intersect")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leaf",type=Path,default=HERE/"cache/lotus.npz")
    p.add_argument("--track",type=Path,default=HERE/"cache/contact.npz")
    p.add_argument("--output",type=Path,default=HERE/"results/bunny_pairs.json")
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    check(a.leaf,a.track,a.output)
