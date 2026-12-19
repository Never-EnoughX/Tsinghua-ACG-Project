"""Benchmark identical triangle predicates on real, transformed closed Stanford samples."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import platform
from time import perf_counter
import numpy as np
from contextlib import ExitStack
from checks.check_lotus_contact import geometry_archive
from dynamics.lotus_contact import HERE,TriangleLookup
from dynamics.lotus_geometry import topology,HUB
from dynamics.bunny_contact import matrix


def run(track,out,frames=6,repetitions=3,leaf_file=None,samples=None):
    vertices,faces,_,_=topology()
    with ExitStack() as stack:
        z=stack.enter_context(np.load(track));leaf=geometry_archive(stack,track,z,leaf_file)
        xyz,quat=z['bunny_pos'],z['bunny_quat']
        active=z['bunny_visible'];rad=z['bunny_radius'] if 'bunny_radius' in z else np.array([.143,.145,.144,.143,.145])
        blade=leaf['leaf_vertices'] if 'leaf_vertices' in leaf else leaf['vertices']
        if 'hub' in leaf and 'quaternion' in leaf:
            hub=leaf['hub'];Rq=np.asarray([matrix(q) for q in leaf['quaternion']])
        else:
            # Recover exact orthogonal material-frame axes by Kabsch fitting
            # rest XY with rigid hub motion. Vertical flex is intentionally
            # excluded by using the clamped inner ring and centre vertex.
            rr=leaf['leaf_material_r'];ring=rr<.14
            h0=vertices[ring]-HUB;hub=blade[:,0];Rq=[]
            for i,current in enumerate(blade[:,ring]):
                u,_,v=np.linalg.svd((current-hub[i]).T@h0)
                q=u@v
                if np.linalg.det(q)<0:u[:,-1]*=-1;q=u@v
                Rq.append(q)
            Rq=np.asarray(Rq)
        times=[]
        ledger=leaf['leaf_contact_log']
        for j in range(xyz.shape[1]):
            hits=ledger[ledger[:,1]==j,0]
            if not len(hits):continue
            seconds=z['time']
            ids=np.flatnonzero(active[:,j]&(seconds>=hits[0])&(seconds<=hits[-1]))
            if len(ids):times.extend((i,j) for i in ids[np.linspace(0,len(ids)-1,min(frames,len(ids)),dtype=int)])
    with np.load(HERE/'cache/scan_closed.npz') as z:sites=z['vertices'][np.unique(z['faces'])]
    cull=TriangleLookup((vertices-HUB)[:,:2],faces)
    clouds=[];poses=[]
    for i,j in times:
        cloud=((sites*rad[j])@matrix(quat[i,j]).T+xyz[i,j]-hub[i])@Rq[i]
        ij=np.floor((cloud[:,:2]-cull.origin)/cull.step).astype(int)
        ids=np.flatnonzero(np.all((ij>=0)&(ij<cull.shape),axis=1))
        keys=ij[ids,0]*cull.shape[1]+ij[ids,1]
        local=(blade[i]-hub[i])@Rq[i];z=local[faces,2]
        top=np.r_[z.max(axis=1),-np.inf][cull.table].max(axis=1)
        bottom=np.r_[z.min(axis=1),np.inf][cull.table].min(axis=1)
        ids=ids[(cloud[ids,2]<=top[keys]+.005)&(cloud[ids,2]>=bottom[keys]-.065)]
        if len(ids):clouds.append(cloud[ids,:2]);poses.append((int(i),int(j)))
    if not clouds:raise ValueError('No active Stanford samples at the blade')
    outputs=[];measures=[]
    for mode in ('exhaustive','grid'):
        lookup=TriangleLookup((vertices-HUB)[:,:2],faces,exhaustive=mode=='exhaustive')
        lookup.query(clouds[0][:8])
        all_times=[]
        for _ in range(repetitions):
            lookup.total_candidates=0;lookup.total_points=0
            t=perf_counter()
            outposes=[lookup.query(v) for v in clouds]
            all_times.append(perf_counter()-t)
        outputs.append(outposes)
        measures.append(dict(algorithm=mode,seconds=all_times,median_seconds=float(np.median(all_times)),
                             exact_point_triangle_tests=lookup.total_candidates,queried_points=lookup.total_points))
    count=0;err=0.
    for (fa,ba),(fb,bb) in zip(*outputs):
        count+=int(np.sum(fa!=fb));err=max(err,float(abs(ba-bb).max()))
    info=dict(contact_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),poses=len(clouds),triangles=len(faces),
              runs=measures,face_identity_mismatches=count,maximum_barycentric_difference=err,
              hardware=platform.processor(),numpy=np.__version__,pose_frame_bunny_index=poses,
              median_speedup=measures[0]['median_seconds']/measures[1]['median_seconds'],
              same_result=bool(count==0 and err<1e-12))
    if not info['same_result']:raise ValueError(info)
    if samples:
        samples.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(samples,points_material_xy=np.vstack(clouds),
                            pose_frame_bunny_index=np.array(poses,dtype=np.int32),
                            pose_offsets=np.r_[0,np.cumsum([len(q) for q in clouds])],
                            face_reference=np.concatenate([a for a,_ in outputs[0]]),
                            face_indexed=np.concatenate([a for a,_ in outputs[1]]),
                            barycentric_reference=np.vstack([a for _,a in outputs[0]]),
                            barycentric_indexed=np.vstack([a for _,a in outputs[1]]),
                            contact_sha256=info['contact_sha256'])
        info['raw_samples_file']=samples.name
        info['raw_samples_sha256']=hashlib.sha256(samples.read_bytes()).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,default=HERE/'cache/contact.npz')
    cli.add_argument('--output',type=Path,default=HERE/'results/lotus_algorithm_benchmark.json')
    cli.add_argument('--frames',type=int,default=6)
    cli.add_argument('--repeat',type=int,default=3)
    cli.add_argument('--leaf',type=Path)
    cli.add_argument('--samples',type=Path)
    a=cli.parse_args();run(a.source,a.output,a.frames,a.repeat,a.leaf,a.samples)
