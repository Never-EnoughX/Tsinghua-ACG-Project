"""Compare an entire closed scan with the reconstructed, connected liquid/air interface."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

import numpy as np
from dynamics.bunny_contact import HERE, matrix
from geometry.wet_skin import interp


def hashfile(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def upper_water(xyz, faces, probes):
    # The largest edge-connected sheet is the tank surface. Detached droplets
    # and triangles outside that sheet cannot establish immersion.
    edges = faces[:, [0,1,1,2,2,0]].reshape(-1,2)
    comp=np.arange(len(xyz),dtype=np.int32)
    while True:
        a,b=comp[edges.T]
        active=a!=b
        if not active.any():break
        a,b=a[active],b[active]
        np.minimum.at(comp,np.maximum(a,b),np.minimum(a,b))
        while np.any(comp[comp]!=comp):comp=comp[comp]
    ids=comp[faces[:,0]]
    tri=xyz[faces[ids==np.bincount(ids).argmax()]]
    lo,hi=tri[:,:,:2].min(1),tri[:,:,:2].max(1)
    bins=np.floor(probes[:,:2]/.045).astype(int)
    cells,inv=np.unique(bins,axis=0,return_inverse=True)
    # Cull once against the union of all requested bins. The per-bin test
    # remains exactly the same, including triangles crossing a cell edge.
    low=.045*cells.min(axis=0)
    high=.045*cells.max(axis=0)+.045
    keep=np.all((hi>=low)&(lo<=high),axis=1)
    tri,lo,hi=tri[keep],lo[keep],hi[keep]
    level=np.full(len(probes),-np.inf)
    for i,cell in enumerate(cells):
        ids=np.flatnonzero(inv==i); cmin=.045*cell;cmax=cmin+.045
        p=probes[ids,:2]
        q=tri[np.all((hi>=cmin)&(lo<=cmax),axis=1)]
        if not len(q):continue
        e1=q[:,1]-q[:,0];e2=q[:,2]-q[:,0]
        det=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]
        valid=abs(det)>1.e-13
        if not valid.any():continue
        e1,e2,det,q=e1[valid],e2[valid],det[valid],q[valid]
        rel=p[:,None,:]-q[None,:,0,:2]
        s=(rel[:,:,0]*e2[:,1]-rel[:,:,1]*e2[:,0])/det
        t=(-rel[:,:,0]*e1[:,1]+rel[:,:,1]*e1[:,0])/det
        inside=(s>=-1.e-7)&(t>=-1.e-7)&(s+t<=1.0000001)
        z=q[:,0,2]+s*e1[:,2]+t*e2[:,2]
        level[ids]=np.max(np.where(inside,z,-np.inf),axis=1)
    return level


def main(track,raw,rabbit,first,last,output):
    meta=json.loads((raw/'solver.json').read_text())
    track_hash=hashfile(track)
    if meta['contact_sha256']!=track_hash:raise ValueError('Different raw liquid and rigid tracks')
    with np.load(HERE/'cache/scan_closed.npz') as f:vertices=f['vertices'].astype(float)
    with np.load(track) as f:
        p=f['bunny_pos'][:,rabbit-1];q=f['bunny_quat'][:,rabbit-1];r=float(f['bunny_radius'][rabbit-1]);times=f['time']
        if not 0<=first<=last<len(times) or not np.all(f['bunny_visible'][first:last+1,rabbit-1]):
            raise ValueError('Select a nonempty range of visible poses')
    rows=[]
    for i in range(first,last+1):
        wp=vertices@matrix(q[i]).T*r+p[i]
        source=raw/f'F{i:04d}.npz'
        with np.load(source) as mesh:
            level=upper_water(mesh['vertices'].astype(float),mesh['faces'],wp)
        valid=np.isfinite(level)
        if not valid.all():raise ValueError(f'{(~valid).sum()} scan vertices have no connected surface directly above/below at {i}')
        rel=wp[:,2]-level
        k=int(np.argmax(rel))
        offsets=np.array([0.,.005,.010,.020,.030,.045,.060])
        probes=wp[k]+np.column_stack((np.zeros((len(offsets),2)),offsets))
        den=raw/'.density'/f'D{i:04d}.npz'
        with np.load(den) as field:
            occ=interp(field['density'],(probes-meta['mesh_origin'])/meta['mesh_spacing'])/255.
        rows.append(dict(frame=i,time_s=float(times[i]),maximum_scan_height_above_connected_water_m=float(rel[k]),
            vertices_exposed=int((rel>0).sum()),worst_vertex=k,worst_vertex_xyz=wp[k].tolist(),water_z_at_worst_vertex=float(level[k]),
            optical_density_above_worst_vertex=occ.tolist(),raw_surface_sha256=hashfile(source),marker_density_sha256=hashfile(den)))
    result=dict(rabbit=rabbit,contact_sha256=track_hash,checked_vertices_per_frame=len(vertices),frames=rows,
        surface='Raw optical reconstruction of the 3D marker field with solid-ghost extension, before optical hole cutting. Only triangles in its largest connected tank-surface component are used. Per-vertex vertical rays intersect all overlapping triangles; detached drops are excluded. Positive signed distance denotes exposure. Values within the 0.03 m reconstruction spacing are subgrid estimates.',
        density_probe_offsets_m=offsets.tolist(),deepest_signed_exposure_m=min(row['maximum_scan_height_above_connected_water_m'] for row in rows))
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print([(row['frame'],round(row['maximum_scan_height_above_connected_water_m'],4),row['vertices_exposed']) for row in rows],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track',type=Path,required=True);parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--rabbit',type=int,choices=range(1,6),required=True);parser.add_argument('--frames',nargs=2,type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); main(args.track,args.raw,args.rabbit,*args.frames,args.output)
