"""Measure closed Stanford mesh clearance against the actual dynamic leaf triangles."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json,hashlib
import numpy as np
from contextlib import ExitStack
from dynamics.lotus_contact import HERE,TriangleLookup
from dynamics.bunny_contact import RADII,matrix

def geometry_archive(stack,track,solids,leaf_file=None):
    if 'leaf_vertices' in solids:return solids
    paired=leaf_file or track.with_name('lotus.npz' if track.stem=='contact' else track.stem+'_lotus.npz')
    geo=stack.enter_context(np.load(paired))
    if 'contact_sha256' in geo and str(geo['contact_sha256'])!=hashlib.sha256(track.read_bytes()).hexdigest():
        raise ValueError('The stored blade and figure caches refer to different solves')
    return geo

def check(track,out,leaf_file=None):
    with np.load(HERE/'cache/scan_closed.npz') as z:scan=z['vertices'][np.unique(z['faces'])]
    with ExitStack() as stack:
        z=stack.enter_context(np.load(track));leaf=geometry_archive(stack,track,z,leaf_file)
        clock,bp,bq,active=(z[k] for k in ('time','bunny_pos','bunny_quat','bunny_visible'))
        states=leaf['leaf_vertices'] if 'leaf_vertices' in leaf else leaf['vertices']
        rest=leaf['leaf_rest_vertices'];faces=leaf['leaf_triangles'];radii=leaf['leaf_material_r']
        orientation=leaf['quaternion'] if 'hub' in leaf and 'quaternion' in leaf else None
        if states.shape[1:]!=rest.shape or faces.max()>=len(rest):
            raise ValueError('Published lotus states and physical leaf topology have different dimensions')
        ledger=leaf['leaf_contact_log']
        radius=z['bunny_radius'] if 'bunny_radius' in z else RADII
        if len(states)!=len(clock) or len(active)!=len(clock) or not np.all(np.isfinite(states)):
            raise ValueError('Incomplete or non-finite leaf states')
    measurements=[]
    table=TriangleLookup((rest-rest[0])[:,:2],faces)
    upper=radii<.09;q0=rest[upper]-rest[0]
    for i,(t,blade) in enumerate(zip(clock,states)):
        hub=blade[0]
        if orientation is not None:R=matrix(orientation[i])
        else:
            u,_,vh=np.linalg.svd((blade[upper]-hub).T@q0);R=u@vh
            if np.linalg.det(R)<0:u[:,-1]*=-1;R=u@vh
        local=(blade-hub)@R;local[np.abs(local)<1e-12]=0.
        for j in range(active.shape[1]):
            if not active[i,j]:continue
            rows=ledger[ledger[:,1]==j]
            if not len(rows) or t<rows[0,0]-.025 or t>rows[-1,0]+.025:continue
            points=((scan*radius[j])@matrix(bq[i,j]).T+bp[i,j]-hub)@R
            ids,ba=table.query(points[:,:2]);ok=ids>=0
            if not ok.any():continue
            tri=local[faces[ids[ok]]];nz=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            nz=nz[:,2]/np.linalg.norm(nz,axis=1)
            g=(points[ok,2]-np.einsum('ij,ij->i',tri[:,:,2],ba[ok]))*nz
            measurements.append((i,j,float(g.min()),int(np.sum(g<-.0005))))
    worst=min(measurements,key=lambda a:a[2]) if measurements else None
    tested=sorted(set(row[1] for row in measurements))
    passed=bool(tested==list(range(active.shape[1])) and worst and worst[2]>=0.)
    info=dict(source_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),worst=worst,measurements=measurements,
              passed=passed,measured_bunnies=[k+1 for k in tested],
              test='Full visible scan vertices vs. the deformed leaf triangles in the recorded contact windows; signed separation along each local triangle normal.')
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf8');print(worst)
    if not passed:raise ValueError(f'Incomplete or intersecting leaf contacts: {out}')

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--source',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--leaf',type=Path)
    x=cli.parse_args();check(x.source,x.output,x.leaf)
