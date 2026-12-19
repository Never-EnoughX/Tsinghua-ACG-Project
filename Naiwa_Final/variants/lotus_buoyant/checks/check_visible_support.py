"""Check actual rendered contact geometry independently of the impulse solver.

For a positive impulse on (t-dt,t], measure separation at the *end* of
that step. A rebounding rabbit may already have left the support. Each
measurement uses a subset of the real surface point pairs, hence gives
an upper bound on closest distance. It is not a signed penetration test.
Run checks/check_body_crossings.py and checks/check_leaf_triangles.py for intersections.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.check_body_crossings import frog_mesh
from checks.check_glass import closed_stanford_mesh,rot
from film.lotus_frame_inputs import sha
from rendering.plant_mesh import leaf_shell,tube


def tree(v,f):
    return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)


def separation(scan,points,faces):
    # Reject support triangles completely outside an expanded rabbit box.
    # The remaining set need only contain one close pair for an upper bound.
    lo=scan.min(0)-.04
    hi=scan.max(0)+.04
    ok=np.flatnonzero(np.all((points>=lo)&(points<=hi),axis=1))
    keep=np.zeros(len(points),bool)
    keep[ok]=True
    near=faces[keep[faces].any(axis=1)]
    if not len(near):
        near=faces
    ids,polys=np.unique(near,return_inverse=True)
    p=points[ids]
    bvh=tree(p,polys.reshape(-1,3))
    low=p.min(0)
    high=p.max(0)
    # Visit the low scan points first. The distance to the patch AABB
    # provides a conservative lower bound in each axis.
    lo_id=int(scan[:,2].argmin())
    best=float(bvh.find_nearest(scan[lo_id])[3])
    limit=min(best,.035)+1e-5
    candidates=scan[(scan[:,2]<high[2]+limit)&(scan[:,2]>low[2]-limit)]
    candidates=candidates[np.all((candidates[:,:2]<high[:2]+limit)&
                                   (candidates[:,:2]>low[:2]-limit),axis=1)]
    for v in candidates:
        hit=bvh.find_nearest(v, best)
        if hit[3] is not None:
            best=min(best,float(hit[3]))
    if not np.isfinite(best):raise ValueError('No finite separation')
    return best


def check_shell(leaf,toys,scan,tri):
    # Check the thickened rim and petiole as well as the physical top face.
    scan_tree=tree(scan,tri)
    minimum=scan[tri].reshape(-1,3).min(0)
    maximum=scan[tri].reshape(-1,3).max(0)
    count=0
    overlaps=[]
    for i,top in enumerate(leaf['vertices']):
        active=np.flatnonzero(toys['bunny_visible'][16*i])
        if not len(active):continue
        a,b=leaf_shell(top,leaf['faces'])
        radius=leaf['leaf_stem_radius']
        u,v=tube(leaf['stem'][i],radius if radius.ndim==1 else radius[i])
        data=np.vstack((a,u))
        triangles=np.vstack((b,v+len(a)))
        for j in active:
            offset=toys['bunny_pos'][16*i,j]
            x=(data-offset)@rot(toys['bunny_quat'][16*i,j])/toys['bunny_radius'][j]
            if np.any(x.max(0)<minimum) or np.any(x.min(0)>maximum):continue
            f=x[triangles]
            near=triangles[((f.min(axis=1)<=maximum)&(f.max(axis=1)>=minimum)).all(axis=1)]
            if not len(near):continue
            ids,faces=np.unique(near,return_inverse=True)
            hit=scan_tree.overlap(tree(x[ids],faces.reshape(-1,3)))
            count+=1
            if hit:overlaps.append([i,int(j+1),len(hit)])
    return dict(recorded_states=len(leaf['vertices']),bvh_checks=count,intersections=overlaps)


def stats(rows):
    if not rows:raise ValueError('No active contacts')
    data=np.array([v[1] for v in rows])
    worst=int(np.argmax(data))
    return dict(loaded_steps=len(rows),median_mm=float(np.median(data)),
                p95_mm=float(np.percentile(data,95)),maximum_mm=float(data[worst]),
                peak_step=rows[worst][0])


def check(archive,out):
    contact=HERE/'cache/contact.npz'
    lotus=HERE/'cache/lotus.npz'
    receipt=json.loads((HERE/'results/mechanical_substeps.json').read_text(encoding='utf8'))
    stamp=sha(archive)
    if not (receipt['passed'] and stamp==receipt['substep_sha256']
            and receipt['source_sha256']['contact']==sha(contact) and receipt['source_sha256']['blade']==sha(lotus)):
        raise ValueError('Substep file or simulation does not match the signed geometry inspection')
    with np.load(archive) as z:
        toys={k:z[k] for k in z.files}
    with np.load(lotus) as z:
        leaf={k:z[k] for k in ('leaf_normal_impulse','vertices','faces','stem','leaf_stem_radius')}
    with np.load(contact) as z:
        impulse=z['substep_normal_impulse']
        if not np.allclose(toys['time'][1:],z['substep_time'],rtol=0.,atol=1e-7):
            raise ValueError('Impulse and body samples have different clocks')
    scan,tri=closed_stanford_mesh()
    shell=check_shell(leaf,toys,scan,tri)
    scan=scan[np.unique(tri)]
    xyz,faces,parts,group,belly=frog_mesh()
    skin=xyz[belly].copy()
    rest_z=skin[:,2].copy()
    skin_tri=np.searchsorted(belly,faces[group==parts.index('Belly')])
    feats=[]
    late=[]
    border=[]
    for j in range(5):
        row={'bunny':j+1}
        for key,J in [('leaf',leaf['leaf_normal_impulse']),('belly',impulse)]:
            values=[]
            for k in np.flatnonzero(J[:,j]>0.)+1:
                if not toys['bunny_visible'][k,j]:raise ValueError('Contact while hidden')
                v=scan@rot(toys['bunny_quat'][k,j]).T*toys['bunny_radius'][j]+toys['bunny_pos'][k,j]
                if key=='leaf':
                    gap=separation(v,toys['vertices'][k],toys['faces'])
                else:
                    v=(v-toys['position'][k])@rot(toys['quaternion'][k])
                    skin[:,2]=rest_z+toys['belly_delta_z'][k]
                    patch_gap=gap=separation(v,skin,skin_tri)
                    if patch_gap>.0015:
                        # The contact height field includes the surrounding
                        # yellow skin. A toy rolling onto the flank can
                        # already be clear of the white deformable patch.
                        xyz[belly,2]=skin[:,2]
                        gap=min(gap,separation(v,xyz,faces))
                        border.append(dict(bunny=j+1,step=int(k),patch_mm=patch_gap*1000.,
                                           full_body_mm=gap*1000.))
                rec=(int(k),gap*1000.)
                values.append(rec)
                if j==4 and key=='belly' and (float(toys['time'][k])+6)/.8>=19.5:
                    late.append((int(k),patch_gap*1000.))
            row[key]=stats(values)
        print('Loaded contact',row,flush=True)
        feats.append(row)
    settled=stats(late)
    passed=not shell['intersections'] and settled['maximum_mm']<3. and all(
        row['leaf']['maximum_mm']<3. and row['belly']['maximum_mm']<6. for row in feats)
    report=dict(passed=passed,source_sha256=stamp,contact_sha256=sha(contact),leaf_sha256=sha(lotus),
                scan_sha256=sha(HERE/'cache/scan_closed.npz'),indexed_vertices=len(scan),
                rendered_leaf_and_stem=shell,loaded_contacts=feats,settled_fifth=settled,border_review=border,
                scope='Upper bounds on the distance from indexed scan vertices to the blade or character triangles after each positive normal impulse. Rebound can already separate surfaces. Beyond 1.5 mm from the white elastic patch, also test the surrounding body. Settled uses the elastic patch alone from playback 19.5 s at 384 Hz. Additional test of the thickened leaf with petiole at 24 Hz.')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(shell,settled)
    if not passed:raise ValueError('Contact gap or visual blade intersection detected')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'results/visible_support.json')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    check(a.archive,a.out)
