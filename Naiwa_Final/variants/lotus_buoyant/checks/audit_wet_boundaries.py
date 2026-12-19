"""Cross-check both optical archives against the moving OBJ, tank and floor."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import numpy as np
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.audit_render_boundaries import check_near_skin,droplet_probes,REGIONS,rotation
from film.lotus_frame_inputs import sha
from geometry.refine_water_contact import load_topology
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,GALLERY_FLOOR,RIM_HEIGHT


def chamber(vertices):
    """Positive inside, negative outside. The rim is open."""
    half=np.array([HALF_X,HALF_Y])
    return float(min(np.min(half-np.max(abs(vertices[:,:2]),axis=0)),vertices[:,2].min()-float(BOTTOM)))


def drop_chamber(probes):
    """An entire ellipsoid must fit inside the tank or clear its finite upper rim."""
    p=probes.reshape(9,-1,3)
    sides=np.min(np.array([HALF_X,HALF_Y])-np.max(abs(p[:,:,:2]),axis=0),axis=1)
    bottom=p[:,:,2].min(axis=0)
    return float(np.minimum(bottom-BOTTOM,np.maximum(sides,bottom-RIM_HEIGHT)).min())


def mesh_ok(points,faces):
    return (points.ndim==2 and points.shape[1]==3 and faces.ndim==2 and faces.shape[1]==3 and
            len(faces)>0 and faces.min()>=0 and faces.max()<len(points) and np.isfinite(points).all())


def water(root,section,budget,tolerance,entries):
    folder=root/'cache'/section
    entry=section=='entry_water'
    track=folder/'body_coupled.npz' if entry else root/'cache/contact.npz'
    expected=145 if entry else 325
    with np.load(track) as z:
        stamps,pos,quat=[z[k] for k in ('time','position','quaternion')]
        deform=None if entry else z['belly_delta']
    if not np.allclose(stamps,np.arange(expected)/24.,atol=1e-6,rtol=0):
        raise ValueError('Incorrect physical clock')
    rest,belly,faces=load_topology()
    skin=rest.copy()
    bvh=BVHTree.FromPolygons(skin.tolist(),faces,epsilon=0.)
    counters={name:{'probes':0,'within_0.015_of_skin':0,'max_confirmed_depth':0.,'inside_beyond_tolerance':0}
              for name in REGIONS}
    lines=np.full(4,np.iinfo(np.int32).max)
    totals=dict(surface_vertices=0,triangles=0,drop_observations=0,shared_glass_vertices=0)
    stats={}
    def worst(key,value,step):
        if key not in stats or value<stats[key]['clearance_m']:
            stats[key]=dict(clearance_m=float(value),sample=step)
    shared=0.
    for i,stamp in enumerate(stamps):
        file=folder/f'F{i:04d}.npz'
        if sha(file)!=entries[section][file.name]:raise ValueError(f'Wrong mesh {file}')
        if not entry:
            skin[belly]=rest[belly]+deform[i]
            bvh=BVHTree.FromPolygons(skin.tolist(),faces,epsilon=0.)
        r=rotation(quat[i])
        worst('character_to_glass',chamber(skin@r.T+pos[i]),i)
        lo,hi=skin.min(0)-.002,skin.max(0)+.002
        with np.load(file) as z:
            v,f,w,t,link,edges=[z[key] for key in ('vertices','faces','wall_vertices','wall_faces',
                                                    'wall_top_index','wall_contact_edges')]
            if not (mesh_ok(v,f) and mesh_ok(w,t) and len(link)==len(w) and
                    link.min()>=-1 and link.max()<len(v) and len(edges)==4 and min(edges)>0):
                raise ValueError(f'Broken glass or surface geometry in {file}')
            mask=link>=0
            delta=np.linalg.norm(w[mask]-v[link[mask]],axis=1)
            shared=max(shared,float(delta.max()))
            lines=np.minimum(lines,edges)
            totals['shared_glass_vertices']+=int(mask.sum())
            totals['surface_vertices']+=len(v)
            totals['triangles']+=len(f)
            worst('free_surface_to_glass',chamber(v.astype(float)),i)
            local=(v-pos[i])@r
            near=np.all((local>=lo)&(local<=hi),axis=1)
            check_near_skin(bvh,local[near],counters,budget,tolerance,stamp,'surface_vertex')
            selected=f[near[f].any(axis=1)]
            if len(selected):
                check_near_skin(bvh,local[selected].mean(1),counters,budget,tolerance,stamp,'triangle_centroid')
            centers,radii,axes,stretch,outer,physical=[z[key] for key in
                ('drops','radii','drop_axis','drop_aspect','drop_external','drop_physical')]
            if len(centers):
                if not (np.isfinite(centers).all() and np.isfinite(axes).all() and
                        np.isfinite(radii).all() and np.isfinite(stretch).all() and np.all(radii>0) and
                        np.all(stretch>0) and np.all(physical) and
                        np.allclose(np.linalg.norm(axes,axis=1),1.,atol=1e-5,rtol=0)):
                    raise ValueError(f'Invalid measured spray geometry at {file}')
                totals['drop_observations']+=len(centers)
                probes=droplet_probes(centers,axes,radii*stretch**(2/3),radii*stretch**(-1/3))
                out=np.tile(outer.astype(bool),9)
                if (~out).any():worst('spray_to_glass',drop_chamber(probes[~out].astype(float)),i)
                if out.any():worst('external_to_floor',probes[out,2].min()-GALLERY_FLOOR,i)
                probes=(probes-pos[i])@r
                near=np.all((probes>=lo)&(probes<=hi),axis=1)
                check_near_skin(bvh,probes[near],counters,budget,tolerance,stamp,'spray')
        if i%48==0:print(section,'checked',i,flush=True)
    passed=bool(shared<1e-6 and all(r['clearance_m']>=-1e-6 for r in stats.values())
                and not any(r['inside_beyond_tolerance'] for r in counters.values()))
    return dict(passed=passed,states=expected,source_sha256=sha(track),manifest_sha256=sha(folder/'manifest.json'),
                counts=totals,boundary_worst=stats,minimum_contact_edges=lines.tolist(),
                maximum_shared_vertex_gap_m=shared,body_probes=counters)


def audit(out,budget):
    if budget<1:raise ValueError('Choose a positive sample count')
    tolerance=.006
    archive=HERE/'results/optical_hashes.json'
    entries=json.loads(archive.read_text(encoding='utf8'))
    data={d:water(HERE,d,budget,tolerance,entries) for d in ['entry_water','water']}
    passed=all(v['passed'] for v in data.values())
    result=dict(passed=passed,tolerance_m=tolerance,per_region_per_type_per_state=budget,
                source_sha256=sha(archive),sections=data,
                scope='All surface and character vertices checked against four sides and bottom. Wall indices checked at every state. Exact ellipsoid coordinate extrema bound the spray against the finite rim, tank and exterior floor. Stratified near-body sampling with closest triangles and oriented winding, using actual belly deformation. Shared endpoint included in each section.')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    for sec,row in data.items():print(sec,row['boundary_worst'],{n:t['max_confirmed_depth'] for n,t in row['body_probes'].items()})
    if not passed:raise ValueError(f'Investigate recorded boundary exceptions in {out}')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HERE/'results/wet_boundaries.json')
    ap.add_argument('--samples',type=int,default=1000)
    args=ap.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    audit(args.out,args.samples)
