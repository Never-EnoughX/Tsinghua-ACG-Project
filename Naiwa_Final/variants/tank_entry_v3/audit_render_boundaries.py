"""Check displayed liquid against the original OBJ independently of the simulation SDF.

Run in Blender's background Python. The main liquid mesh, droplet extents,
walls, floor and corners are measured in the coordinates used by the renderer.
"""
import argparse
import json
from pathlib import Path
import sys

from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np


HERE = Path(__file__).resolve().parent
DIRECTIONS = [Vector(v).normalized() for v in ((.91,.32,.19),(-.22,.96,.35),(.18,-.28,.98))]
REGIONS = ('legs_feet','head','side_limbs','torso_belly')


def read_obj(path):
    points, faces = [], []
    for line in path.read_text(encoding='utf8').splitlines():
        if line.startswith('v '):
            x, y, z = (float(n) for n in line.split()[1:4])
            points.append((x, y-1.585, z))
        elif line.startswith('f '):
            faces.append(tuple(int(n.split('/')[0])-1 for n in line.split()[1:]))
    return np.asarray(points), BVHTree.FromPolygons(points, faces, epsilon=0.)


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(w*y+x*z)],
                     [2*(w*z+x*y), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def inside_actual(bvh, point):
    # Each ray sums oriented intersections. Overlapping modeled components
    # are solid even when they contain an even number of intersections.
    votes = 0
    for d in DIRECTIONS:
        start = Vector(point)
        winding = 0
        for _ in range(40):
            p, normal, face, _ = bvh.ray_cast(start, d, 8.)
            if face is None:
                break
            cos = normal.dot(d)
            if abs(cos) > 1e-5:
                winding += 1 if cos > 0 else -1
            start = p + d*0.000015
        votes += winding != 0
    return votes >= 2


def region_index(v):
    return np.select((v[:,1] < -.68, v[:,1] > .72, np.abs(v[:,0]) > .58), (0,1,2), default=3)


def check_near_skin(bvh, pts, store, budget, tol, sample_time, kind):
    regions = region_index(pts)
    for i, name in enumerate(REGIONS):
        local = pts[regions == i]
        if len(local) > budget:
            local = local[np.linspace(0,len(local)-1,budget,dtype=int)]
        counters = store[name]
        counters['probes'] += len(local)
        for p in local:
            v = Vector(p)
            surface, normal, _, dist = bvh.find_nearest(v)
            if dist < .015:
                counters['within_0.015_of_skin'] += 1
            # The exact nearest rendered triangle gives depth; three oblique
            # oriented rays confirm the sign for possible interior points.
            if dist <= .00005 or (v-surface).dot(normal) >= 0 or not inside_actual(bvh, p):
                continue
            if dist > counters['max_confirmed_depth']:
                counters['max_confirmed_depth'] = float(dist)
                counters['deepest_probe'] = dict(time=float(sample_time),kind=kind,local_position=p.tolist())
            counters['inside_beyond_tolerance'] += dist > tol


def droplet_probes(centers, axes, long, short):
    # Exact extrema of the ellipsoid in the six world-axis directions and
    # the two elongated tips, which may be oblique to all three axes.
    points = [centers]
    for direction in np.eye(3):
        projected = (axes @ direction)[:, None]
        numerator = short[:, None]**2*direction + (long**2-short**2)[:, None]*projected*axes
        offsets = numerator / np.sqrt(short[:, None]**2 + (long**2-short**2)[:, None]*projected**2)
        points.extend((centers+offsets, centers-offsets))
    points.extend((centers+long[:, None]*axes, centers-long[:, None]*axes))
    return np.concatenate(points)


def audit_overflow(cache, meta):
    tops = meta.get('wall_tops')
    if tops is None:
        return None
    labels = ('west', 'east', 'south', 'north')
    half = np.asarray(meta['tank_half_extents'])
    with np.load(cache/'overflow.npz') as d:
        ids, sides, events = d['ids'], d['side'], d['events']
        r, floor = float(d['marker_radius']), float(d['gallery_floor'])
    if len(np.unique(ids)) != len(ids) or not np.isfinite(events).all() or not np.all(np.isin(sides,[1,2,3,4])):
        raise ValueError('Invalid or duplicate exit events')
    if len(events) != meta['escaped_markers'] or len(events) != len(ids):
        raise ValueError('Mismatch between outflow manifest and unique events')
    boundaries = {}
    for i,label in enumerate(labels):
        rows = events[sides == i+1]
        if not len(rows):
            boundaries[label] = {'count':0}
            continue
        axis, sign = i//2, (-1,1)[i%2]
        error = np.max(abs(rows[:,axis+1]-sign*half[axis]))
        clearance = np.min(rows[:,3]-tops[label]-r)
        outward_speed = np.min(sign*rows[:,4+axis])
        if error > .001 or clearance < -.0002 or outward_speed < -.0001:
            raise ValueError(f'Invalid {label} rim crossing {error}, {clearance}, {outward_speed}')
        boundaries[label] = dict(count=len(rows),min_clearance_over_rim=float(clearance),
                                 max_event_plane_error=float(error),minimum_outward_speed=float(outward_speed))
    return dict(exterior_floor=floor,marker_sphere_radius=r,unique_exits=len(ids),
                fraction_of_all_markers=len(ids)/meta['particles'],walls=boundaries)


def audit(cache, output, tol=.006, budget=500, stride=1):
    meta = json.loads((cache/'manifest.json').read_text(encoding='utf8'))
    source = HERE.parents[1]/'assets/naiwa/Naiwa.obj'
    obj, bvh = read_obj(source)
    with np.load(cache/'body_coupled.npz', allow_pickle=False) as body:
        times, positions, rotations = (body[k].copy() for k in ('time','position','quaternion'))
    with np.load(cache/'water_gauges.npz', allow_pickle=False) as water:
        gt, gauge = water['time'].copy(), water['height'].copy()
    half = np.asarray(meta['tank_half_extents']); floor = float(meta['bottom'])
    limit = np.array([half[0], half[1]])
    rawlo, rawhi = obj.min(axis=0)-.045, obj.max(axis=0)+.045
    store = {
        r:{'probes':0,'within_0.015_of_skin':0,'max_confirmed_depth':0.,'inside_beyond_tolerance':0} for r in REGIONS}
    extents = {'body_min_floor_clearance':float('inf'),'body_min_side_clearance':[float('inf')]*4,
               'surface_min_floor_clearance':float('inf'),'surface_max_side_overrun':[0.]*4,
               'free_drops_min_floor_clearance':None,'free_drops_max_side_overrun':[0.]*4,
               'exterior_drop_observations':0,'exterior_min_gallery_clearance':None,
               'wall_contact_surface_max_z':[None]*4,'corner_surface_max_z':[None]*4}
    floor_clearance, side_clearance = [], []
    wall_peak=np.full(4,-np.inf); corner_peak=np.full(4,-np.inf)
    surface_side=np.zeros(4); drops_side=np.zeros(4)
    corner_xy=np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*half
    checked=0; peak_sheet=-np.inf; peak_drops=-np.inf
    for row in meta['frames'][::stride]:
        t=float(row['time']); idx=int(np.argmin(abs(times-t))); checked+=1
        if abs(times[idx]-t)>.0001 or abs(gt[idx]-t)>.0001:
            raise ValueError(f'Liquid and body clocks disagree at {t}')
        R=rotation(rotations[idx]); pos=positions[idx]
        skin=obj@R.T+pos; lo,hi=skin.min(axis=0),skin.max(axis=0)
        floor_clearance.append(float(lo[2]-floor)); side_clearance.append((half[0]-hi[0],half[0]+lo[0],half[1]-hi[1],half[1]+lo[1]))
        with np.load(cache/row['file'], allow_pickle=False) as mesh:
            v,f,d,r=(mesh[k] for k in ('vertices','faces','drops','radii'))
            if not (np.isfinite(v).all() and len(f) and f.min()>=0 and f.max()<len(v) and np.isfinite(d).all() and np.all(r>0)):
                raise ValueError(f'Invalid rendered geometry in {row["file"]}')
            lo,hi=v.min(axis=0),v.max(axis=0)
            surface_side=np.maximum(surface_side,[hi[0]-half[0],-half[0]-lo[0],hi[1]-half[1],-half[1]-lo[1]])
            extents['surface_min_floor_clearance']=min(extents['surface_min_floor_clearance'],float(lo[2]-floor));peak_sheet=max(peak_sheet,hi[2])
            for w,(axis,sgn) in enumerate(((0,1),(0,-1),(1,1),(1,-1))):
                edge=np.abs(v[:,axis]-sgn*half[axis])<.006
                if edge.any(): wall_peak[w]=max(wall_peak[w],v[edge,2].max())
            for k,corner in enumerate(corner_xy):
                near=np.all(abs(v[:,:2]-corner)<.075,axis=1)
                if near.any(): corner_peak[k]=max(corner_peak[k],v[near,2].max())
            local=(v-pos)@R
            near=np.all((local>=rawlo)&(local<=rawhi),axis=1)
            check_near_skin(bvh,local[near],store,budget,tol,t,'water_vertex')
            selected=f[np.any(near[f],axis=1)]
            if len(selected):
                centers=local[selected].mean(axis=1)
                check_near_skin(bvh,centers,store,budget,tol,t,'water_face_center')
            if len(r):
                axes=mesh['drop_axis'] if 'drop_axis' in mesh else np.broadcast_to([0,0,1.],d.shape)
                a=mesh['drop_aspect'] if 'drop_aspect' in mesh else np.ones(len(r))
                long=r*a**(2/3); short=r*a**(-1/3)
                radius3=np.sqrt(short[:,None]**2+(long[:,None]**2-short[:,None]**2)*axes**2)
                external=mesh['drop_external'].astype(bool) if 'drop_external' in mesh else np.zeros(len(d),bool)
                if np.any(~external):
                    dlo,dhi=(d-radius3)[~external].min(axis=0),(d+radius3)[~external].max(axis=0)
                    drops_side=np.maximum(drops_side,[dhi[0]-half[0],-half[0]-dlo[0],dhi[1]-half[1],-half[1]-dlo[1]])
                    gap=float(dlo[2]-floor)
                    old=extents['free_drops_min_floor_clearance']
                    extents['free_drops_min_floor_clearance']=gap if old is None else min(old,gap)
                if np.any(external):
                    extents['exterior_drop_observations']+=int(external.sum())
                    with np.load(cache/'overflow.npz') as event_log:
                        gallery=float(event_log['gallery_floor'])
                    gap=float((d-radius3)[external,2].min()-gallery)
                    old=extents['exterior_min_gallery_clearance']
                    extents['exterior_min_gallery_clearance']=gap if old is None else min(gap,old)
                peak_drops=max(peak_drops,float((d+radius3)[:,2].max()))
                dl=(droplet_probes(d,axes,long,short)-pos)@R
                mask=np.all((dl>=rawlo)&(dl<=rawhi),axis=1)
                check_near_skin(bvh,dl[mask],store,budget,tol,t,'droplet_probe')
    extents.update(body_min_floor_clearance=min(floor_clearance),body_min_side_clearance=np.min(side_clearance,axis=0).tolist(),
                   surface_max_side_overrun=surface_side.tolist(),free_drops_max_side_overrun=drops_side.tolist(),
                   wall_contact_surface_max_z=[float(x) if np.isfinite(x) else None for x in wall_peak],
                   corner_surface_max_z=[float(x) if np.isfinite(x) else None for x in corner_peak],
                   peak_liquid_mesh_z=float(peak_sheet),peak_free_drop_z=float(peak_drops) if np.isfinite(peak_drops) else None)
    result={'samples':checked,'obstacle_vertices':len(obj),'water_gauge_shape':list(gauge.shape),'tank_half_extents':limit.tolist(),
            'tank_floor':floor,'order_walls':['+x','-x','+y','-y'],'order_corners':['+x+y','-x+y','-x-y','+x-y'],
            'sample_budget_per_part_and_probe_type_per_frame':budget,'depth_tolerance':tol,'mesh_probe':store, 'domain':extents,
            'scope':'All exported skin vertices, water vertices and free-drop bounding extents for tank clearances. Stratified liquid vertices and triangle centroids, and near-body drop centers and ellipsoid extremities for skin penetration. Exact nearest OBJ polygon and oriented ray winding for suspect interior points. Physical contacts and sub-tolerance grazing are allowed.'}
    if meta.get('wall_tops'):
        result['escaped_marker_audit'] = audit_overflow(cache,meta)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('samples','mesh_probe','domain')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=HERE/'cache/water_low');p.add_argument('--output',type=Path,default=HERE/'results/render_boundaries.json')
    p.add_argument('--stride',type=int,default=1);p.add_argument('--samples',type=int,default=500);p.add_argument('--tolerance',type=float,default=.006)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    audit(a.cache,a.output,a.tolerance,a.samples,a.stride)
