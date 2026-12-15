"""Measure water, spray and freeboard at each physical tank boundary."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from itertools import product
from tank_bounds import RIM_HEIGHT, GLASS_THICKNESS, BOTTOM_GLASS_THICKNESS, GALLERY_FLOOR


HERE=Path(__file__).resolve().parent


def min_box_metric(center,metric,low,high):
    """Minimum squared ellipsoid radius in an axis-aligned physical wall slab."""
    low,high=np.asarray(low)-center,np.asarray(high)-center
    best=np.inf
    for state in product((-1,0,1),repeat=3):
        state=np.array(state)
        fixed=state!=0; free=~fixed; x=np.zeros(3)
        x[state<0]=low[state<0];x[state>0]=high[state>0]
        if np.any(free):
            x[free]=np.linalg.solve(metric[np.ix_(free,free)],-(metric[np.ix_(free,fixed)]@x[fixed]))
        if np.all(x>=low-1e-12) and np.all(x<=high+1e-12):
            best=min(best,float(x@metric@x))
    return best


def audit(cache,minimum_window_top):
    manifest_path=cache/"manifest.json"
    m=json.loads(manifest_path.read_text(encoding="utf8"))
    half=np.asarray(m["tank_half_extents"])
    floor=float(m["bottom"])
    band=1.6*float(m["dx"])
    summary_file=HERE/"results/viewing_tank_check.json"
    signature=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ordered=list(dict.fromkeys(row["file"] for row in m["frames"]))
    geometry_hash=hashlib.sha256()
    for name in ordered:
        with (cache/name).open("rb") as f:
            geometry_hash.update(name.encode())
            geometry_hash.update(hashlib.file_digest(f,"sha256").digest())
    geometry_signature=geometry_hash.hexdigest()
    if summary_file.is_file():
        previous=json.loads(summary_file.read_text(encoding="utf8"))
        if (previous.get("manifest_sha256")==signature
                and previous.get("surface_set_sha256")==geometry_signature
                and previous.get("minimum_window_top")==minimum_window_top):
            return previous
    limits=m.get("particle_boundary_limits")
    if limits is None:
        raise ValueError("Final simulation must supply the all-substep particle boundary limits")
    names=("west","east","south","north","SW","SE","NW","NE")
    skin_peaks={n:float("-inf") for n in names}
    drop_peaks={n:None for n in names}
    min_room=np.full(3,np.inf)
    floor_room=np.inf
    surface_overrun=0.
    rear_top=RIM_HEIGHT
    thickness=GLASS_THICKNESS
    counted_external=0
    grounded=np.inf
    hits=[]
    west,east=half[0],half[0];south,north=half[1],half[1]
    top=RIM_HEIGHT; lower=floor-BOTTOM_GLASS_THICKNESS
    # The two lateral slabs include their outer corners. The end slabs
    # end at the inside x limits; the union exactly equals the glass rim.
    slabs=[("west",(-west-thickness,-south-thickness,lower),(-west,north+thickness,top)),
           ("east",(east,-south-thickness,lower),(east+thickness,north+thickness,top)),
           ("south",(-west,-south-thickness,lower),(east,-south,top)),
           ("north",(-west,north,lower),(east,north+thickness,top)),
           ("base",(-west-thickness,-south-thickness,lower),(east+thickness,north+thickness,floor))]
    for sx,sy in product((-1,1),repeat=2):
        outer=([sx*(west+thickness),sy*(south+thickness)])
        far=(np.asarray(outer)-[sx*.15,sy*.15]).tolist()
        lo=np.minimum(outer,far).tolist(); hi=np.maximum(outer,far).tolist()
        slabs.append((f"clear support {sx},{sy}",[*lo,GALLERY_FLOOR],[*hi,lower]))
    for name in ordered:
        with np.load(cache/name,allow_pickle=False) as wet:
            v=wet["vertices"]
            p=wet["drops"]
            r=wet["radii"]
            if len(r):
                axis=wet["drop_axis"] if "drop_axis" in wet else np.zeros_like(p)
                aspect=wet["drop_aspect"] if "drop_aspect" in wet else np.ones(len(r))
                centreline=axis/np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-8)
                length=r*aspect**(2/3); width=r*aspect**(-1/3)
                support=np.sqrt(width[:,None]**2+(length**2-width**2)[:,None]*centreline**2)
                room=half-np.abs(p[:,:2])-support[:,:2]
                exterior=wet["drop_external"] if "drop_external" in wet else np.zeros(len(r),bool)
                interior=~exterior
                if np.any(interior):
                    min_room=np.minimum(min_room,[*room[interior].min(axis=0),
                           float(np.min((p[:,2]-support[:,2]-floor)[interior]))])
                if np.count_nonzero(exterior):
                    counted_external+=int(exterior.sum())
                    grounded=min(grounded,float(np.min((p[:,2]-support[:,2]-GALLERY_FLOOR)[exterior])))
                for side,slab_lo,slab_hi in slabs:
                    candidates=np.flatnonzero(np.all(p+support>slab_lo,axis=1)&np.all(p-support<slab_hi,axis=1))
                    for index in candidates:
                        n=centreline[index]
                        metric=np.eye(3)/width[index]**2+(1/length[index]**2-1/width[index]**2)*np.outer(n,n)
                        squared=min_box_metric(p[index],metric,slab_lo,slab_hi)
                        if squared<(1-.00025/max(float(length[index]),1e-7))**2:
                            hits.append([name,side,int(wet["drop_id"][index]),squared])
            else:
                support=np.zeros_like(p)
            floor_room=min(floor_room,float(v[:,2].min()-floor))
            surface_overrun=max(surface_overrun,float(np.max(np.abs(v[:,:2])-half)))
            near_v=[];near_p=[]
            for i in range(2):
                for sign in (-1,1):
                    near_v.append(half[i]-sign*v[:,i]<=band)
                    near_p.append(half[i]-sign*p[:,i]-support[:,i]<=band)
            near_v.extend([near_v[0]&near_v[2],near_v[1]&near_v[2],
                           near_v[0]&near_v[3],near_v[1]&near_v[3]])
            near_p.extend([near_p[0]&near_p[2],near_p[1]&near_p[2],
                           near_p[0]&near_p[3],near_p[1]&near_p[3]])
            for label,a,b in zip(names,near_v,near_p):
                if np.any(a):
                    skin_peaks[label]=max(skin_peaks[label],float(v[a,2].max()))
                if np.any(b):
                    top=float(np.max(p[b,2]+support[b,2]))
                    drop_peaks[label]=top if drop_peaks[label] is None else max(top,drop_peaks[label])
    combined={k:max(float(limits[k+"_max_z"]),skin_peaks[k],
                    -np.inf if drop_peaks[k] is None else drop_peaks[k]) for k in names}
    back_top=rear_top
    window_top=minimum_window_top
    tops=(back_top,window_top,back_top,window_top,back_top,min(back_top,window_top),
          min(back_top,window_top),window_top)
    freeboard={key:float(top-combined[key]) for key,top in zip(names,tops)}
    result=dict(manifest_sha256=signature,surface_set_sha256=geometry_signature,minimum_window_top=minimum_window_top,
                source=manifest_path.name,near_wall_band=band,floor=floor,
                half_extent=half.tolist(),glass_rim_z_all_sides=back_top,
                viewing_window_top_z=window_top,marker_substep_peaks=limits,
                triangle_vertex_peak_z=skin_peaks,detached_ellipsoid_peak_z=drop_peaks,
                all_sources_peak_z=combined,
                signed_rim_height_minus_nearby_spray_peak=freeboard,
                note="Negative heights denote spray above a finite rim. Separate ellipsoid/slab tests detect intersection with any of the four glass panes, the bottom, and conservative glass-foot bounds.",
                actual_visible_ellipsoid_solid_slab_overlaps=hits,
                exterior_rigid_droplet_frame_samples=counted_external,
                minimum_external_droplet_clearance_above_ground=grounded if np.isfinite(grounded) else None,
                raw_reconstruction_max_wall_overrun=surface_overrun,
                min_free_surface_above_floor=floor_room,
                min_separated_drop_clearance_xyz=min_room.tolist())
    if hits or min_room[-1]<-.00025 or grounded<-.00025 or surface_overrun>.008 or floor_room<-.002:
        raise ValueError(f"Rendered medium intersects the tangible contents of the observation tank: {result}")
    summary_file.parent.mkdir(exist_ok=True)
    summary_file.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=HERE/"cache/water_low")
    args=p.parse_args()
    from entry_camera import TOP_WINDOW
    print(json.dumps(audit(args.cache,TOP_WINDOW),indent=2))
