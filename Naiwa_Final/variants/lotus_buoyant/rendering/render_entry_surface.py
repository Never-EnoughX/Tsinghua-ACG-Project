"""Render the revised tank optics and tracked free droplets from the cached solve."""
from pathlib import Path

import bpy
import numpy as np


from rendering import render_entry_base as base


def wall_profile(vertices,faces,axis,limit,along,incident):
    # The isosurface can have several boundary segments at one coordinate
    # when a splash folds back. Only the bulk liquid meets the viewing pane.
    on=np.abs(vertices[:,axis]-limit)<.006
    fs=faces[np.count_nonzero(on[faces],axis=1)>=2]
    sides=np.concatenate((fs[:,[0,1]],fs[:,[1,2]],fs[:,[2,0]]))
    sides=sides[on[sides].all(axis=1)]
    pairs,counts=np.unique(np.sort(sides,axis=1),axis=0,return_counts=True)
    edges=vertices[pairs[counts==1]]
    samples=[[] for _ in along]
    for a,b in edges:
        lo,hi=a[1-axis],b[1-axis]
        if abs(hi-lo)<1.e-8:
            continue
        low,high=sorted((lo,hi))
        beg=along.searchsorted(low-.00005)
        end=along.searchsorted(high+.00005,side="right")
        for i in range(beg,min(end,len(along))):
            u=np.clip((along[i]-lo)/(hi-lo),0,1)
            samples[i].append(float(a[2]+u*(b[2]-a[2])))
    z=np.array([min(candidates,key=lambda q:abs(q-reference)) if candidates else np.nan
               for candidates,reference in zip(samples,incident)])
    covered=np.isfinite(z)
    if np.count_nonzero(covered)<.80*len(z):
        raise ValueError(f"Perimeter misses the moving waterline along axis {axis}")
    z[~covered]=np.interp(along[~covered],along[covered],z[covered])
    return z

def tracked_drops(template,cache,material):
    points,r=cache["drops"],cache["radii"]
    if not len(points):
        return None
    if "drop_axis" not in cache:
        return base.droplets(template,points,r,material)
    v,f=template
    axes=np.asarray(cache["drop_axis"],dtype=np.float32)
    axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1e-6)
    aspect=np.asarray(cache["drop_aspect"],dtype=np.float32)
    long=r*aspect**(2/3)
    short=r*aspect**(-1/3)
    stretch=(v@axes.T).T[:,:,None]*axes[:,None,:]
    coords=points[:,None,:]+short[:,None,None]*v+(long-short)[:,None,None]*stretch
    triangles=f[None,:,:]+(len(v)*np.arange(len(points),dtype=np.int32))[:,None,None]
    return base.triangles("Detached droplets",coords.reshape(-1,3),triangles.reshape(-1,3),material)


def configure_final(scene):
    scene.cycles.seed=0
    scene.cycles.use_animated_seed=False
    scene.cycles.adaptive_min_samples=10
    scene.cycles.sample_clamp_indirect=3.
    scene.cycles.caustics_reflective=False
    scene.cycles.caustics_refractive=False
    # Soft skylight already supplies the specular pattern. The small direct
    # sun disc otherwise turns moving surface normals into isolated white flashes.
    sun=bpy.data.objects["Sun through studio"]
    sun.visible_glossy=False
    sun.visible_transmission=False
