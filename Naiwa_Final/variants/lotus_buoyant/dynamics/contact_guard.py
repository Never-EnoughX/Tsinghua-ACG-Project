"""Use the indexed surface of the same closed mesh as the renderer.

Only the narrow phase is native. Impulses, material response, split
corrections and time integration remain in the mechanical solver.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from dynamics.support_search import array, library


@lru_cache(maxsize=1)
def surface():
    with np.load(Path(__file__).resolve().parents[1]/'cache/scan_closed.npz') as file:
        faces = file['faces']
        if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or not np.issubdtype(faces.dtype,np.integer)):
            raise ValueError('Expected indexed triangles')
        ids, inv = np.unique(faces, return_inverse=True)
        if ids[0] < 0 or ids[-1] >= len(file['vertices']):
            raise ValueError('Scan face index is out of range')
    return ids, np.ascontiguousarray(inv.reshape(-1, 3), np.int32)


def visible_scan(toy):
    if not hasattr(toy,'leaf_shell_vertices'):
        toy.leaf_shell_vertices = toy.scan[surface()[0]]
    if not hasattr(toy, '_surface64'):
        toy._surface64 = array(toy.leaf_shell_vertices)
    return toy._surface64


def nearest_torso_sample(toy, frog_rotation, frog_position, grid, origin, dx, cutoff):
    scan = visible_scan(toy)
    m = array(toy.rot.T @ frog_rotation)
    shift = array((toy.p - frog_position) @ frog_rotation)
    if (scan.ndim != 2 or scan.shape[1] != 3 or m.shape != (3,3)
            or shift.shape != (3,) or grid.ndim != 3 or min(grid.shape)<2
            or np.shape(origin)!=(3,) or not 0<dx<np.inf or grid.size>=2**31
            or not np.isfinite(m).all() or not np.isfinite(shift).all()
            or not np.isfinite(origin).all() or not np.isfinite(cutoff)):
        raise ValueError('Invalid scan or distance grid')
    sdf = np.ascontiguousarray(grid, dtype=np.float32)
    idx = library(build=True).nearest_torso_vertex(
        scan, len(scan), m, shift, sdf, np.asarray(sdf.shape,np.int32), array(origin), dx, cutoff)
    return scan[idx] if idx >= 0 else None


def minimum_blade_gap(toy, leaf, limit):
    """Minimum material-Z gap clipped above by limit for a one-sided sheet."""
    leaf.shape()
    table = leaf.lookup
    if getattr(leaf,'_bounds_id',-1) != leaf._step_id:
        # The compliant position update may invalidate the conservative tiles.
        heights = leaf.local[leaf.faces,2]
        leaf._tile_top = np.r_[heights.max(axis=1),-np.inf][table.table].max(axis=1)
        leaf._tile_bottom = np.r_[heights.min(axis=1),np.inf][table.table].min(axis=1)
        leaf._bounds_id = leaf._step_id
    local = array(visible_scan(toy) @ (toy.rot.T @ leaf.R) + (toy.p-leaf.hub) @ leaf.R)
    tris = surface()[1]
    blade = array(leaf.local)
    faces = np.ascontiguousarray(leaf.faces, np.int32)
    tiles = np.ascontiguousarray(table.table, np.int32)
    nx,ny = map(int,table.shape)
    if (local.ndim != 2 or local.shape[1] != 3 or blade.ndim != 2 or blade.shape[1] != 3
            or faces.ndim != 2 or faces.shape[1] != 3 or tiles.ndim != 2
            or tiles.shape[0] != nx*ny or leaf._tile_top.shape != (nx*ny,)
            or table.origin.shape != (2,) or not 0<table.step<np.inf
            or not np.isfinite(limit) or not np.isfinite(table.origin).all()
            or not np.isfinite(local).all() or not np.isfinite(blade).all()):
        raise ValueError('Invalid blade lookup or geometry')
    g = library(build=True).blade_scan_gap(
        local,len(local),tris,len(tris),blade,len(blade),faces,len(faces),
        tiles,nx,ny,tiles.shape[1],array(leaf._tile_top),array(table.origin),table.step,limit)
    if not np.isfinite(g):
        raise ValueError('Invalid triangle data in blade collision')
    return g


@lru_cache(maxsize=1)
def scan_edges():
    triangles = surface()[1]
    edges = np.vstack([triangles[:, [0,1]],triangles[:, [1,2]],triangles[:, [2,0]]])
    return np.unique(np.sort(edges,axis=1),axis=0)


def submerged_vertices(world, top):
    """Vertices of the surface clipped to the height of the finite panes."""
    submerged = world[:,2] <= top
    if submerged.all():
        return world
    if not submerged.any():
        return world[:0]
    edge = scan_edges()
    cuts = edge[submerged[edge[:,0]] != submerged[edge[:,1]]]
    a,b = world[cuts[:,0]], world[cuts[:,1]]
    t = (top-a[:,2]) / (b[:,2]-a[:,2])
    return np.vstack([world[submerged], a+t[:,None]*(b-a)])
