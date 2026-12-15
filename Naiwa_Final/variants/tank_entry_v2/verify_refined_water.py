"""Audit the surface and spray used by the revised clip, against the first clip."""
import hashlib
import json
from pathlib import Path

import numpy as np

from refine_surface import HERE, ORIGINAL, OUT


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify():
    old = json.loads((ORIGINAL/'manifest.json').read_text(encoding='utf8'))
    new = json.loads((OUT/'manifest.json').read_text(encoding='utf8'))
    if len(old['frames']) != len(new['frames']):
        raise ValueError('Mismatched frame count')
    files = ('body_coupled.npz', 'water_gauges.npz')
    if any(digest(ORIGINAL/n) != digest(OUT/n) for n in files):
        raise ValueError('Body motion or solved water changed')
    with np.load(OUT/'body_coupled.npz') as body:
        pos = body['position']
    ids = {}
    rows = []
    smallest_gap = np.inf
    max_aspect = 1.
    peak_drops = 0
    nearwall = 0
    for f, (base, result) in enumerate(zip(old['frames'], new['frames'])):
        with np.load(ORIGINAL/base['file']) as source, np.load(OUT/result['file']) as derived:
            a, b = source['vertices'], derived['vertices']
            if not np.isfinite(b).all() or not np.array_equal(source['faces'],derived['faces']) or not np.array_equal(a[:,:2], b[:,:2]):
                raise ValueError(f'Inconsistent mesh topology at {f}')
            xyz, r, axes, aspect, labels = [derived[key] for key in ('drops','radii','drop_axis','drop_aspect','drop_id')]
            if not np.isfinite(xyz).all() or not (r>0).all() or not np.allclose(np.linalg.norm(axes,axis=1),1.,atol=2e-5):
                raise ValueError(f'Invalid spray at {f}')
            if not np.all((aspect>=.99999)&(aspect<=2.201)) or len(set(labels))!=len(r):
                raise ValueError(f'Invalid ellipsoid or duplicate track ID at {f}')
            if len(r):
                # Actual wall separation after accounting for elongated shapes.
                major = r * aspect**(2/3)
                minor = r * aspect**(-1/3)
                projected = np.sqrt(minor[:,None]**2 + (major**2-minor**2)[:,None] * axes[:,:2]**2)
                distance = np.asarray(new['tank_half_extents']) - np.abs(xyz[:,:2])
                smallest_gap = min(smallest_gap, float(np.min(distance - projected)))
                nearwall += int((np.min(distance,axis=1)<.08).sum())
                max_aspect = max(max_aspect,float(aspect.max()))
                peak_drops = max(peak_drops,len(r))
                for track in labels:
                    ids.setdefault(int(track),[]).append(f)
            x, y = pos[f,:2]
            left = (a[:,0]<x-.15)&(a[:,0]>x-1.4)&(np.abs(a[:,1]-y)<1.)
            right = (a[:,0]>x+.15)&(a[:,0]<x+1.4)&(np.abs(a[:,1]-y)<1.)
            wall = np.isclose(a[:,0],new['tank_half_extents'][0],atol=.003)
            q = lambda v,mask,t: float(np.quantile(v[mask,2],t))
            rows.append(dict(frame=f,time=base['time'],walls=[q(a,wall,.95),q(b,wall,.95)],
                             left=[q(a,left,.97),q(b,left,.97)],right=[q(a,right,.97),q(b,right,.97)]))
    lengths = np.array([len(t) for t in ids.values()])
    if lengths.min()<4 or any(t[-1]-t[0]+1!=len(t) for t in ids.values()):
        raise ValueError('Short or discontinuous visible drop tracks')
    if smallest_gap < -1e-5: raise ValueError(f'Drawn droplets penetrate a tank wall: {smallest_gap:.5f}')
    note = new['surface_and_spray_revision'].copy()
    note.update(passed=True, frame_count=len(rows), peak_simultaneous_drops=peak_drops,
                minimum_droplet_wall_clearance=smallest_gap, maximum_drop_aspect=max_aspect,
                visible_nearwall=nearwall, peak_wall_q95_old_new=np.max([r['walls'] for r in rows],axis=0).tolist(),
                original_and_updated_crown_at_1_125_s=rows[27], notes='Wall proximity counts are observations across frames inside a 0.08 scene-unit strip. They are not counts of unique physical droplets.',
                body_cache_sha256=digest(OUT/files[0]), water_gauges_sha256=digest(OUT/files[1]))
    folder = HERE/'results'; folder.mkdir(exist_ok=True)
    (folder/'water_reconstruction_check.json').write_text(json.dumps(note,indent=2), encoding='utf8')
    print(json.dumps(note,indent=2))


if __name__=='__main__':
    verify()
