"""Measure water next to the outer skin directly from 3D FLIP marker density."""
import argparse
import json
from pathlib import Path

import numpy as np

from entry_camera import rotate
from wet_skin import Skin, interp


HERE = Path(__file__).resolve().parent


def measure(cache, output):
    folder = cache / '.density'
    meta = json.loads((folder/'run.json').read_text(encoding='utf8'))
    frames = json.loads((folder/'frames.json').read_text(encoding='utf8'))
    if len(frames) != meta['frames']:
        raise ValueError('Incomplete density series')
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as data:
        skin = Skin(dict(data), np.zeros(3), np.eye(3))
    with np.load(HERE/'cache/geometry/skin_surface.npz') as mesh:
        points, weights = mesh['points'], mesh['area']
    dist, normals = skin.sample(points, normals=True)
    # Exclude geometry inside the modeled character, e.g. overlapping solids.
    keep = (np.abs(dist) < .009) & (np.linalg.norm(normals, axis=1) > .9) & (weights > 0)
    points, weights, normals = points[keep], weights[keep], normals[keep]
    legs = points[:,1] < -.68
    spacing = meta['mesh_spacing']
    origin = np.asarray(meta['mesh_origin'])
    offsets = (1.5*spacing, 2.5*spacing)
    local = [points + normals*offset for offset in offsets]
    rows = []
    for frame in frames:
        R, pos = rotate(frame['quat']), np.asarray(frame['position'])
        with np.load(folder/frame['density']) as data:
            grid = data['density']
        body_fractions, leg_fractions = [], []
        for probes in local:
            coords = (probes@R.T + pos - origin) / spacing
            valid = np.all((coords >= 0) & (coords < np.array(grid.shape)-1), axis=1)
            wet = np.zeros(len(coords), dtype=bool)
            wet[valid] = interp(grid, coords[valid]) >= .46*255
            body_fractions.append(float(weights[wet].sum()/weights.sum()))
            leg_fractions.append(float(weights[wet & legs].sum()/weights[legs].sum()))
        rows.append(dict(time=frame['time'],body=body_fractions,legs=leg_fractions))
    peak = sorted(rows,key=lambda r:min(r['body']))[-1]
    result = dict(
        reference='Body-fitted area-weighted probes in the raw 3D marker-density field. Includes water sheets and cavities. Offsets span the numerical boundary layer and do not measure a microscopic wet film.',
        vertices=len(points),skin_area=float(weights.sum()), offsets=list(offsets),
        density_isovalue=.46,simulated_samples=len(rows),deepest_coverage=peak,
        last_sample=rows[-1],samples=rows)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('--output',type=Path,default=HERE/'results/wetted_skin.json')
    args=p.parse_args()
    measure(args.cache,args.output)
