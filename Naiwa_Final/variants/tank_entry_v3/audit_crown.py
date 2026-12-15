"""Measure connected splash sheets, excluding isolated liquid islands and droplets."""
import argparse
import json
from pathlib import Path

import numpy as np


def main_surface_faces(vertices, faces):
    parents = np.arange(len(vertices), dtype=np.int32)
    for _ in range(32):
        roots = parents[faces]
        lowest = roots.min(axis=1)
        if np.all(roots == lowest[:, None]):
            break
        for i in range(3):
            np.minimum.at(parents, roots[:, i], lowest)
        while True:
            compressed = parents[parents]
            if np.array_equal(compressed, parents):
                break
            parents = compressed
    else:
        raise RuntimeError('Triangle component labeling did not converge')
    owners = parents[faces[:, 0]]
    owner = np.bincount(owners).argmax()
    return faces[owners == owner]


def measure(cache, threshold=.20):
    manifest = json.loads((cache/'manifest.json').read_text(encoding='utf8'))
    poses = np.load(cache/'body_coupled.npz')
    wet = np.flatnonzero(poses['immersed_volume'] > 1e-6)
    start = float(poses['time'][wet[0]])
    end = start + 1.25
    rows = []
    for row in manifest['frames']:
        t = row['time']
        if not start <= t <= end:
            continue
        j = int(np.argmin(abs(poses['time']-t)))
        with np.load(cache/row['file']) as mesh:
            v, f = mesh['vertices'], mesh['faces']
            f = main_surface_faces(v,f)
        tri = v[f]
        center = tri.mean(axis=1)
        nearby = np.linalg.norm(center[:, :2] - poses['position'][j,:2], axis=1) <= 1.9
        local = tri[nearby]
        top = float(local[:,:,2].max())
        rim = local[local[:,:,2].mean(axis=1) > threshold]
        if len(rim):
            areas = .5*np.linalg.norm(np.cross(rim[:,1]-rim[:,0], rim[:,2]-rim[:,0]),axis=1)
            span = np.ptp(rim.reshape(-1,3)[:,:2], axis=0).tolist()
            area = float(areas.sum())
        else:
            area, span = 0., [0.,0.]
        rows.append({'time':float(t), 'top':top, 'raised_area':area, 'span_xy':span})
    poses.close()
    return {'contact':start, 'peak_top':max(rows,key=lambda r:r['top']),
            'peak_area':max(rows,key=lambda r:r['raised_area']), 'samples':rows}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache',type=Path); cli.add_argument('out',type=Path)
    opts=cli.parse_args()
    metric=measure(opts.cache)
    metric['definition']='Largest connected triangle component of the liquid; triangles within horizontal radius 1.9 of the body during the first 1.25 seconds after wetting. Area and span only count triangles with centers above z=0.20, referenced to initial rest water. Isolated spray objects are excluded.'
    opts.out.parent.mkdir(parents=True,exist_ok=True)
    opts.out.write_text(json.dumps(metric,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in metric.items() if k in ('contact','peak_top','peak_area')}))
