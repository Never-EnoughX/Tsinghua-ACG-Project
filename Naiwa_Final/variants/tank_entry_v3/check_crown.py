"""Measure the main continuous liquid sheet separately from detached drops."""
import argparse
import json
from pathlib import Path
import numpy as np


def analyze(path, row):
    with np.load(path / row['file']) as d:
        v=d['vertices']; f=d['faces']
    parent=np.arange(len(v),dtype=np.int32)
    for iteration in range(200):
        r=parent[f];lo=r.min(axis=1);hi=r.max(axis=1)
        changed=lo!=hi
        if not np.any(changed):break
        # Every distinct vertex of a face hooks to its smallest current root.
        # Pointer jumping after hooking closes chains without Python edge loops.
        for j in range(3):np.minimum.at(parent,r[changed,j],lo[changed])
        while np.any(parent!=parent[parent]):parent=parent[parent]
    else:raise RuntimeError('The surface component labelling did not converge.')
    pts=v[f].astype(np.float64);centroids=pts.mean(axis=1)
    area=.5*np.linalg.norm(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]),axis=1)
    labels=parent[f[:,0]];main=np.bincount(labels,weights=area).argmax()
    main_mask=labels==main;c=centroids[main_mask];a=area[main_mask];high=c[:,2]>.28
    order=np.argsort(c[:,2]);ac=np.cumsum(a[order]);q99=c[order[np.searchsorted(ac,.99*ac[-1])],2]
    return dict(index=row['index'],time=row['time'],main_liquid_area=float(a.sum()),
             area_above_z028=float(a[high].sum()),main_q99_height=float(q99),
             main_surface_max_height=float(pts[main_mask,:,2].max()),
             elevated_sheet_5_to_95_percentile_spans=(np.percentile(c[high,:2],95,axis=0)-np.percentile(c[high,:2],5,axis=0)).tolist())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--cache',type=Path,default=Path(__file__).parent/'cache/water_low');args=ap.parse_args()
    m=json.loads((args.cache/'manifest.json').read_text(encoding='utf8'));r=m['frames'];ranked=sorted(r,key=lambda row:row['elevated_sheet_area'],reverse=True)
    selected=[]
    for row in ranked:
        if all(abs(row['index']-s['index'])>=3 for s in selected):selected.append(row)
        if len(selected)==5:break
    measured=[analyze(args.cache,row) for row in selected];record={'method':'Five temporally separated high-area frames tested for actual shared-edge surface connectivity. Largest-area connected component is the bulk water. Flying components are excluded. Areas and distances are scene units.', 'selected':measured}
    (args.cache/'sheet_validation.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(json.dumps(measured[0]),flush=True)
