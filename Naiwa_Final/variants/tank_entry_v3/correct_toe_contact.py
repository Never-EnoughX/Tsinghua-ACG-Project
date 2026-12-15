"""Exact BVH fallback for curved distal toes, where a trilinear SDF is approximate.

Run inside Blender: blender -b --factory-startup --python-exit-code 1 --python correct_toe_contact.py.
"""
import json
from pathlib import Path
import sys

import numpy as np
from mathutils import Vector

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from audit_render_boundaries import inside_actual, read_obj, rotation


def main():
    water=HERE/'cache/water_low'
    rows=json.loads((water/'manifest.json').read_text(encoding='utf8'))['frames']
    _,tree=read_obj(HERE.parents[1]/'assets/naiwa/Naiwa.obj')
    with np.load(water/'body_coupled.npz') as pose:
        pos=pose['position'];quat=pose['quaternion']
    files=set();changes=[];probed=0
    for row in rows:
        name=row['file'];i=row['index']
        if name in files:continue
        files.add(name);path=water/name;R=rotation(quat[i]);ids=[];fixed=[];depth=[]
        with np.load(path) as z:
            v=z['vertices'];local=(v-pos[i])@R
            # Includes both entire distal toe tips and their contact curves;
            # the final decision is always made on the oriented source OBJ.
            roi=np.flatnonzero((abs(local[:,0])>.59)&(abs(local[:,0])<.96)&(local[:,1]<-1.32)&(local[:,1]>-1.72)&(local[:,2]>-.10)&(local[:,2]<.56))
            probed+=len(roi)
            for j in roi:
                p=Vector(local[j]);hit,n,k,d=tree.find_nearest(p)
                if d<=.006 or (p-hit).dot(n)>=0 or not inside_actual(tree,p):continue
                outward=(hit-p).normalized();target=hit+.00065*outward
                if inside_actual(tree,target):raise RuntimeError(f'Unresolved toe surface at {i}, {j}')
                ids.append(int(j));depth.append(float(d));fixed.append(np.asarray(target)@R.T+pos[i])
            if ids:data=dict(z)
        if ids:
            data['vertices'][ids]=fixed;tmp=path.with_suffix('.toe')
            with tmp.open('wb') as file:np.savez_compressed(file,**data)
            tmp.replace(path);changes.append(dict(index=i,file=name,vertices=ids,depth=depth))
    summary={'method':'Query every exported vertex in the two distal toe regions against the source triangle BVH. Move only vertices confirmed inside by oriented ray winding and deeper than .006; project onto the exact skin with .00065 clearance.', 'candidates':probed,'changes':changes}
    dest=HERE/'results/toe_contact_correction.json';dest.write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
