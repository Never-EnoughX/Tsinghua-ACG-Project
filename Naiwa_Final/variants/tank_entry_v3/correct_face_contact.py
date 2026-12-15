"""Project confirmed liquid intrusions at the two curved eye/cheek junctions.

Run in Blender's Python after water reconstruction and before the final render.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from mathutils import Vector
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_render_boundaries import inside_actual, read_obj, rotation


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def outside_nearby(tree, point, closest, normal):
    direction = (closest-point).normalized()
    guess = closest + direction * .00065
    if not inside_actual(tree, guess):
        return guess
    # The visible eye overlaps the face. A nearest face can belong to
    # the interior of that union; in that case choose its closest local exit.
    rays = [direction, normal.normalized(), Vector((0., 0., 1.)),
            Vector((.4 if point.x>0 else -.4, .35, .85)).normalized()]
    exits = []
    for ray in rays:
        lo = 0.
        for hi in (.008, .012, .018, .026):
            if not inside_actual(tree,point+hi*ray):
                for _ in range(9):
                    mid = (lo+hi)*.5
                    if inside_actual(tree,point+mid*ray): lo = mid
                    else: hi = mid
                aim = point + (hi+.00065)*ray
                if not inside_actual(tree, aim): exits.append((hi,aim))
                break
            lo = hi
    if not exits:
        raise RuntimeError(f'No nearby outward projection for eye/cheek point {tuple(point)}')
    return min(exits,key=lambda pair:pair[0])[1]


def main():
    water = HERE/'cache/water_low'
    report_path = HERE/'results/face_contact_correction.json'
    manifest = json.loads((water/'manifest.json').read_text(encoding='utf8'))
    _,tree = read_obj(HERE.parents[1]/'assets/naiwa/Naiwa.obj')
    with np.load(water/'body_coupled.npz') as pose:
        position, quaternion = pose['position'], pose['quaternion']
    pose_sha = digest(water/'body_coupled.npz')
    previous = json.loads(report_path.read_text(encoding='utf8')) if report_path.exists() else {}
    history = dict(previous.get('changes',{})) if previous.get('pose_sha256') == pose_sha else {}
    seen = set(); scans = 0; all_moved = []
    for row in manifest['frames']:
        filename, index = row['file'],row['index']
        if filename in seen: continue
        seen.add(filename)
        path = water/filename
        r = rotation(quaternion[index]); loc = position[index]
        changes = []
        with np.load(path) as z:
            world = z['vertices']; local = (world-loc) @ r
            x,y,h = local.T
            selected = np.flatnonzero((np.abs(x)>.09)&(np.abs(x)<.32)&(y>1.21)&(y<1.51)&(h>.23)&(h<.505))
            scans += len(selected)
            for j in selected:
                p = Vector(local[j]); hit,normal,face,distance = tree.find_nearest(p)
                if distance <= .006 or (p-hit).dot(normal)>=0 or not inside_actual(tree,p): continue
                target = outside_nearby(tree,p,hit,normal)
                final_world = np.asarray(np.asarray(target) @ r.T+loc,dtype=world.dtype)
                if inside_actual(tree,Vector((final_world-loc)@r)):
                    raise ValueError(f'Projection remained inside high-resolution skin: {filename}/{j}')
                changes.append((int(j),float(distance),final_world))
            if changes:
                original_hash = digest(path)
                payload = dict(z)
        if not changes: continue
        ids = [entry[0] for entry in changes]; depth = [entry[1] for entry in changes]
        payload['vertices'][ids] = [entry[2] for entry in changes]
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,suffix='.face_partial') as f:
            tp = Path(f.name)
        try:
            with tp.open('wb') as f: np.savez_compressed(f,**payload)
            new_hash = digest(tp)
            if digest(path) != original_hash: raise RuntimeError(f'Another writer changed {filename}')
            tp.replace(path)
        finally:
            tp.unlink(missing_ok=True)
        history[filename] = {'index':index,'vertex_ids':ids,'original_depths':depth,
                             'old_sha256':original_hash,'new_sha256':new_hash}
        all_moved.append(filename)
    summary={'pose_sha256':pose_sha,'method':'Exact OBJ nearest triangle plus three-ray winding in symmetric rest-space eye/cheek patches. Only depths over .006 are moved. Face and vertex topology and all other arrays are preserved.', 'examined_vertices':scans,'changes':history}
    report_path.write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('UPDATED',','.join(all_moved),json.dumps(history),flush=True)


if __name__=='__main__': main()
