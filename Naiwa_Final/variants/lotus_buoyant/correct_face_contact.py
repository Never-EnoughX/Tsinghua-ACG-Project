"""Project confirmed liquid intrusions at the two curved eye/cheek junctions.

Run in Blender's Python after water reconstruction and before the final render.
"""
import hashlib
from pathlib import Path
import sys

from mathutils import Vector


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_render_boundaries import inside_actual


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
