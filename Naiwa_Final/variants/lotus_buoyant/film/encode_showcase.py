"""Encode and read back the full-resolution continuous showcase in Blender."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


HERE=Path(__file__).resolve().parents[1]
from film.encode_fixed_view import encode_view
from rendering.showcase_camera import WIDTH, HEIGHT, SAMPLES, NAME, camera_pose
from rendering import render_showcase


if __name__=='__main__':
    encode_view(render_showcase,camera_pose(),name=NAME,width=WIDTH,height=HEIGHT,
                samples=SAMPLES,quality='PERC_LOSSLESS')
