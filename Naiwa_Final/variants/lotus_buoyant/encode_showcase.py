"""Encode and read back the full-resolution continuous showcase in Blender."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from encode_fixed_view import encode_view
from showcase_camera import WIDTH, HEIGHT, SAMPLES, NAME, camera_pose
import render_showcase


if __name__=='__main__':
    encode_view(render_showcase,camera_pose(),name=NAME,width=WIDTH,height=HEIGHT,
                samples=SAMPLES,quality='PERC_LOSSLESS')

