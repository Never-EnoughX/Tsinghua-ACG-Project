"""Encode the 64-sample, 1080p oblique detail camera and check every decoded frame."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encode_fixed_view import encode_view


def run():
    import render_detail
    from detail_camera import camera_pose

    eye, focus, lens = camera_pose()
    direction = np.asarray(focus) - np.asarray(eye)
    if np.linalg.norm(direction[:2]) < 1.e-8 or abs(direction[2]) < 1.e-8:
        raise ValueError('The detail camera must point obliquely toward the simulated action.')
    encode_view(render_detail, (eye, focus, lens), name='Detail', width=1920, height=1080,
                samples=64, quality='PERC_LOSSLESS')


if __name__ == '__main__':
    run()
