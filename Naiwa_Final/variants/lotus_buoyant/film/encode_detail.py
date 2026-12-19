"""Encode the 64-sample, 1080p oblique detail camera and check every decoded frame."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np

HERE = Path(__file__).resolve().parents[1]
from film.encode_fixed_view import encode_view


def run():
    from rendering import render_detail
    from rendering.detail_camera import camera_pose

    eye, focus, lens = camera_pose()
    direction = np.asarray(focus) - np.asarray(eye)
    if np.linalg.norm(direction[:2]) < 1.e-8 or abs(direction[2]) < 1.e-8:
        raise ValueError('The detail camera must point obliquely toward the simulated action.')
    encode_view(render_detail, (eye, focus, lens), name='Detail', width=1920, height=1080,
                samples=64, quality='PERC_LOSSLESS')


if __name__ == '__main__':
    run()
