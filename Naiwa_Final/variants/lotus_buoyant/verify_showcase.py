"""Check the returned H.264 picture sequence, clock, framing and physics inputs."""
import argparse
import json
from pathlib import Path

import verify_detail

HERE=Path(__file__).resolve().parent


def verify(directory,expected_sha=None,render_directory=None):
    return verify_detail.verify(directory,expected_sha,render_directory,showcase=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie-sha256')
    p.add_argument('--render-directory',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(HERE,a.movie_sha256,a.render_directory),indent=2))

