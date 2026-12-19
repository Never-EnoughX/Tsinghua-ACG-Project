"""Check the returned H.264 picture sequence, clock, framing and physics inputs."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from checks import verify_detail

HERE=Path(__file__).resolve().parents[1]


def verify(directory,expected_sha=None,render_directory=None):
    return verify_detail.verify(directory,expected_sha,render_directory,showcase=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie-sha256')
    p.add_argument('--render-directory',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(HERE,a.movie_sha256,a.render_directory),indent=2))
