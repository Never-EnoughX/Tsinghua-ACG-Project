"""Require the complete scene to stay inside the master shot in every state."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math

from checks.check_overhead_framing import audit
from rendering.showcase_camera import camera_id, camera_pose, WIDTH, HEIGHT

HERE=Path(__file__).resolve().parents[1]


def check():
    report=audit(camera_pose,camera_id,WIDTH,HEIGHT)
    eye,target,_=camera_pose()
    # The continuous photo cove has a radius of 13 metres at camera height.
    # Keeping the eye inside it prevents a large, featureless occluding wall.
    if math.hypot(*eye[:2])>=12.95:
        raise ValueError('Camera lies outside the studio.')
    if report['recorded_states']!={'entry':145,'rabbit':325}:
        raise ValueError('Incomplete physical trajectory')
    if min(report['smallest_border_margins_px'])<.02*min(WIDTH,HEIGHT):
        raise ValueError('Under two percent clear space at a picture boundary')
    sizes=report['per_bunny_minimum_projected_box_width_height_px']
    if len(sizes)!=5 or min(min(v) for v in sizes.values())<.024*WIDTH:
        raise ValueError('Rabbit size or count failed')
    report['passed']=True
    report['camera_inside_studio']=True
    out=HERE/'results/showcase_framing.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(report['smallest_border_margins_px'],sizes)
    return report


if __name__=='__main__':
    check()
