"""Stationary vertical view of the complete glass tank and potted lotus."""
import hashlib
import json


def camera_pose():
    """World eye, point directly below it and physical lens length in millimetres."""
    return (-0.28624564,0.04467776,22.0),(-0.28624564,0.04467776,0.0),79.2


def camera_id():
    # A vertical look vector alone cannot specify roll. Bind the physical
    # filmback and all three world-space camera axes into the image signature.
    spec={'pose':camera_pose(),'projection':'perspective','filmback_mm':36.0,
          'image_right':[1,0,0],'image_up':[0,1,0],'view_forward':[0,0,-1]}
    return 'overhead_'+hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()
