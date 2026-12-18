"""Fixed oblique views of the leaf lip, deforming belly and east water landing."""
import hashlib
import json
import os


# Positive Y looks toward the frog's face. Positive X sees the roll down its
# right flank. D looks across the blade toward the landing zone and keeps
# all five toys in frame. Poses are in world metres with a 36 mm sensor.
POSES = {
    "A": ((2.74631, 6.59304, 4.44571), (0.95316, -0.09909, 0.44571), 60.0),
    "B": ((3.98813, 4.98318, 5.72860), (0.92615, -0.11281, 0.37556), 54.5),
    "C": ((5.53307, 2.97933, 6.00703), (0.87235, -0.04738, 0.25231), 48.0),
    "D": ((-1.610793, 5.316448, 6.786803), (0.361282, 0.034872, 0.62664), 52.2),
}
PRODUCTION_POSE = "D"


def pose_name():
    name = os.environ.get("NAIWA_DETAIL_POSE", PRODUCTION_POSE).upper()
    if name not in POSES:
        raise ValueError(f"NAIWA_DETAIL_POSE must be one of {tuple(POSES)}, got {name!r}")
    return name


def camera_pose():
    """Return the immutable eye, target and focal length of the selected view."""
    return POSES[pose_name()]


def camera_id():
    # Hash only the optical definition selected for this run. Choosing one
    # as the production default does not invalidate existing matching frames.
    spec = dict(pose=camera_pose(), projection="perspective", sensor="horizontal",
                filmback_mm=36., up_axis=[0, 0, 1], world_roll_degrees=0.,
                sensor_shift=[0., 0.], depth_of_field=False)
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    return "detail_" + hashlib.sha256(encoded).hexdigest()
