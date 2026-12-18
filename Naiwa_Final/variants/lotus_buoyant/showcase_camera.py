"""Camera and native image format of the complete, uninterrupted observation."""
import hashlib
import json

WIDTH = HEIGHT = 2880
SAMPLES = 128
NAME = "Showcase"


def camera_pose():
    """Static perspective. World metres, 36 mm horizontal filmback and zero roll."""
    return (-2.90819045, 9.50925826, 17.87050808), (-.25103065, -.3676198, .68368808), 81.727997


def camera_id():
    specification = dict(camera=camera_pose(), sensor_mm=36., fit="horizontal",
                         size=[WIDTH, HEIGHT], shift=[0., 0.], dof=False, perspective=True)
    return 'showcase_'+hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()

