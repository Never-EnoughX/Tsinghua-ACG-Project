"""One perspective camera for both halves of the potted-lotus experiment.

World space is in metres, the film is 16:9, and the horizontal filmback is
36 mm. The slight downward pitch reveals the water surface while the north
wall presents the floating character's face to the camera.
"""


def camera_pose():
    """Return the invariant world-space eye, look-at point and lens in mm."""
    return (0.01916876, 11.90005952, 3.84575326), (-0.28552433, 0.02065406, 1.08407116), 25.585836
