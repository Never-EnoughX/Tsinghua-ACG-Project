"""Keep consecutive 24 Hz physics samples in order and slow only their presentation."""
from fractions import Fraction

PHYSICAL_FPS = 24
PLAYBACK_SPEED = Fraction(4, 5)
DISPLAY_FPS = PHYSICAL_FPS * PLAYBACK_SPEED


def set_display_clock(scene):
    scene.render.fps = DISPLAY_FPS.numerator
    scene.render.fps_base = DISPLAY_FPS.denominator
