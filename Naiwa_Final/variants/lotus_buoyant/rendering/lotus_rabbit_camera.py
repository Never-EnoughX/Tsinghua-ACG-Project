"""Editorial camera choices for the measured leaf, belly and water continuation."""
from rendering.lotus_side_camera import fit_camera


def shot(i,body,leaf):
    t=float(body['time'][i])
    if t<1.89:return fit_camera(body,leaf,'side_d')
    if t<2.94:return (2.75,5.00,3.30),(-.55,-.18,.72),49.
    # The east through-glass view holds through rabbit 1's entry at 3.583
    # and its arrival at the bottom at 4.292, with rabbit 3 in the backdrop.
    if t<4.67:return (6.42,1.38,.62),(.62,.42,-.53),26.5
    if t<5.49:return (2.04,4.18,3.6),(.09,.02,.35),53.
    if t<6.92:return (2.86,5.62,3.75),(-.56,-.14,.71),49.
    if t<7.78:return (1.45,5.47,5.48),(-.69,-.15,.91),50.
    # The incoming fifth rabbit actually strikes the seated third at 8.112.
    if t<8.86:return (2.14,4.18,3.72),(.19,.20,.40),57.
    if t<9.76:return (-3.23,3.57,2.50),(.08,.42,.11),48.
    # Rabbit 3 crosses the opposite waterline at 10.417 and reaches the
    # floor at 11.042. Keep its pressure waves in view through the last frame.
    return (-2.65,5.65,.70),(-.19,.50,-.96),35.
