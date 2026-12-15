"""Smooth display surface driven by the archived cartoon ribbon animation."""
import numpy as np

ROWS, COLS = 65, 13
U = np.linspace(-1., 1., ROWS)
V = np.linspace(-1., 1., COLS)
CENTRE = ROWS // 2 * COLS + COLS // 2


def smooth(a):
    a = np.clip(a, 0., 1.)
    return a*a*(3.-2.*a)


def grid_faces():
    ids = np.arange(ROWS*COLS).reshape(ROWS, COLS)
    p, q, r, s = ids[:-1,:-1], ids[:-1,1:], ids[1:,1:], ids[1:,:-1]
    return np.stack((np.stack((p,q,r),-1), np.stack((p,r,s),-1)), -2).reshape(-1,3)


def cubic_centres(points):
    t = (1.+U)*8.
    i = np.minimum(t.astype(int), 15)
    f = (t-i)[:,None]
    padded = np.vstack((2*points[0]-points[1], points, 2*points[-1]-points[-2]))
    a,b,c,d = [padded[i+k] for k in range(4)]
    return .5*((2*b)+(-a+c)*f+(2*a-5*b+4*c-d)*f*f+(-a+3*b-3*c+d)*f*f*f)


def refine_sheet(coarse):
    old = np.asarray(coarse).reshape(17,5,3)
    centre = cubic_centres(old[:,2])
    original_edge = cubic_centres((old[:,-1]-old[:,0])*.5)
    centre_weight = 1.-smooth((np.abs(U)-.13)/.54)
    # The rounded receiving pocket transitions continuously into the satin wings.
    breadth = .105 + .108*np.exp(-((U/.39)**4)) + .029*smooth((abs(U)-.68)/.32)
    original_unit = original_edge / np.linalg.norm(original_edge,axis=1)[:,None]
    side = original_unit*(1.-centre_weight[:,None]) + np.array([0.,1.,0.])*centre_weight[:,None]
    side /= np.linalg.norm(side,axis=1)[:,None]
    shape = centre[:,None,:] + side[:,None,:]*(breadth[:,None]*V[None,:])[:,:,None]
    # Concave cross-section; the surface used for contact is this exact surface.
    shape[:,:,2] += (.002+.046*centre_weight[:,None]) * V[None,:]**2
    return shape.reshape(-1,3)
