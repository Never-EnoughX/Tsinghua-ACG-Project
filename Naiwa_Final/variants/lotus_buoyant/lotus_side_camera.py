"""A fixed side camera framing the whole physical first descent."""
import numpy as np


def fit_camera(track,leaf,mode='side',count=42):
    ends={'side':[2.2,1.94,2.06],'side_b':[.44,3.55,2.41],'side_c':[1.23,5.32,3.38],
          'side_d':[4.85,3.38,2.92],'side_e':[.9,5.4,4.48],'side_f':[-.67,2.0,1.77]}
    eye=np.array(ends[mode],float)
    points=[]
    poses=range(0,min(count,len(track['time'])),2)
    for i in poses:
        points.append(leaf['vertices'][i][::5])
        p=track['bunny_pos'][i,0]
        if track['bunny_visible'][i,0]:
            points.append(np.array([p+[x,y,z] for x in (-.25,.25) for y in (-.22,.22) for z in (-.18,.24)]))
    # The face and abdomen define the lower boundary. The deeper tank
    # remains in the edge of shot, with a distinct free surface below the leaf.
    points.append(np.array([[-.35,-.18,-.13],[.77,-.23,.08],[.38,1.49,-.17],
                             [.16,1.35,-.22],[.63,1.41,.24],[.76,-1.02,.19]]))
    points=np.vstack(points);target=np.array([-.65,.04,.91])
    for _ in range(7):
        forward=target-eye;distance=np.linalg.norm(forward);forward/=distance
        right=np.cross(forward,[0,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
        d=points-eye;z=d@forward;u=d@right/z;v=d@up/z
        target+=distance*(.5*(min(u)+max(u))*right+.5*(min(v)+max(v))*up)
    lens=min(.91*36/np.ptp(u),.91*36*(9/16)/np.ptp(v))
    return tuple(eye),tuple(target),float(lens)
