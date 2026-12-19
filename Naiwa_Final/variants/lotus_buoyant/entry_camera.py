"""Camera framing and optical clearances for the v3 observation tank."""
import math
from pathlib import Path

import numpy as np


from tank_bounds import HALF_X, HALF_Y, RIM_HEIGHT as TOP_WINDOW


def rotate(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def local_skin():
    path=Path(__file__).resolve().parents[2]/"assets/naiwa/Naiwa.obj"
    with path.open(encoding="utf8") as f:
        local=np.array([list(map(float,line.split()[1:4])) for line in f if line.startswith("v ")])
    local[:,1]-=1.585
    return local


def camera_pose(t,source_z,water_time=.74):
    # Once the entire character approaches submersion, a fixed camera and
    # marks fixed to the tank provide a stationary reference for the rise.
    s=np.clip((t-.24)/(water_time+.23-.24),0.,1.)
    u=s**3*(10-15*s+6*s*s)
    eye=(1-u)*np.array([5.95,1.35,2.34])+u*np.array([10.75,.55,.035])
    target=(1-u)*np.array([.2,.04,source_z*.59+.43])+u*np.array([.19,.12,-.04])
    lens=(1-u)*26.+u*53.
    return eye,target,lens


def project(points,eye,target,lens):
    forward=target-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    delta=points-eye
    depth=delta@forward
    return .5+np.column_stack((delta@right*lens/36,delta@up*lens/(36*9/16)))/depth[:,None]


def verify_framing(times,position,quaternion,initial_z,water_time):
    xyz=local_skin()
    low=np.ones(2); high=np.zeros(2)
    min_window_clearance=np.inf
    rim_crossing=[]
    for t,p,q in zip(times,position,quaternion):
        points=xyz@rotate(q).T+p
        eye,look,lens=camera_pose(t,initial_z,water_time)
        uv=project(points,eye,look,lens)
        low=np.minimum(low,uv.min(axis=0)); high=np.maximum(high,uv.max(axis=0))
        for axis,limit,span in ((0,HALF_X,HALF_Y),(1,HALF_Y,HALF_X)):
            if eye[axis]<=limit:
                continue
            fraction=(limit-eye[axis])/(points[:,axis]-eye[axis])
            z=eye[2]+fraction*(points[:,2]-eye[2])
            side=eye[1-axis]+fraction*(points[:,1-axis]-eye[1-axis])
            mask=(fraction>0)&(fraction<1)&(abs(side)<=span+.001)
            if np.any(mask):
                if t>=water_time+.28:
                    min_window_clearance=min(min_window_clearance,TOP_WINDOW-float(z[mask].max()))
                if z[mask].min()<TOP_WINDOW<z[mask].max():
                    rim_crossing.append(round(float(t),5))
    return dict(vertex_count=len(xyz),projected_image_uv_min=low.tolist(),projected_image_uv_max=high.tolist(),
        min_actor_sightline_below_glass_top_after_entry=float(min_window_clearance),
        passing_rim_during_fall_times=sorted(set(rim_crossing)),
        method="Direct pinhole sightlines to every original artist vertex in each output pose, prior to refraction.")
