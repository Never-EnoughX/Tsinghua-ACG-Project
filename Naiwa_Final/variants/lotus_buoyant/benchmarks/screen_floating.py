"""Screen release geometry with displaced-volume forces and a measured incident plane.

The production solver instead obtains rigid-body loads directly from the 3D
fluid. This CPU diagnostic helps select which expensive coupled runs to start.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import pickle
import numpy as np
from dynamics.online_bunnies import OnlineBunnies
from dynamics.rotating_contact import configure_scene


def run(args):
    with np.load(args.water) as water:
        clock,planes=water['time'],water['incident_plane']
    if args.resume:
        with args.resume.open('rb') as stream:
            s=pickle.load(stream)
        configure_scene()
        for toy in s.toys:
            if not hasattr(toy,'reach'):
                toy.reach=float(np.max(np.linalg.norm(toy.scan-toy.com_local,axis=1)))
    else:
        s=OnlineBunnies()
    initial_step=s.n
    for raw in args.drop or []:
        index,x,y,angle,height,start=raw
        j=int(index)-1
        if s.toys[j].active:
            raise ValueError('Change only unreleased toys')
        s.leaf.drop_xy[j]=(x,y);s.leaf.yaw[j]=angle;s.leaf.drop_height[j]=height;s.spawn[j]=start
    if args.disable_pair:
        s.model.disabled_pair=tuple(sorted((j-1 for j in args.disable_pair),reverse=True))
    s.model.live_water=False
    zero=np.zeros((5,3))
    while s.n < round(192*args.seconds):
        k=min(s.n//8,len(planes)-1)
        s.advance(planes[k],zero,zero)
        if args.checkpoint and s.n==round(args.save_at*192):
            with args.checkpoint.open('wb') as stream:pickle.dump(s,stream,protocol=5)
    states=np.array(s.detail,dtype=object)
    np.savez_compressed(args.output,
            time=np.arange(len(s.out['position']))/24,position=s.out['position'],quat=s.out['quaternion'],
            model='mechanical contact with volume-distributed hydrostatics and drag, using prescribed incident planes',
            restart_fluid_step=initial_step,release_xy=s.leaf.drop_xy,release_height=s.leaf.drop_height,
            release_yaw=s.leaf.yaw,release_time=s.spawn,disabled_pair=np.asarray(args.disable_pair or [],dtype=int),
            bunny_com=s.model.samples['bunny_com'],bunny_q=s.out['bunny_quat'],bunny_v=s.out['bunny_velocity'],
            bunny_visible=s.out['bunny_visible'],support=s.out['contact_impulse'],leaf_contact=s.leaf.log,
            pairs=np.asarray(s.model.collision_log).reshape(-1,10),side=s.model.side_hits,
            subtime=states[:,0].astype(float),subsupport=np.stack(states[:,2]),subz=np.stack(states[:,3]),
            descent=s.leaf.entries,release=s.leaf.last,soft_modes=s.out['mode_q'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--water',type=Path,required=True);p.add_argument('--seconds',type=float,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--save-at',type=float,default=0.)
    p.add_argument('--drop',action='append',nargs=6,type=float,metavar=('ID','X','Y','YAW','HEIGHT','TIME'))
    p.add_argument('--disable-pair',nargs=2,type=int)
    run(p.parse_args())
