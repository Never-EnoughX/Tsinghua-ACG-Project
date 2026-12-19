"""Render the new free-slip tank-entry simulation, with corrected wetted walls."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
sys.dont_write_bytecode=True

import bpy
import numpy as np

HERE=Path(__file__).resolve().parents[1]
from rendering.render_bunnies import vessel,base,still_complete
from rendering.tank_stage import studio,optical_water,physical_drops
from film.entry_inputs import entry_stamp,entry_files
from rendering.entry_camera import camera_pose
from fluid.tank_bounds import BOTTOM


def entry_camera(i,z0,wet_time,mode):
    if mode=='wall':
        return (4.9,4.8,2.),(.91,.96,.02),55.
    if mode=='edge':
        return (4.32,2.84,1.59),(2.1,1.50,.03),52.
    return camera_pose(i/24.,z0,wet_time)


def run(args):
    cache=args.water.resolve()
    physics=(args.physics or cache).resolve()
    if args.label is None and physics!=cache:raise ValueError('Production uses the matched body, liquid and gauge cache')
    with np.load(physics/'body_coupled.npz',allow_pickle=False) as z:
        times=z['time'];positions=z['position'];quats=z['quaternion']
        wet_time=vessel.initial_wet_time(z)
    with np.load(physics/'water_gauges.npz',allow_pickle=False) as z:
        axes=z['x'],z['y'];height=z['height']
    if not(np.allclose(times[:145],np.arange(145)/24) and len(height)>=145):
        raise ValueError('A 6.0 second, 24 fps entry and its seam state are required')
    destdir=(HERE/'cache/entry_frames') if args.label is None else (HERE/'.render_work'/args.label)
    destdir.mkdir(parents=True,exist_ok=True)
    sigfile=destdir/'render-inputs.json'
    sig=json.loads(sigfile.read_text()) if sigfile.is_file() else {}
    common=entry_stamp(cache,args.width,args.samples,args.angle,args.legacy,physics)
    files=entry_files(cache,full=args.label is None)
    if files is None and args.label is None:raise ValueError('The physical entry manifest has not been released')
    work=[]
    for i in args.frames or range(144):
        if not 0<=i<144:
            raise ValueError(f'Invalid entry movie frame {i}')
        src=files.get(i,cache/f'F{i:04d}.npz') if files is not None else cache/f'F{i:04d}.npz'
        dest=destdir/f'frame_{i:04d}.png'
        h=common.copy();h.update(src.read_bytes());key=h.hexdigest()
        if sig.get(str(i))!=key or not still_complete(dest):
            work.append((i,src,dest,key))
    if not work:return
    if args.legacy and args.label is None:
        raise ValueError('Original optical diagnostics require their own output directory')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene;base.render_settings(s,args.width,args.samples,args.cpu)
    base.lighting(s)
    base.area('Glass studio fill',(5.85,1.15,1.3),(-.1,0.,-.45),350.,4.,2.8,'F1F8F8')
    pane=studio(vessel,BOTTOM)
    mats=vessel.water_materials(pane);frog=base.actor();drops=base.drop_geometry()
    vessel.stable.configure_final(s)
    s.cycles.adaptive_min_samples=min(10,args.samples)
    s.cycles.max_bounces=14;s.cycles.transmission_bounces=12
    s.render.use_persistent_data=False
    camera=base.camera('Tank entry',*entry_camera(0,positions[0,2],wet_time,args.angle))
    s.camera=camera
    old=[];last_source=None
    for i,src,dest,key in work:
        s.frame_set(i+1)
        eye,target,lens=entry_camera(i,positions[0,2],wet_time,args.angle)
        camera.location=eye;camera.data.lens=lens;base.aim(camera,target)
        frog.location=positions[i];frog.rotation_quaternion=quats[i]
        if src!=last_source:
            for obj in old:base.erase(obj)
            with np.load(src,allow_pickle=False) as z:
                old=optical_water(vessel,z,axes,height[i],mats,BOTTOM,args.legacy)
                old.append(physical_drops(vessel,drops,z,mats[-1],require=args.label is None))
            last_source=src
        s.render.filepath=str(dest);bpy.ops.render.render(write_still=True)
        if not still_complete(dest):raise IOError(dest)
        sig[str(i)]=key
        tmp=sigfile.with_suffix('.next');tmp.write_text(json.dumps(sig,indent=2));tmp.replace(sigfile)
        print('ENTRY FRAME',i,dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--water',type=Path,default=HERE/'cache/entry_water')
    p.add_argument('--physics',type=Path,help='Shared accepted fluid gauge and body poses for a reconstruction comparison')
    p.add_argument('--angle',choices=('film','wall','edge'),default='film')
    p.add_argument('--width',default=1280,type=int);p.add_argument('--samples',default=32,type=int)
    p.add_argument('--frames',nargs='+',type=int);p.add_argument('--label')
    p.add_argument('--cpu',action='store_true');p.add_argument('--legacy',action='store_true')
    run(p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []))
