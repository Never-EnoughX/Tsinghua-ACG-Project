"""Render or verify the vertical camera, using the same released fluid and solid inputs."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import importlib.util
import os
import subprocess

HERE=Path(__file__).resolve().parents[1]
from rendering.overhead_camera import camera_id,camera_pose

CANONICAL=HERE/'.render_work/overhead'
WORK=Path(os.environ.get('NAIWA_OVERHEAD_WORK',CANONICAL)).resolve()

# Load the fixed-camera implementation into a private namespace. This gives
# its frame/sha/optics validators the vertical camera without rebinding the
# side-view module that can coexist with this one in the same Python session.
spec=importlib.util.spec_from_file_location('_vertical_lotus_frame_validation',HERE/'rendering/render_fixed_side.py')
validation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
validation.CANONICAL=CANONICAL
validation.WORK=WORK
validation.camera_pose=camera_pose
validation.camera_id=camera_id
inputs=validation.inputs
correct_image=validation.correct_image
pending=validation.pending
SECTIONS=validation.SECTIONS
WIDTH,SAMPLES=validation.WIDTH,validation.SAMPLES


def worker(section,frames):
    from rendering import render_lotus
    aim=render_lotus.base.aim
    aligned=[]

    def aim_from_above(obj,target):
        if obj.type!='CAMERA':
            return aim(obj,target)
        # Blender cameras look along local -Z, with +Y at the top. Explicit
        # axes avoid the undefined roll of a generic look-at aimed at the pole.
        eye,look,_=camera_pose()
        if any(abs(x-y)>1.e-5 for x,y in zip(obj.location,eye)) or tuple(target)!=look:
            raise ValueError('Overhead pass attempted to use a different camera pose.')
        obj.rotation_mode='XYZ'
        obj.rotation_euler=(0.,0.,0.)
        obj.data.type='PERSP'
        obj.data.sensor_fit='HORIZONTAL'
        obj.data.sensor_width=36.
        obj.data.shift_x=obj.data.shift_y=0.
        aligned.append(True)

    render_lotus.base.aim=aim_from_above
    try:
        validation.worker(section,frames)
    finally:
        render_lotus.base.aim=aim
    if not aligned:raise RuntimeError('The overhead camera was not configured.')


def main(blender,sections,verify):
    WORK.mkdir(parents=True,exist_ok=True)
    for section in sections:
        expected=inputs(section)
        with validation.section_lock(WORK,section):
            remaining=pending(section,expected,expected)
            if verify:
                if remaining:raise ValueError(f'{section}: {len(remaining)} unverified overhead frames.')
                print(f'{section}: verified {len(expected)} overhead frames.',flush=True)
                continue
            env=dict(os.environ,NAIWA_OVERHEAD_WORK=str(WORK))
            with (WORK/f'{section}.log').open('a',encoding='utf8') as log:
                while remaining:
                    group=remaining[:12]
                    for attempt in range(3):
                        subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                            '-P',str(Path(__file__).resolve()),'--','--section',section,'--frames',*map(str,group)],
                            cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
                        group=pending(section,group,expected)
                        if not group:break
                    if group:raise RuntimeError(f'{section}: incomplete overhead frames {group}; see {log.name}.')
                    remaining=remaining[12:]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    if '--' in sys.argv:
        parser.add_argument('--section',choices=SECTIONS,required=True)
        parser.add_argument('--frames',nargs='+',type=int,required=True)
        args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
        worker(args.section,args.frames)
    else:
        parser.add_argument('--blender',type=Path,default=Path('blender'))
        parser.add_argument('--only',choices=SECTIONS)
        parser.add_argument('--verify',action='store_true')
        args=parser.parse_args()
        main(args.blender,(args.only,) if args.only else SECTIONS,args.verify)
