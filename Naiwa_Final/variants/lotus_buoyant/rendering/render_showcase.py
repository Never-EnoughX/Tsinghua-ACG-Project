"""Render a single locked perspective over the complete physical sequence."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import importlib.util
import os

HERE=Path(__file__).resolve().parents[1]
from rendering.showcase_camera import WIDTH, HEIGHT, SAMPLES, camera_pose, camera_id

CANONICAL=HERE/'.render_work/showcase'
WORK=Path(os.environ.get('NAIWA_SHOWCASE_WORK',CANONICAL)).resolve()
# Reuse the shared camera-independent worker, validation, and resume logic.
# Keep the configuration private so other cameras can be checked in one process.
spec=importlib.util.spec_from_file_location('_showcase_worker',HERE/'rendering/render_fixed_side.py')
validation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
validation.WIDTH,validation.HEIGHT,validation.SAMPLES=WIDTH,HEIGHT,SAMPLES
validation.WORK,validation.CANONICAL=WORK,CANONICAL
validation.camera_id,validation.camera_pose=camera_id,camera_pose
validation.WORKER_SCRIPT=Path(__file__).resolve()
worker,inputs=validation.worker,validation.inputs
correct_image,pending=validation.correct_image,validation.pending
SECTIONS=validation.SECTIONS


def run(blender,sections,verify=False):
    env=dict(os.environ,NAIWA_SHOWCASE_WORK=str(WORK))
    for section in sections:
        with validation.section_lock(WORK,section):
            expected=inputs(section)
            if not verify:
                validation.render(blender,section,list(expected),expected,env)
            invalid=pending(section,expected,expected)
            if invalid:
                raise ValueError(f'{section} has {len(invalid)} incomplete or invalid frames')
            print(f'{section} verified {len(expected)} frames',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    if '--' in sys.argv:
        p.add_argument('--section',required=True,choices=SECTIONS)
        p.add_argument('--frames',type=int,nargs='+',required=True)
        a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
        if len(set(a.frames))!=len(a.frames) or min(a.frames)<0 or max(a.frames)>=dict(entry=144,rabbit=324)[a.section]:
            p.error('Render each movie sample only once, excluding the terminal state.')
        worker(a.section,a.frames)
    else:
        p.add_argument('--blender',default=os.environ.get('LOTUS_BLENDER','blender'))
        p.add_argument('--verify',action='store_true')
        p.add_argument('--only',choices=SECTIONS)
        a=p.parse_args()
        run(a.blender,(a.only,) if a.only else SECTIONS,a.verify)
