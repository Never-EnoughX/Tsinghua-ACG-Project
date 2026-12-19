"""Build the current full-scene shot in a fresh tree, leaving both releases intact."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCENE = HERE.parent
sys.path.insert(0, str(SCENE))
import prepare_trial

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def check_inputs(root):
    for name, expected in json.loads((HERE / 'inputs.json').read_text()).items():
        if digest(root / name) != expected:
            raise ValueError(f'Different simulation input: {name}')

def prepare(destination):
    work = prepare_trial.prepare(destination)
    for name in ('online_bunnies.py', 'lotus_contact.py', 'rotating_contact.py'):
        shutil.copyfile(HERE / 'dynamics' / name, work / 'dynamics' / name)
    check_inputs(destination.resolve())
    return work

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='A new folder outside this checkout')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--blender', default=os.environ.get('LOTUS_BLENDER','blender'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    work = prepare(args.destination)
    print('Verified fresh scene', work, flush=True)
    if args.prepare_only:
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONUTF8='1', NAIWA_STABLE_SUMS='1',
               LOTUS_BLENDER=args.blender, NAIWA_SHOWCASE_WORK=str(work / '.render_work' / 'showcase'))
    def py(script, *options):
        subprocess.run([sys.executable, script, *map(str,options)], cwd=work, env=env, check=True)
    def blender(script, *options):
        subprocess.run([args.blender, '-b','--factory-startup','--python-exit-code','1','-P',script]
                       + (['--',*options] if options else []), cwd=work, env=env, check=True)
    raw = '.work/lotus_main'
    py('dynamics/support_search.py')
    py('fluid/simulate_entry.py')
    py('geometry/mesh_entry_rolloff.py','--workers',args.workers)
    shutil.copyfile(work / '.work/restart.npz', work / 'cache/entry_restart.npz')
    py('fluid/run_online_water.py','--checkpoint','cache/entry_restart.npz','--output',raw,
       '--seconds','13.5','--checkpoint-frames',128,168,232)
    py('checks/check_pressure_exchange.py')
    py('checks/check_drop_sequence.py')
    blender('checks/check_body_crossings.py','--tolerance-mm','0')
    blender('checks/check_pairs.py')
    blender('checks/check_leaf_triangles.py')
    py('checks/check_glass.py','--floor-tolerance-mm',0)
    py('geometry/mesh_bunny_water.py','--raw',raw,'--workers',args.workers)
    blender('geometry/refine_water_contact.py','--raw',raw)
    py('checks/check_leaf_sequence.py')
    py('checks/check_showcase_framing.py')
    py('measurements/record_physics.py','--raw',raw)
    for section in ('entry','rabbit'):
        blender('checks/check_liquid_triangles.py','--section',section)
    py('rendering/render_showcase.py','--blender',args.blender)
    blender('film/encode_showcase.py')
    print(work / 'Naiwa_Lotus_Buoyant_Showcase.mp4')

if __name__ == '__main__':
    main()
