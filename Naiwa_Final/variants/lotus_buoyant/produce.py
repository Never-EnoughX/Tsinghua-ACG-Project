"""Reproduce the potted-lotus sequence from its saved physics caches."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blender',default=os.environ.get('LOTUS_BLENDER','blender'))
    p.add_argument('--simulate',action='store_true',help='Recompute the full coupled rabbit segment and its controls from the saved entry')
    p.add_argument('--from-entry',action='store_true',help='Also rebuild the initial six seconds and their wet restart; requires --simulate')
    p.add_argument('--check-only',action='store_true',help='Verify mechanical and measured-water caches on CPU without rendering')
    p.add_argument('--geometry-checks',action='store_true',help='Also rerun the exhaustive closed-mesh intersection checks in Blender')
    p.add_argument('--benchmarks',action='store_true',help='Repeat the contact and synchronized whole-fluid-step benchmarks')
    args=p.parse_args()
    if args.from_entry and not args.simulate:p.error('--from-entry requires --simulate')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LOTUS_BLENDER=args.blender)
    def py(script,*options):
        subprocess.run([sys.executable,str(HERE/script),*map(str,options)],cwd=HERE,env=env,check=True)
    def blender(script,*options):
        command=[args.blender,'-b','--factory-startup','--python-exit-code','1','-P',str(HERE/script)]
        subprocess.run(command+(['--',*options] if options else []),cwd=HERE,env=env,check=True)
    if args.simulate:
        py('support_search.py')
        checkpoint='cache/entry_restart.npz'
        if args.from_entry:
            py('simulate_entry.py')
            py('mesh_entry_rolloff.py')
            shutil.copyfile(HERE/'.work/restart.npz',HERE/checkpoint)
        py('run_online_water.py','--checkpoint',checkpoint,'--output','.work/lotus_main','--seconds','13.5','--checkpoint-frames','168')
        py('run_online_water.py','--checkpoint',checkpoint,'--no-surface','--no-rabbits','--seconds','13.5','--output','cache/unloaded',
           '--track','.work/unloaded_track.npz','--exchange','.work/unloaded_exchange.npz')
        (HERE/'cache/controls').mkdir(parents=True,exist_ok=True)
        py('run_online_water.py','--checkpoint',checkpoint,'--no-surface','--disable-pair','5','4','--seconds','13.5',
           '--resume','.work/lotus_main/.restart_F0168','--output','cache/controls/pair_water',
           '--track','cache/controls/pair_disabled.npz','--exchange','.work/pair_disabled_exchange.npz')
        py('mesh_bunny_water.py','--raw','.work/lotus_main')
        blender('refine_water_contact.py','--raw','.work/lotus_main')
    py('check_figurine_material.py')
    py('check_lotus_load.py')
    py('check_leaf_recovery.py')
    py('check_pressure_exchange.py')
    py('check_lotus_contact.py','--source','cache/contact.npz','--leaf','cache/lotus.npz','--output','results/lotus_scan_clearance.json')
    py('summarize_lotus_contact.py')
    py('rolloff_events.py','--water','cache/water/water_gauges.npz','--control','cache/controls/pair_disabled.npz',
       '--control-water','cache/controls/pair_water/water_gauges.npz','--natural','1','--dislodged','4','--partner','5')
    py('check_resurfacing.py','--required','1','4')
    py('lotus_timeline.py')
    if args.geometry_checks:
        for leaf,track,name,opts in (
            ('cache/entry_water/lotus.npz','cache/entry_water/body_coupled.npz','entry_character_plant',['--entry']),
            ('cache/lotus.npz','cache/contact.npz','character_plant',[])):
            blender('check_plant_geometry.py','--plant',leaf,'--track',track,'--output',f'results/{name}.json',*opts)
        blender('check_body_crossings.py','--tolerance-mm','2')
        py('check_glass.py','--floor-tolerance-mm','2')
        blender('check_pairs.py')
        blender('check_leaf_triangles.py')
    if args.benchmarks:
        py('benchmark_support.py')
        py('bench_lotus_lookup.py','--source','cache/contact.npz','--leaf','cache/lotus.npz',
           '--samples','results/lotus_query_samples.npz')
        py('benchmark_mechanics.py')
        py('benchmark_lotus_water.py','--checkpoint','cache/entry_restart.npz')
    if args.check_only:return
    py('check_leaf_sequence.py')
    py('render_fixed_side.py','--blender',args.blender)


if __name__=='__main__':run()
