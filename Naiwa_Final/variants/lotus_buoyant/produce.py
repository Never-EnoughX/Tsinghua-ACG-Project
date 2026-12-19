"""Reproduce, validate and film the potted-lotus sequence."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def optical_cache_available():
    """A Git-only checkout omits both sets of meshes. Reject a partial copy."""
    counts=[]
    for name,n in [('entry_water',145),('water',325)]:
        found={p.name for p in (HERE/'cache'/name).glob('F[0-9][0-9][0-9][0-9].npz')}
        if found and found!={f'F{i:04d}.npz' for i in range(n)}:
            raise ValueError(f'Incomplete mesh sequence in cache/{name}')
        counts.append(bool(found))
    if counts[0]!=counts[1]:
        raise ValueError('Only one of the two optical sequences is present')
    return all(counts)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blender',default=os.environ.get('LOTUS_BLENDER','blender'))
    p.add_argument('--simulate',action='store_true',help='Recompute the full coupled rabbit segment and its controls from the saved entry')
    p.add_argument('--from-entry',action='store_true',help='Also rebuild the initial six seconds and their wet restart; requires --simulate')
    p.add_argument('--stable-sums',action='store_true',help='Use integer scatter sums in Taichi on repeated solves of the same problem')
    p.add_argument('--check-only',action='store_true',help='Run the numerical checks without rendering a movie')
    p.add_argument('--refresh-evidence',action='store_true',help='Write new check results here even during a check-only run')
    p.add_argument('--geometry-checks',action='store_true',help='Also rerun the exhaustive closed-mesh intersection checks in Blender')
    p.add_argument('--substeps',action='store_true',help='Reintegrate on the producing numerical platform and check 384 Hz contacts')
    p.add_argument('--camera',choices=('showcase','fixed_side','overhead','detail'),default='showcase')
    p.add_argument('--benchmarks',action='store_true',help='Repeat the contact and synchronized whole-fluid-step benchmarks')
    args=p.parse_args()
    if args.from_entry and not args.simulate:p.error('--from-entry requires --simulate')
    if args.check_only and not args.simulate and not args.refresh_evidence:
        from checks.review_copy import check_copy
        return check_copy(sys.argv[1:])
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LOTUS_BLENDER=args.blender,PYTHONUTF8='1')
    if args.stable_sums:env['NAIWA_STABLE_SUMS']='1'
    (HERE/'results').mkdir(exist_ok=True)
    def py(script,*options):
        subprocess.run([sys.executable,str(HERE/script),*map(str,options)],cwd=HERE,env=env,check=True)
    def blender(script,*options):
        command=[args.blender,'-b','--factory-startup','--python-exit-code','1','-P',str(HERE/script)]
        subprocess.run(command+(['--',*map(str,options)] if options else []),cwd=HERE,env=env,check=True)
    if args.simulate:
        py('dynamics/support_search.py')
        checkpoint='cache/entry_restart.npz'
        if args.from_entry:
            py('fluid/simulate_entry.py')
            py('geometry/mesh_entry_rolloff.py')
            shutil.copyfile(HERE/'.work/restart.npz',HERE/checkpoint)
        if not (HERE/checkpoint).is_file():
            p.error('Missing entry restart. Use --simulate --from-entry to regenerate it.')
        py('fluid/run_online_water.py','--checkpoint',checkpoint,'--output','.work/lotus_main','--seconds','13.5','--checkpoint-frames','168')
        py('fluid/run_online_water.py','--checkpoint',checkpoint,'--no-surface','--no-rabbits','--seconds','13.5','--output','cache/unloaded',
           '--track','cache/unloaded/no_rabbit.npz','--exchange','cache/unloaded/pressure_exchange.npz')
        (HERE/'cache/controls').mkdir(parents=True,exist_ok=True)
        py('fluid/run_online_water.py','--checkpoint',checkpoint,'--no-surface','--disable-pair','5','4','--seconds','13.5',
           '--resume','.work/lotus_main/.restart_F0168','--output','cache/controls/pair_water',
           '--track','cache/controls/pair_disabled.npz','--exchange','cache/controls/pair_exchange.npz')
        py('fluid/run_online_water.py','--checkpoint',checkpoint,'--no-surface','--omit-fifth','--seconds','13.5',
           '--resume','.work/lotus_main/.restart_F0168','--output','cache/controls/four_water',
           '--track','cache/controls/four.npz','--exchange','cache/controls/four_exchange.npz')
        py('geometry/mesh_bunny_water.py','--raw','.work/lotus_main')
        blender('geometry/refine_water_contact.py','--raw','.work/lotus_main')
    py('checks/check_figurine_material.py')
    py('checks/check_lotus_load.py')
    py('checks/check_leaf_recovery.py')
    py('checks/check_pressure_exchange.py')
    py('checks/check_drop_sequence.py')
    py('checks/check_resting_contact.py','--output','results/resting_contact.json')
    py('checks/check_projected_motion.py')
    py('checks/check_lotus_contact.py','--source','cache/contact.npz','--leaf','cache/lotus.npz','--output','results/lotus_scan_clearance.json')
    py('measurements/summarize_lotus_contact.py')
    py('measurements/rolloff_events.py','--water','cache/water/water_gauges.npz','--control','cache/controls/pair_disabled.npz',
       '--control-water','cache/controls/pair_water/water_gauges.npz','--natural','1','--dislodged','4','--partner','5',
       '--require-causal-check')
    py('checks/check_resurfacing.py','--required','1','2','3','4')
    if args.simulate:
        py('measurements/measure_immersions.py')
        py('checks/audit_bunny_water.py')
        py('measurements/record_physics.py','--raw','.work/lotus_main')
    py('measurements/lotus_timeline.py')
    if optical_cache_available():
        py('checks/check_leaf_sequence.py')
        py('checks/check_showcase_framing.py')
    elif not args.check_only or args.simulate:
        p.error('Missing water meshes. Restore both sequences or use --simulate --from-entry.')
    else:
        print('No optical meshes in this checkout. The exact entry-to-rabbit seam was not retested.',flush=True)
    if args.substeps:
        py('checks/audit_substeps.py','--blender',args.blender)
        blender('checks/check_visible_support.py','--archive','.work/substep_review/substeps.npz')
    if args.geometry_checks:
        for leaf,track,name,opts in (
            ('cache/entry_water/lotus.npz','cache/entry_water/body_coupled.npz','entry_character_plant',['--entry']),
            ('cache/lotus.npz','cache/contact.npz','character_plant',[])):
            blender('checks/check_plant_geometry.py','--plant',leaf,'--track',track,'--output',f'results/{name}.json',*opts)
        blender('checks/check_body_crossings.py','--tolerance-mm','0')
        py('checks/check_glass.py','--floor-tolerance-mm','0')
        blender('checks/check_pairs.py')
        blender('checks/check_leaf_triangles.py')
        for view in ('showcase','detail'):
            blender('checks/check_sightlines.py','--view',view,'--resolution','32')
        if optical_cache_available():
            blender('checks/audit_wet_boundaries.py')
            for section in ('entry','rabbit'):
                blender('checks/check_liquid_triangles.py','--section',section)
            for stage,prefix,plant in [('entry_water','entry_','entry_water/lotus.npz'),('water','','lotus.npz')]:
                py('checks/audit_plant_water.py','--water','cache/'+stage,'--leaf','cache/'+plant,'--out',f'results/{prefix}plant_water.json')
    if (args.geometry_checks or (args.camera=='detail' and not args.check_only)) and optical_cache_available():
        blender('checks/check_detail_framing.py')
    if (args.geometry_checks or (args.camera=='overhead' and not args.check_only)) and optical_cache_available():
        py('checks/check_overhead_framing.py')
    if args.benchmarks:
        py('benchmarks/benchmark_support.py')
        py('benchmarks/bench_lotus_lookup.py','--source','cache/contact.npz','--leaf','cache/lotus.npz',
           '--samples','results/lotus_query_samples.npz')
        py('benchmarks/benchmark_mechanics.py')
        py('benchmarks/benchmark_lotus_water.py','--checkpoint','cache/entry_restart.npz')
    if args.geometry_checks and args.substeps:
        py('checks/verify_physics.py',*(['--require-meshes'] if optical_cache_available() else []))
    if args.check_only:return
    camera=args.camera
    work=Path(env.get('NAIWA_'+camera.upper()+'_WORK',HERE/'.render_work'/camera)).resolve()
    env['NAIWA_'+camera.upper()+'_WORK']=str(work)
    py(f'rendering/render_{camera}.py','--blender',args.blender)
    # Fixed-side's local worker already encodes a complete two-section run.
    if camera!='fixed_side':
        blender(f'film/encode_{camera}.py')
    py('film/publish_view.py',camera,'--work',work)


if __name__=='__main__':run()
