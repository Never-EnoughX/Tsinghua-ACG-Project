"""Prepare an input-only project for another forward solve.

No existing output directory, shared writable files, restarts, movie tracks
or published measurements. The original project is never modified.
"""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = HERE.relative_to(ROOT)
INPUTS = (
    'bunny_fluid_skin.npz', 'lotus_elastic_basis.npz', 'lotus_reference.npz',
    'plant_rest_render.npz', 'pressure_predictor.npz', 'rolloff_body_sdf.npz',
    'scan_closed.json', 'scan_closed.npz', 'skin.npz',
    'plant_material/blade_pigment.png', 'plant_material/blade_relief.png',
)


def files():
    """Models, material data, numerical inputs, and shared entry modules."""
    yield from ROOT.glob('*.py')
    yield ROOT/'requirements.txt'
    yield ROOT/'scene.json'
    for name in ('bunny/bunny.ply', 'bunny/SOURCE.md', 'lighting/forest.exr',
                 'lighting/license.txt', 'naiwa/Naiwa.obj', 'naiwa/Naiwa.mtl',
                 'naiwa/Naiwa_Albedo.png'):
        yield ROOT/'assets'/name
    for name in ('tank_entry', 'tank_entry_v2', 'tank_entry_v3'):
        shared = HERE.parent/name
        yield from shared.glob('*.py')
        yield from shared.glob('*.npz')
        for folder in ('geometry', 'water_low', 'water'):
            for f in (shared/'cache'/folder).glob('*'):
                if f.is_file() and f.suffix in {'.npz', '.json'} and not f.name.startswith(('F', '.')):
                    yield f
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in {'.py', '.cpp', '.cmd', '.sbatch'}:
            if f.name != 'test_delivery.py':  # Its fixtures live in the released results.
                yield f
    for name in INPUTS:
        yield HERE/'cache'/name


def prepare(dest):
    """Return the new working directory. An existing trial is never overwritten."""
    dest = dest.resolve()
    if dest.exists() or dest.is_relative_to(ROOT.parent):
        raise ValueError('Choose a new folder outside the original project')
    plan = {}
    for src in files():
        relative = src.relative_to(ROOT)
        if relative == SCENE/'showcase_camera.py':
            src = HERE/'trial_camera.py'
        if not src.is_file() or not src.resolve().is_relative_to(ROOT):
            raise ValueError(f'Absent or external input: {src}')
        plan[relative] = src
    dest.mkdir(parents=True, exist_ok=False)
    target = dest/ROOT.name
    for relative, src in plan.items():
        output = target/relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, output)
    working = target/SCENE
    (working/'results').mkdir()
    return working


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path, help='A new sibling project directory')
    options = parser.parse_args()
    print(prepare(options.target))
