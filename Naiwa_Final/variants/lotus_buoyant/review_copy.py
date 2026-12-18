"""Keep check-only runs from changing the measured results of a released film."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent


def prepare(target):
    """Copy the files needed for the numerical checks, without logs or old renders."""
    root=HERE.parents[1]
    paths=[*root.glob('*.py'),root/'scene.json',*HERE.glob('*.py'),*HERE.glob('*.cpp')]
    # Some scene modules locate their input files relative to the script.
    # Preserve that structure and keep every writable output in a separate tree.
    for sibling in ('tank_entry','tank_entry_v2','tank_entry_v3'):
        folder=HERE.parent/sibling
        paths.extend(folder.glob('*.py'))
        paths.extend(folder.glob('*.npz'))
    paths.extend((HERE.parent/'tank_entry_v3/cache/geometry').glob('*'))
    paths.extend((root/'assets').rglob('*'))
    paths.extend((HERE/'results').glob('*.json'))
    paths.extend((HERE/'results').glob('*.npz'))
    for path,dirs,files in os.walk(HERE/'cache'):
        dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('entry_frames','__pycache__')]
        paths.extend(Path(path)/name for name in files if Path(name).suffix in ('.json','.npz','.png'))
    for item in paths:
        if not item.is_file():continue
        dest=target/item.relative_to(root)
        dest.parent.mkdir(exist_ok=True,parents=True)
        # Only link immutable optical samples. All reports, solver inputs, and
        # editable data are private copies. Cross-device reviews copy the meshes.
        if item.parent in (HERE/'cache/entry_water',HERE/'cache/water') and item.match('F[0-9][0-9][0-9][0-9].npz'):
            try:
                os.link(item,dest)
                continue
            except OSError:
                pass
        shutil.copyfile(item,dest)
    return target/HERE.relative_to(root)


def check_copy(options):
    base=HERE/'.work'
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='check-',dir=base) as folder:
        run=prepare(Path(folder)/'Naiwa_Final')
        child=[sys.executable,str(run/'produce.py'),*options,'--refresh-evidence']
        subprocess.run(child,cwd=run,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),check=True)
    print('Completed in a private review directory. The released evidence is unchanged.',flush=True)

