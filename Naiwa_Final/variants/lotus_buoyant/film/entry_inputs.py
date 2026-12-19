"""Input signature for direct, reproducible glass-tank entry images."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parents[1]
ASSETS=HERE.parents[1]/'assets/naiwa'


def entry_files(cache,full=True):
    manifest=cache/'manifest.json'
    if not manifest.is_file():return None
    table=json.loads(manifest.read_text(encoding='utf8'))['frames']
    files={int(r.get('index',round(r.get('time',j/24)*24))):cache/r['file'] for j,r in enumerate(table)}
    if full and not set(range(145))<=set(files):
        raise ValueError('The 6 s seam state is absent from the entry manifest')
    return files


def entry_stamp(cache,width,samples,angle,legacy,physics=None):
    digest=hashlib.sha256()
    physics=physics or cache
    sources=(Path(__file__),HERE/'rendering/render_entry_film.py',HERE/'rendering/tank_stage.py',
             HERE/'rendering/render_entry.py',HERE/'rendering/render_entry_surface.py',
             HERE/'rendering/render_entry_base.py',HERE/'rendering/entry_camera.py',
             HERE/'fluid/tank_bounds.py',HERE.parents[1]/'build_film.py',physics/'body_coupled.npz',
             physics/'water_gauges.npz',ASSETS/'Naiwa.obj',ASSETS/'Naiwa.mtl',ASSETS/'Naiwa_Albedo.png')
    for path in sources:digest.update(path.read_bytes())
    manifest=cache/'manifest.json'
    if manifest.is_file():digest.update(manifest.read_bytes())
    if not legacy:digest.update((HERE/'rendering/wall_optics.py').read_bytes())
    digest.update(str((angle,width,samples,legacy)).encode())
    return digest
