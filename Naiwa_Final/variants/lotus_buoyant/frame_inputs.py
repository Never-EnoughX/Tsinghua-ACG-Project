"""Shared signature for an optics script, calibrated stage, and simulation frame."""
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ENTRY=HERE.parent/'tank_entry_v3'


def common_digest(stage,contact,gauge,width,samples,angle,layout,plan=None,legacy=False):
    sign=hashlib.sha256()
    for p in (Path(__file__),HERE/'render_bunnies.py',ENTRY/'render_entry.py',ENTRY/'tank_bounds.py',HERE.parent/'tank_entry_v2/render_entry.py',
              HERE.parent/'tank_entry/render_entry.py',ROOT/'build_film.py',ROOT/'prop_art.py',
              HERE/'film_camera.py',HERE/'studio_prop.py',HERE/'cradle_surface.py',
              HERE/'simulate_cradle.py',ROOT/'assets/naiwa/Naiwa.obj',
              ROOT/'assets/naiwa/Naiwa.mtl',ROOT/'assets/naiwa/Naiwa_Albedo.png',
              ROOT/'assets/bunny/bunny.ply',HERE/'close_scan.py',HERE/'cache/scan_closed.npz',
              HERE/'tank_stage.py',HERE/'plan_rolloff_shots.py',plan or HERE/'cache/camera.npz',stage,contact):
        sign.update(p.read_bytes())
    if not legacy:sign.update((HERE/'wall_optics.py').read_bytes())
    sign.update(str((width,samples,angle,layout,legacy)).encode())
    sign.update(gauge.read_bytes())
    return sign


def frame_digest(common,path):
    key=common.copy()
    key.update(path.read_bytes())
    return key.hexdigest()
