"""Frame provenance shared by the renderer, its resume path and the independent final check."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from entry_inputs import entry_files

HERE=Path(__file__).resolve().parent
RASTER=['cache/plant_material/blade_pigment.png','cache/plant_material/blade_relief.png']
SCENE=['render_lotus.py','plant_mesh.py','plant_look.py','leaf_atlas.py','lotus_geometry.py','lotus_binding.py','lotus_side_camera.py',
       'tank_stage.py','wall_optics.py','render_bunnies.py','lotus_frame_inputs.py','showcase_stage.py',
       'render_entry.py','render_entry_surface.py','render_entry_base.py',
       'tank_bounds.py','../../build_film.py','../../assets/naiwa/Naiwa.obj',
       '../../assets/naiwa/Naiwa.mtl','../../assets/naiwa/Naiwa_Albedo.png','cache/scan_closed.npz',
       'cache/lotus_reference.npz',*RASTER]


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def archived_sources(manifest):
    """Only a byte-identical published input table can use pre-merge source hashes."""
    if manifest is None:
        return {}
    record = HERE/'results/render_provenance.json'
    if not record.is_file():
        return {}
    frozen = json.loads(record.read_text(encoding='utf8'))
    key = manifest.parent.name + '/' + manifest.name
    if frozen['tables'].get(key) != sha(manifest):
        return {}
    return frozen['sources']


def common_digest(section,shot,width,samples,water,track,leaf,post='OPENIMAGEDENOISE_GPU',*,source_manifest=None):
    digest=hashlib.sha256()
    camera=['lotus_rabbit_camera.py'] if (section,shot)==('rabbit','film') else []
    for name in ('showcase','fixed_side','detail','overhead'):
        if shot.startswith(name+'_'):
            camera.extend([name+'_camera.py','render_'+name+'.py'])
            if name!='fixed_side':camera.append('render_fixed_side.py')
            break
    archived = archived_sources(source_manifest)
    for name in (*SCENE,*camera):
        value = sha(HERE/name)
        if name in archived:
            record = archived[name]
            if value != record['merged_sha256']:
                raise ValueError(f'Changed renderer since scene consolidation: {name}')
            value = record['rendered_sha256']
        digest.update(bytes.fromhex(value))
    for p in (water/'water_gauges.npz',track,leaf):
        if p is not None:digest.update(bytes.fromhex(sha(p)))
    digest.update(json.dumps([section,shot,width,samples,post],separators=(',',':')).encode())
    return digest.digest()


def frame_digest(common,water_hash,index):
    return hashlib.sha256(common+water_hash.encode()+str(index).encode()).hexdigest()


def validate(section,width,samples):
    entry=section=='entry'
    water=HERE/('cache/entry_water' if entry else 'cache/water')
    track=water/'body_coupled.npz' if entry else HERE/'cache/contact.npz'
    leaf=water/'lotus.npz' if entry else HERE/'cache/lotus.npz'
    folder=HERE/('cache/entry_frames' if entry else '.render_work/film')
    report=json.loads((folder/'lotus-render.json').read_text())
    files=entry_files(water) if entry else None
    common=common_digest(section,'film',width,samples,water,track,leaf)
    with np.load(track) as z:count=len(z['time'])-1
    checked=0
    for i in range(count):
        source=files[i] if files else water/f'F{i:04d}.npz';dest=folder/f'frame_{i:04d}.png'
        record=report[dest.name];physical=frame_digest(common,sha(source),i)
        with dest.open('rb') as f:header=f.read(24);f.seek(-12,2);end=f.read(12)
        valid=(header[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',header[16:])==(width,round(width*9/16))
               and end==bytes.fromhex('0000000049454e44ae426082') and record.get('digest')==physical
               and record.get('png_sha256')==sha(dest) and record.get('cast_shadow') is True
               and record.get('denoiser')=='OPENIMAGEDENOISE_GPU')
        if not valid:raise ValueError(f'{section} frame {i} does not match its final inputs and pixels')
        checked+=1
    return dict(section=section,width=width,samples=samples,count=checked)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--section',choices=['entry','rabbit','both'],default='both')
    p.add_argument('--width',type=int,default=1280);p.add_argument('--samples',type=int,default=40)
    a=p.parse_args()
    print(json.dumps([validate(s,a.width,a.samples) for s in (['entry','rabbit'] if a.section=='both' else [a.section])],indent=2))
