"""Render the entire cached simulation from one camera. Run with --blender PATH."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
from contextlib import ExitStack,contextmanager
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parents[1]
from rendering.fixed_side_camera import camera_pose
from film.lotus_frame_inputs import common_digest, frame_digest, sha
from film.playback_timing import PHYSICAL_FPS as PHYSICS_FPS

CANONICAL = HERE/'.render_work/fixed_side'
WORK = Path(os.environ.get('NAIWA_FIXED_SIDE_WORK',CANONICAL)).resolve()
SECTIONS = ('entry','rabbit')
SHARED_ENTRY_STILLS = (0,34,70,143)
WIDTH, SAMPLES = 1280, 40
HEIGHT = None
WORKER_SCRIPT = Path(__file__).resolve()


def camera_id():
    eye, target, lens = camera_pose()
    parameters = json.dumps([list(eye), list(target), lens], separators=(',', ':'))
    return 'fixed_side_' + hashlib.sha256(parameters.encode()).hexdigest()


def worker(section, frames):
    from rendering import render_lotus
    # The production renderer delegates named still-camera poses to this function.
    # Keep the camera adapter local to this Blender process.
    shot = camera_id()
    normal_pose = render_lotus.camera_pose
    render_lotus.camera_pose = lambda name: camera_pose() if name == shot else normal_pose(name)
    try:
        render_lotus.main(SimpleNamespace(
            section=section, frames=frames, shot=shot, output=WORK / section,
            width=WIDTH, samples=SAMPLES, cpu=os.environ.get('NAIWA_CYCLES_CPU')=='1', trial=None, proxy_water=False,
            still=False, shadow_test=False, water=HERE/'cache/water',
            lotus=HERE/'cache/lotus.npz', contact=HERE/'cache/contact.npz',
        ))
    finally:
        render_lotus.camera_pose = normal_pose


class FrameInputs(dict):
    """Default GPU signatures plus the corresponding CPU Cycles signatures.

    The selected OpenImageDenoise device is part of each signed frame.
    A CPU render can share a shot with GPU source frames, but the two
    fingerprints cannot be exchanged by just relabeling a manifest row.
    """
    def __init__(self, cpu_common):
        super().__init__()
        self.cpu_common=cpu_common

    def signature(self, i, denoiser):
        digest,water_hash,_=self[i]
        if denoiser=='OPENIMAGEDENOISE_GPU':
            return digest
        if denoiser=='OPENIMAGEDENOISE_CPU':
            return frame_digest(self.cpu_common,water_hash,i)
        raise ValueError(f'Unrecognized Cycles denoiser device: {denoiser}')


def inputs(section,*,source_manifest=None):
    entry = section == 'entry'
    water = HERE / ('cache/entry_water' if entry else 'cache/water')
    track = water/'body_coupled.npz' if entry else HERE/'cache/contact.npz'
    leaf = water/'lotus.npz' if entry else HERE/'cache/lotus.npz'
    with np.load(track,allow_pickle=False) as source:
        times=np.asarray(source['time'],float)
    if times.ndim!=1 or len(times)<2 or not np.allclose(times,np.arange(len(times))/PHYSICS_FPS,atol=2.e-6,rtol=0):
        raise ValueError(f'{section}: physics samples must lie on the continuous 24 Hz clock.')
    for filename in (leaf,water/'water_gauges.npz'):
        with np.load(filename,allow_pickle=False) as source:
            if source['time'].shape!=times.shape or not np.allclose(times,source['time'],atol=2.e-6,rtol=0):
                raise ValueError(f'The water, leaf and rigid bodies use different clocks: {filename}')
    manifest=water/'manifest.json'
    record=json.loads(manifest.read_text())
    track_hash=sha(track)
    if entry:
        released=json.loads((water/'lotus_ready.json').read_text())
        if any(sha(water/name)!=value for name,value in released.items()):
            raise ValueError('The entry solids or water changed after release.')
    else:
        proof=json.loads((HERE/'results/exact_water_contact.json').read_text())
        if (record.get('contact_sha256')!=track_hash or proof.get('driving_contact_sha256')!=track_hash
                or proof.get('water_manifest_sha256')!=sha(manifest) or int(proof.get('frames',0))<len(times)-1):
            raise ValueError('The optical water release was not produced with the current rigid-body trajectory.')
        with np.load(leaf,allow_pickle=False) as state:
            if str(state['contact_sha256'].item())!=track_hash:
                raise ValueError('Rigid bodies and leaf do not share the same physical solve.')
    rows=record['frames']
    if (len(rows)!=len(times) or any(int(r['index'])!=i or abs(float(r['time'])-times[i])>2.e-5
                                    for i,r in enumerate(rows))):
        raise ValueError(f'{section}: the optical water frame sequence is not contiguous.')
    common=common_digest(section,camera_id(),WIDTH,SAMPLES,water,track,leaf,source_manifest=source_manifest)
    expected=FrameInputs(common_digest(section,camera_id(),WIDTH,SAMPLES,water,track,leaf,'OPENIMAGEDENOISE_CPU',source_manifest=source_manifest))
    for i,row in enumerate(rows[:-1]):
        filename=f'F{i:04d}.npz'
        if row['file']!=filename:raise ValueError(f'Unexpected water frame filename {row["file"]}')
        water_hash=sha(water/filename)
        expected[i]=(frame_digest(common,water_hash,i),water_hash,filename)
    return expected


def fully_covered_rows(bunny):
    """Frames where the entire scanned surface lies below the connected local liquid interface."""
    file=HERE/'results'/f'local_surface_rabbit{bunny}.json'
    if not file.is_file():return []
    local=json.loads(file.read_text())
    if local['contact_sha256']!=sha(HERE/'cache/contact.npz') or local['rabbit']!=bunny:
        raise ValueError(f'Stale local water-surface measurement for rabbit {bunny}.')
    return sorted((r for r in local['frames'] if r.get('vertices_exposed')==0),
                  key=lambda r:r['maximum_scan_height_above_connected_water_m'])


def selected(section,count):
    if section=='entry':return sorted(i for i in {*SHARED_ENTRY_STILLS,count-1} if i<count)
    report=json.loads((HERE/'results/resurfacing.json').read_text())
    if (not report.get('passed') or report.get('track_sha256')!=sha(HERE/'cache/contact.npz')
            or report.get('gauges_sha256')!=sha(HERE/'cache/water/water_gauges.npz')
            or report.get('scan_sha256')!=sha(HERE/'cache/scan_closed.npz')):
        raise ValueError('The resurfacing measurements must refer to the current rigid scan, poses and water.')
    rabbits=[r for r in report['bunnies'] if r.get('passed') is True]
    if len(rabbits)<2:
        raise ValueError('The floating-rabbit review needs at least two measured resurfacing events.')
    frames={0,count-1}
    for row in rabbits:
        covered=fully_covered_rows(row['bunny'])
        if covered:frames.add(int(covered[0]['frame']))
        for key in ('submerged_t_s','lowest_com_t_s','afloat_from_t_s'):
            value=float(row[key])
            idx=round(value*PHYSICS_FPS)
            if idx<0 or idx>count:raise ValueError(f'{key} lies outside the physical record.')
            frames.add(min(idx,count-1))
    return sorted(frames)


def correct_image(dest,row,i,expected):
    digest,water_hash,water_file=expected[i]
    device=row.get('denoiser')
    if device not in ('OPENIMAGEDENOISE_GPU','OPENIMAGEDENOISE_CPU'):return False
    if device=='OPENIMAGEDENOISE_CPU':
        if not isinstance(expected,FrameInputs):return False
        digest=expected.signature(i,device)
    eye,focus,lens=camera_pose()
    if (row.get('digest')!=digest or row.get('frame')!=i or row.get('water')!=water_file
            or row.get('water_sha256')!=water_hash or row.get('camera')!=list(eye)
            or row.get('focus')!=list(focus) or row.get('lens')!=lens or row.get('samples')!=SAMPLES
            or row.get('cast_shadow') is not True
            or row.get('renderer')!='Cycles' or not dest.is_file()):
        return False
    with dest.open('rb') as stream:
        header=stream.read(24)
        if len(header)!=24 or header[:8]!=bytes.fromhex('89504e470d0a1a0a'):return False
        if struct.unpack('>II',header[16:24])!=(WIDTH,HEIGHT or WIDTH*9//16):return False
        stream.seek(-12,2)
        if stream.read()!=bytes.fromhex('0000000049454e44ae426082'):return False
    return row.get('png_sha256')==sha(dest)


def pending(section, indices, expected):
    folder = WORK / section
    manifest = folder/'lotus-render.json'
    rows = json.loads(manifest.read_text()) if manifest.is_file() else {}
    missing = []
    for i in indices:
        dest = folder/f'frame_{i:04d}.png'
        row = rows.get(dest.name, {})
        if not correct_image(dest,row,i,expected):
            missing.append(i)
    return missing


def render(blender, section, indices, expected, env):
    remaining = pending(section, indices, expected)
    log = WORK/f'{section}.log'
    with log.open('a', encoding='utf8') as notes:
        while remaining:
            batch = remaining[:12]
            for attempt in range(3):
                # Drop invalid rows before handing off to the legacy renderer,
                # whose own resume check only inspects its digest and PNG bytes.
                manifest=WORK/section/'lotus-render.json'
                if manifest.is_file():
                    rows=json.loads(manifest.read_text())
                    for i in batch:rows.pop(f'frame_{i:04d}.png',None)
                    partial=manifest.with_suffix('.new')
                    partial.write_text(json.dumps(rows,indent=2));partial.replace(manifest)
                subprocess.run([str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                                '-P', str(WORKER_SCRIPT), '--', '--section', section,
                                '--frames', *map(str, batch)], env=env, cwd=HERE,
                               stdout=notes, stderr=subprocess.STDOUT)
                batch = pending(section, batch, expected)
                if not batch:
                    break
            if batch:
                raise RuntimeError(f'Unable to render {section} frame {batch[0]}. See {log}')
            remaining = remaining[12:]


def reuse_entry(folder,expected):
    """Only copy previously rendered entry stills that verify against this version."""
    source=json.loads((folder/'lotus-render.json').read_text())
    target=WORK/'entry';target.mkdir(parents=True,exist_ok=True)
    path=target/'lotus-render.json'
    rows=json.loads(path.read_text()) if path.is_file() else {}
    copied=[]
    for i in SHARED_ENTRY_STILLS:
        name=f'frame_{i:04d}.png'
        if i not in expected or not correct_image(folder/name,source.get(name,{}),i,expected):continue
        if not correct_image(target/name,rows.get(name,{}),i,expected):
            tmp=target/(name+'.partial')
            shutil.copyfile(folder/name,tmp);tmp.replace(target/name)
            rows[name]=source[name]
        copied.append(i)
    partial=path.with_suffix('.new');partial.write_text(json.dumps(rows,indent=2));partial.replace(path)
    print(f'Entry stills that match the current inputs and camera: {copied}',flush=True)

@contextmanager
def section_lock(folder,section):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(section+'.lock')).open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            if not lock.tell():lock.write(b'0');lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def shard_folder(section,index,total):
    return CANONICAL.parent/'fixed_side_shards'/f'{section}_{index:03d}_of_{total:03d}'


def seed_shard(section,ids,expected):
    """Bring verified local/H100 results into their shard without concurrent manifest writes."""
    originals=CANONICAL/section
    source_manifest=originals/'lotus-render.json'
    if not source_manifest.is_file():return
    source_rows=json.loads(source_manifest.read_text())
    target=WORK/section;target.mkdir(parents=True,exist_ok=True)
    manifest=target/'lotus-render.json'
    rows=json.loads(manifest.read_text()) if manifest.exists() else {}
    for i in ids:
        name=f'frame_{i:04d}.png';row=source_rows.get(name)
        if row is None or not correct_image(originals/name,row,i,expected):continue
        if not correct_image(target/name,rows.get(name,{}),i,expected):
            tmp=target/(name+'.partial');shutil.copyfile(originals/name,tmp);tmp.replace(target/name)
            rows[name]=row
    partial=manifest.with_suffix('.new');partial.write_text(json.dumps(rows,indent=2));partial.replace(manifest)


def merge_shards(section,total,expected):
    target=CANONICAL/section;target.mkdir(parents=True,exist_ok=True)
    chosen={}
    for k in range(total):
        folder=shard_folder(section,k,total)/section
        rows=json.loads((folder/'lotus-render.json').read_text())
        for i in list(expected)[k::total]:
            name=f'frame_{i:04d}.png';row=rows.get(name,{})
            if not correct_image(folder/name,row,i,expected):raise ValueError(f'Invalid shard source: {folder/name}')
            chosen[name]=(folder/name,row)
    dest=target/'lotus-render.json'
    rows=json.loads(dest.read_text()) if dest.exists() else {}
    for name,(source,row) in chosen.items():
        tmp=target/(name+'.partial')
        if not (target/name).is_file() or sha(target/name)!=row['png_sha256']:
            shutil.copyfile(source,tmp);tmp.replace(target/name)
        rows[name]=row
    partial=dest.with_suffix('.new');partial.write_text(json.dumps(rows,indent=2));partial.replace(dest)


def main(blender, preview, sections, reused, verify, shard, merge):
    global WORK
    if shard is not None:
        k,n=shard
        WORK=shard_folder(sections[0],k,n)
    WORK.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    env['NAIWA_FIXED_SIDE_WORK']=str(WORK)
    for var, name in [('OPTIX_CACHE_PATH', 'optix-cache'), ('CUDA_CACHE_PATH', 'cuda-cache')]:
        path = WORK.parent/name
        path.mkdir(exist_ok=True)
        env[var] = str(path)
    expected = {section: inputs(section) for section in sections}
    with ExitStack() as locks:
        for section in sections:locks.enter_context(section_lock(WORK,section))
        if reused:reuse_entry(reused,expected['entry'])
        for section,table in expected.items():
            ids=list(table) if shard is None else list(table)[k::n]
            if shard is not None:seed_shard(section,ids,table)
            if merge:merge_shards(section,merge,table)
            if verify or merge:
                missing=pending(section,ids,table)
                print(f'{section}: {len(ids)-len(missing)}/{len(ids)} verified.',flush=True)
                if missing:raise ValueError(f'{section} needs {len(missing)} additional valid frames.')
                continue
            keys=sorted(set(selected(section,len(table))).intersection(ids))
            render(blender,section,keys,table,env)
            if section=='rabbit' and shard is None:
                from film.encode_fixed_side import export_event_stills
                with np.load(HERE/'cache/entry_water/body_coupled.npz') as entry:
                    export_event_stills(len(entry['time'])-1,table)
            if not preview:render(blender,section,ids,table,env)
        if verify or preview or tuple(sections)!=SECTIONS:return
        with (WORK/'encode.log').open('w', encoding='utf8') as log:
            subprocess.run([str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                            '-P', str(HERE/'film/encode_fixed_side.py')], cwd=HERE, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    if '--' in sys.argv:
        parser.add_argument('--section', choices=SECTIONS, required=True)
        parser.add_argument('--frames', nargs='+', type=int, required=True)
        args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
        worker(args.section, args.frames)
    else:
        parser.add_argument('--blender', type=Path, default=Path('blender'))
        parser.add_argument('--only',choices=SECTIONS)
        parser.add_argument('--verify',action='store_true')
        parser.add_argument('--reuse-entry',type=Path,help='Check four matching original fixed-camera entry PNGs.')
        distribution=parser.add_mutually_exclusive_group()
        distribution.add_argument('--shard',nargs=2,type=int,metavar=('ZERO_BASED_TASK','TASKS'),
                                  help='Independent output and log per Slurm array task; requires --only.')
        distribution.add_argument('--merge-shards',type=int,metavar='TASKS',
                                  help='Verify and merge every task before encoding.')
        parser.add_argument('--preview', action='store_true', help='Render only the framing check frames.')
        args = parser.parse_args()
        sections=(args.only,) if args.only else SECTIONS
        if args.reuse_entry and 'entry' not in sections:parser.error('--reuse-entry needs the entry section.')
        if args.shard and (not args.only or not 0<=args.shard[0]<args.shard[1]):
            parser.error('--shard requires --only SECTION and 0 <= TASK < TASKS')
        if args.merge_shards is not None and args.merge_shards<1:parser.error('TASKS must be positive')
        if args.merge_shards and WORK!=CANONICAL:parser.error('Merge into the canonical working directory.')
        main(args.blender,args.preview,sections,args.reuse_entry,args.verify,args.shard,args.merge_shards)
