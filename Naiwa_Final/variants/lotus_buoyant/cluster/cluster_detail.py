"""H100 preview, distributed rendering and verified delivery of the oblique detail film."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import shutil
import subprocess
import zipfile

from cluster.cluster_overhead import COUNTS, rows, write_json
from film.lotus_frame_inputs import sha
from rendering.render_fixed_side import section_lock
from rendering.render_detail import camera_id, correct_image, inputs


HERE = Path(__file__).resolve().parents[1]
WORK = HERE / '.render_work' / 'detail'
SHARDS = WORK.with_name('detail_shards')
PREVIEWS = WORK.with_name('detail_trials')
TRIAL_FRAMES = {'rabbit': [34, 198, 250, 28], 'entry': [34, 0]}
MOVIE = HERE / 'Naiwa_Lotus_Buoyant_Detail.mp4'
PROOF = HERE / 'results/detail_playback.json'


def link_frame(src, dest):
    temp = dest.with_suffix('.incoming')
    temp.unlink(missing_ok=True)
    try:
        os.link(src, temp)
    except OSError:
        shutil.copyfile(src, temp)
    temp.replace(dest)


def render_frames(blender, work, section, indices, source):
    folder = work / section
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NAIWA_DETAIL_WORK=str(work))
    cmd = [str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
           '-P', str(HERE / 'rendering/render_detail.py'), '--', '--section', section, '--frames']

    def missing(batch):
        manifest = rows(folder)
        return [i for i in batch if not correct_image(folder / f'frame_{i:04d}.png',
                manifest.get(f'frame_{i:04d}.png', {}), i, source)]

    with section_lock(work, section):
        remaining = missing(indices)
        # A fresh process recovers unfinished frames if the driver exits during a batch.
        for size in (18, 6, 1):
            if not remaining:
                break
            for start in range(0, len(remaining), size):
                batch = remaining[start:start + size]
                manifest = rows(folder)
                for i in batch:
                    manifest.pop(f'frame_{i:04d}.png', None)
                write_json(folder / 'lotus-render.json', manifest)
                subprocess.run(cmd + list(map(str, batch)), cwd=HERE, env=env, check=False)
            remaining = missing(remaining)
        if remaining:
            raise RuntimeError(f'Invalid {section} frames in {work}: {remaining}')
    print(f'{section} {work.name}: {len(indices)} verified detail frames.', flush=True)


def render_lane(blender, lane, lanes):
    work = SHARDS / str(lane)
    trial = PREVIEWS / camera_id()
    sections = tuple(COUNTS) if lane % 2 == 0 else tuple(reversed(COUNTS))
    for section in sections:
        source = inputs(section)
        if list(source) != list(range(COUNTS[section])):
            raise ValueError('Invalid physical input sequence')
        indices = list(range(lane, len(source), lanes))
        folder = work / section
        folder.mkdir(parents=True, exist_ok=True)
        with section_lock(work, section):
            manifest = rows(folder)
            preview = rows(trial / section)
            for i in set(indices).intersection(TRIAL_FRAMES[section]):
                name = f'frame_{i:04d}.png'
                path = trial / section / name
                if correct_image(path, preview.get(name, {}), i, source):
                    link_frame(path, folder / name)
                    manifest[name] = preview[name]
            write_json(folder / 'lotus-render.json', manifest)
        render_frames(blender, work, section, indices, source)


def assemble(blender, lanes, package):
    for section, count in COUNTS.items():
        table = inputs(section)
        if list(table) != list(range(count)):
            raise ValueError(f'Unexpected physical sequence for {section}')
        folder = WORK / section
        folder.mkdir(parents=True, exist_ok=True)
        with section_lock(WORK, section):
            combined = {}
            for lane in range(lanes):
                shard = SHARDS / str(lane) / section
                manifest = rows(shard)
                for i in range(lane, count, lanes):
                    name = f'frame_{i:04d}.png'
                    src = shard / name
                    row = manifest.get(name, {})
                    if not correct_image(src, row, i, table):
                        raise ValueError(f'Source or pixels are stale: {src}')
                    link_frame(src, folder / name)
                    combined[name] = row
            write_json(folder / 'lotus-render.json', combined)
    subprocess.run([str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                    '-P', str(HERE / 'film/encode_detail.py')], cwd=HERE, check=True,
                   env=dict(os.environ, NAIWA_DETAIL_WORK=str(WORK)))
    qa = json.loads(PROOF.read_text())
    if (qa['sha256'] != sha(MOVIE) or qa['frames'] != 468 or qa['decoded_frames'] != 468
            or (qa['width'], qa['height']) != (1920, 1080)):
        raise ValueError('MP4 failed delivery checks')
    tmp = package.with_suffix('.pending')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(MOVIE, MOVIE.name)
        z.write(PROOF, PROOF.relative_to(HERE).as_posix())
        for section in COUNTS:
            z.write(WORK / section / 'lotus-render.json', f'results/detail_inputs/{section}.json')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError('Corrupt delivery archive')
    tmp.replace(package)
    print(f'{package}: {sha(package)}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=['preview', 'render', 'encode'])
    p.add_argument('--blender', type=Path, required=True)
    p.add_argument('--lanes', type=int, default=8)
    p.add_argument('--lane', type=int)
    p.add_argument('--package', type=Path)
    a = p.parse_args()
    blender = a.blender.resolve()
    if a.task == 'preview':
        for section, frames in TRIAL_FRAMES.items():
            render_frames(blender, PREVIEWS / camera_id(), section, frames, inputs(section))
    elif a.task == 'render':
        if a.lane is None or not 0 <= a.lane < a.lanes:
            p.error('Specify a valid zero-based lane')
        render_lane(blender, a.lane, a.lanes)
    else:
        if a.lanes < 1 or not a.package:
            p.error('Specify a positive lane count and a delivery package')
        assemble(blender, a.lanes, a.package.resolve())
