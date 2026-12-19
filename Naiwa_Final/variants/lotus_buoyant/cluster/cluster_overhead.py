"""Distribute a single overhead view across H100s and assemble the same physical samples."""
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

from film.lotus_frame_inputs import sha
from rendering.render_fixed_side import section_lock
from rendering.render_overhead import correct_image, inputs


HERE = Path(__file__).resolve().parents[1]
WORK = HERE / '.render_work' / 'overhead'
SHARDS = WORK.with_name('overhead_shards')
COUNTS = {'entry': 144, 'rabbit': 324}
FIRST_LOOK = {'entry': (34, 51, 0, 77), 'rabbit': (96, 103, 202, 249)}
MOVIE = HERE / 'Naiwa_Lotus_Buoyant_Overhead.mp4'
PROOF = HERE / 'results' / 'overhead_playback.json'


def rows(folder):
    path = folder / 'lotus-render.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path, record):
    temp = path.with_suffix('.new')
    temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
    temp.replace(path)


def check_indices(folder, indices, source):
    manifest = rows(folder)
    missing = []
    for index in indices:
        filename = f'frame_{index:04d}.png'
        if not correct_image(folder / filename, manifest.get(filename, {}), index, source):
            missing.append(index)
    return missing


def render_section(section, lane, lanes, blender):
    source = inputs(section)
    indices = list(range(lane, COUNTS[section], lanes))
    if list(source) != list(range(COUNTS[section])):
        raise ValueError(f'Unexpected {section} physical sample count or order')
    work = SHARDS / str(lane)
    folder = work / section
    folder.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, NAIWA_OVERHEAD_WORK=str(work))
    with section_lock(work, section):
        missing = check_indices(folder, indices, source)
        first = [i for i in FIRST_LOOK[section] if i in missing]
        ordered = first + [i for i in missing if i not in first]
        for start in range(0, len(ordered), 30):
            batch = ordered[start:start + 30]
            manifest = rows(folder)
            for index in batch:
                manifest.pop(f'frame_{index:04d}.png', None)
            write_json(folder / 'lotus-render.json', manifest)
            cmd = [str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                   '-P', str(HERE / 'rendering/render_overhead.py'), '--', '--section', section, '--frames']
            subprocess.run(cmd + list(map(str, batch)), cwd=HERE, env=env, check=False)
            # Recover any unfinished exposure in a clean Blender process.
            for index in check_indices(folder, batch, source):
                subprocess.run(cmd + [str(index)], cwd=HERE, env=env, check=True)
            unverified = check_indices(folder, batch, source)
            if unverified:
                raise RuntimeError(f'{section} lane {lane} could not verify frames {unverified}')
        print(f'{section} lane {lane}: {len(indices)} validated overhead exposures.', flush=True)


def merge_section(section, lanes):
    source = inputs(section)
    if list(source) != list(range(COUNTS[section])):
        raise ValueError(f'{section}: incomplete set of physical inputs')
    target = WORK / section
    target.mkdir(parents=True, exist_ok=True)
    combined = {}
    with section_lock(WORK, section):
        for lane in range(lanes):
            folder = SHARDS / str(lane) / section
            src_rows = rows(folder)
            for index in range(lane, len(source), lanes):
                name = f'frame_{index:04d}.png'
                src = folder / name
                row = src_rows.get(name, {})
                if not correct_image(src, row, index, source):
                    raise ValueError(f'Invalid overhead exposure: {src}')
                tmp = target / (name + '.new')
                tmp.unlink(missing_ok=True)
                try:
                    os.link(src, tmp)
                except OSError:
                    shutil.copyfile(src, tmp)
                tmp.replace(target / name)
                combined[name] = row
        write_json(target / 'lotus-render.json', combined)


def encode(blender, lanes, package):
    for section in COUNTS:
        merge_section(section, lanes)
    subprocess.run([str(blender), '-b', '--factory-startup', '--python-exit-code', '1',
                    '-P', str(HERE / 'film/encode_overhead.py')], cwd=HERE, check=True,
                   env=dict(os.environ, NAIWA_OVERHEAD_WORK=str(WORK)))
    proof = json.loads(PROOF.read_text())
    if (proof['sha256'] != sha(MOVIE) or proof['decoded_frames'] != sum(COUNTS.values())
            or proof['frames'] != sum(COUNTS.values())):
        raise ValueError('Final movie does not match the decoded-frame report')
    temp = package.with_suffix('.pending')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.write(MOVIE, MOVIE.name)
        archive.write(PROOF, PROOF.relative_to(HERE).as_posix())
        for section in COUNTS:
            archive.write(WORK / section / 'lotus-render.json', f'results/overhead_inputs/{section}.json')
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError('Final package CRC mismatch')
    temp.replace(package)
    print(f'{package}: {sha(package)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('render', 'encode'))
    parser.add_argument('--blender', type=Path, required=True)
    parser.add_argument('--lanes', type=int, default=4)
    parser.add_argument('--lane', type=int)
    parser.add_argument('--package', type=Path)
    args = parser.parse_args()
    if args.lanes < 1:
        parser.error('At least one lane is required.')
    if args.task == 'render':
        if args.lane is None or not 0 <= args.lane < args.lanes:
            parser.error('Set --lane to a valid zero-based lane number.')
        order = tuple(COUNTS) if args.lane % 2 == 0 else tuple(reversed(COUNTS))
        for part in order:
            render_section(part, args.lane, args.lanes, args.blender.resolve())
    else:
        if args.package is None:
            parser.error('Encoding requires an output ZIP path.')
        encode(args.blender.resolve(), args.lanes, args.package.resolve())
