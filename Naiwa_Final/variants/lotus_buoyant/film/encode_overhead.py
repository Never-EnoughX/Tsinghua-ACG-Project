"""Encode the verified overhead camera frames and compare each decoded picture with its source PNG."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parents[1]
from film.encode_fixed_side import media_clock, scene_settings
from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED

WIDTH = 1280
HEIGHT = 720
SECTIONS = ('entry', 'rabbit')


def encode_sequences(work, counts, output):
    import bpy
    from film.assemble_film import add_sequence

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene_settings(scene)
    sequence = scene.sequence_editor_create()
    first = 1
    for section, count in zip(SECTIONS, counts):
        add_sequence(sequence, f'Overhead {section}', work/section, count, first)
        first += count
    scene.frame_start = 1
    scene.frame_end = first - 1
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.ffmpeg.constant_rate_factor = 'HIGH'
    scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
    scene.render.filepath = str(output)
    bpy.ops.render.render(animation=True)


def compare_decoded(movie, work, counts):
    import bpy
    from checks.check_movie import rgb

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene_settings(scene)
    strip = scene.sequence_editor_create().strips.new_movie('Overhead playback', str(movie), channel=1, frame_start=1)
    media = strip.elements[0]
    if (strip.frame_duration != sum(counts) or abs(strip.fps - float(DISPLAY_FPS)) > .0001
            or (media.orig_width, media.orig_height) != (WIDTH, HEIGHT)):
        raise ValueError('Decoded movie differs from the source count, display rate or resolution.')
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 0
    decoded = movie.parent/'decoded.png'
    scene.render.filepath = str(decoded)
    scores = []
    for section, count in zip(SECTIONS, counts):
        for index in range(count):
            scene.frame_set(1 + len(scores))
            bpy.ops.render.render(write_still=True)
            actual = rgb(decoded)
            if not np.isfinite(actual).all() or np.std(actual) < .025:
                raise ValueError(f'Blank or non-finite picture at {section} frame {index}.')
            source = work/section/f'frame_{index:04d}.png'
            mse = float(np.mean((actual - rgb(source))**2))
            psnr = -10 * math.log10(max(mse, 1.e-12))
            if not math.isfinite(psnr) or psnr < 26:
                raise ValueError(f'Decoded {section} frame {index} differs from its source ({psnr:.2f} dB).')
            scores.append(round(psnr, 3))
    # Release the decoder's file handle before moving the checked movie on Windows.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return scores


def run():
    from rendering.overhead_camera import camera_pose
    from rendering.render_overhead import WORK, inputs, pending

    work = Path(WORK)
    eye, focus, lens = camera_pose()
    if not np.allclose(eye[:2], focus[:2], atol=1.e-8, rtol=0) or eye[2] <= focus[2]:
        raise ValueError('The camera must look vertically downward in both sections.')
    tables = {section: inputs(section) for section in SECTIONS}
    counts = [len(tables[s]) for s in SECTIONS]
    if counts != [144, 324]:
        raise ValueError(f'Expected 144 entry frames and 324 rabbit frames; got {counts}.')
    manifests = {s: work/s/'lotus-render.json' for s in SECTIONS}
    hashes = {s: sha(file) for s, file in manifests.items()}
    for section, expected in tables.items():
        rows = json.loads(manifests[section].read_text(encoding='utf8'))
        if set(rows) != {f'frame_{i:04d}.png' for i in expected}:
            raise ValueError(f'{section} has missing or unexpected frames in its render manifest.')
        gaps = pending(section, list(expected), expected)
        if gaps:
            raise ValueError(f'{section}: {len(gaps)} images failed the optical, camera or PNG checks: {gaps[:8]}.')

    count = sum(counts)
    destination = HERE/'Naiwa_Lotus_Buoyant_Overhead.mp4'
    report = HERE/'results/overhead_playback.json'
    report.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='.overhead-encoding-', dir=HERE) as directory:
        temp = Path(directory)
        movie = temp/'overhead.mp4'
        encode_sequences(work, counts, movie)
        clock = media_clock(movie, count)
        scores = compare_decoded(movie, work, counts)
        if hashes != {s: sha(file) for s, file in manifests.items()}:
            raise ValueError('The merged source manifests changed during encoding.')
        for section, expected in tables.items():
            if inputs(section) != expected or pending(section, list(expected), expected):
                raise ValueError(f'{section}: source physics, optics, camera or images changed during encoding.')
        proof = dict(
            file=destination.name, sha256=sha(movie), width=WIDTH, height=HEIGHT,
            display_fps=str(DISPLAY_FPS), physical_fps=PHYSICAL_FPS, playback_speed=str(PLAYBACK_SPEED),
            frames=count, entry_frames=counts[0], rabbit_frames=counts[1],
            physical_seconds=count/PHYSICAL_FPS, display_seconds=float(count/DISPLAY_FPS),
            camera=[list(eye), list(focus), float(lens)], view_direction_world=[0., 0., -1.],
            mp4_clock=clock, decoded_frames=len(scores), minimum_psnr_db=min(scores),
            psnr_db_by_frame=scores, input_manifests_sha256=hashes,
            contact_sha256=sha(HERE/'cache/contact.npz'),
            entry_water_manifest_sha256=sha(HERE/'cache/entry_water/manifest.json'),
            water_manifest_sha256=sha(HERE/'cache/water/manifest.json'))
        result = temp/'playback.json'
        result.write_text(json.dumps(proof, indent=2, allow_nan=False), encoding='utf8')
        os.replace(movie, destination)
        os.replace(result, report)
    print(f'{destination.name}: {count} verified overhead pictures, minimum PSNR {min(scores):.3f} dB.', flush=True)


if __name__ == '__main__':
    run()
