"""Encode a fixed camera at its native dimensions, using the project's verified sequence and playback checks."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from encode_fixed_side import media_clock, scene_settings
from lotus_frame_inputs import sha
from playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED

SECTIONS = ('entry', 'rabbit')


def native_module(filename, width, height):
    # The two previously delivered readers use their module's dimensions for
    # PNG/decoder validation. Use private instances to keep those readers
    # intact even when different camera sizes share the same Blender process.
    spec = importlib.util.spec_from_file_location(f'_native_{filename}_{width}_{height}', HERE/f'{filename}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.WIDTH, module.HEIGHT = width, height
    return module


def set_scene_size(scene, width, height):
    scene_settings(scene)
    scene.render.resolution_x = width
    scene.render.resolution_y = height


def encode_sequences(work, counts, output, *, width, height, label, quality):
    import bpy

    assembly = native_module('assemble_film', width, height)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    set_scene_size(scene, width, height)
    sequence = scene.sequence_editor_create()
    first = 1
    for section, count in zip(SECTIONS, counts):
        assembly.add_sequence(sequence, f'{label} {section}', work/section, count, first)
        first += count
    scene.frame_start = 1
    scene.frame_end = first - 1
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.ffmpeg.constant_rate_factor = quality
    scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
    scene.render.filepath = str(output)
    bpy.ops.render.render(animation=True)


def compare_decoded(movie, work, counts, *, width, height):
    reader = native_module('encode_overhead', width, height)
    reader.scene_settings = lambda scene: set_scene_size(scene, width, height)
    return reader.compare_decoded(movie, work, counts)


def encode_view(renderer, camera, *, name, width, height, quality='HIGH', samples=None):
    """Write and verify one fixed camera at its native pixel dimensions."""
    work = Path(renderer.WORK)
    eye, focus, lens = camera
    direction = np.asarray(focus, dtype=float) - np.asarray(eye, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1.e-9:
        raise ValueError('Invalid camera viewing direction.')
    direction /= np.linalg.norm(direction)
    if (renderer.WIDTH != width or height != (getattr(renderer,'HEIGHT',None) or width * 9 // 16)
            or min(width,height)<=0 or width%2 or height%2
            or (samples is not None and renderer.SAMPLES != samples)):
        raise ValueError('The camera renderer and encoder disagree on resolution or sampling.')
    tables = {section: renderer.inputs(section) for section in SECTIONS}
    counts = [len(tables[s]) for s in SECTIONS]
    if counts != [144, 324]:
        raise ValueError(f'Expected 144 entry frames and 324 rabbit frames; got {counts}.')
    manifests = {s: work/s/'lotus-render.json' for s in SECTIONS}
    hashes = {s: sha(file) for s, file in manifests.items()}
    for section, expected in tables.items():
        rows = json.loads(manifests[section].read_text(encoding='utf8'))
        if set(rows) != {f'frame_{i:04d}.png' for i in expected}:
            raise ValueError(f'{section} has missing or unexpected frames in its render manifest.')
        gaps = renderer.pending(section, list(expected), expected)
        if gaps:
            raise ValueError(f'{section}: {len(gaps)} images failed the optical, camera or PNG checks: {gaps[:8]}.')

    count = sum(counts)
    destination = HERE/f'Naiwa_Lotus_Buoyant_{name}.mp4'
    report = HERE/'results'/f'{name.lower()}_playback.json'
    report.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=f'.{name.lower()}-encoding-', dir=HERE) as directory:
        temp = Path(directory)
        movie = temp/f'{name.lower()}.mp4'
        encode_sequences(work, counts, movie, width=width, height=height, label=name, quality=quality)
        clock = media_clock(movie, count)
        scores = compare_decoded(movie, work, counts, width=width, height=height)
        if hashes != {s: sha(file) for s, file in manifests.items()}:
            raise ValueError('The merged source manifests changed during encoding.')
        for section, expected in tables.items():
            if renderer.inputs(section) != expected or renderer.pending(section, list(expected), expected):
                raise ValueError(f'{section}: source physics, optics, camera or images changed during encoding.')
        proof = dict(
            file=destination.name, sha256=sha(movie), width=width, height=height,
            display_fps=str(DISPLAY_FPS), physical_fps=PHYSICAL_FPS, playback_speed=str(PLAYBACK_SPEED),
            frames=count, entry_frames=counts[0], rabbit_frames=counts[1],
            physical_seconds=count/PHYSICAL_FPS, display_seconds=float(count/DISPLAY_FPS),
            camera=[list(eye), list(focus), float(lens)], view_direction_world=direction.tolist(),
            mp4_clock=clock, decoded_frames=len(scores), minimum_psnr_db=min(scores),
            psnr_db_by_frame=scores, input_manifests_sha256=hashes,
            contact_sha256=sha(HERE/'cache/contact.npz'),
            entry_water_manifest_sha256=sha(HERE/'cache/entry_water/manifest.json'),
            water_manifest_sha256=sha(HERE/'cache/water/manifest.json'))
        if samples is not None:
            proof.update(samples=samples, h264_quality=quality)
        result = temp/'playback.json'
        result.write_text(json.dumps(proof, indent=2, allow_nan=False), encoding='utf8')
        os.replace(movie, destination)
        os.replace(result, report)
    print(f'{destination.name}: {count} verified {name.lower()} pictures, minimum PSNR {min(scores):.3f} dB.', flush=True)
