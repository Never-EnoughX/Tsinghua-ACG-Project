"""Resume a native Blender film render and atomically publish its H.264 master.

blender -b film/Naiwa_Pond.blend --python-exit-code 1 -P render_master.py -- \
    --frames .render_frames --output film/Naiwa_Falls.mp4

Use --encode-only to rebuild the MP4 from a complete, validated frame cache.
An optional cut-aligned adaptive sampling preset uses its own cache subfolder,
so returning to the original sampling settings also reuses the original PNGs.
For the project's 64-sample scene the measured preset begins on the landing
close-up. Pass --native-sampling to keep the source scene's adaptive settings.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

import bpy


def source_signature(scene, path):
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    scale = scene.render.resolution_percentage / 100.
    return {
        'blend_sha256': digest,
        'width': int(scene.render.resolution_x * scale),
        'height': int(scene.render.resolution_y * scale),
        'first': scene.frame_start,
        'last': scene.frame_end,
        'fps': scene.render.fps,
        'fps_base': scene.render.fps_base,
        'samples': scene.cycles.samples,
    }


def select_spool(root, signature):
    """Keep an unrelated cache intact when a different .blend uses this root."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / 'render_source.json'
    if marker.is_file():
        if json.loads(marker.read_text(encoding='utf8')) == signature:
            return root
    elif not any(root.glob('frame_*.png')):
        return root
    bucket = root / signature['blend_sha256']
    bucket.mkdir(exist_ok=True)
    return bucket


@contextlib.contextmanager
def cache_lock(spool):
    """The operating system releases the single-writer lock on interruption."""
    with (spool / '.render.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another renderer has this frame cache open: {spool}') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def valid_png(path, signature):
    if not path.is_file():
        return False
    expected = signature['width'], signature['height']
    with path.open('rb') as stream:
        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
            return False
        seen_header = False
        seen_pixels = False
        while True:
            record = stream.read(8)
            if len(record) != 8:
                return False
            size, kind = struct.unpack('>I4s', record)
            if not seen_header and (kind != b'IHDR' or size != 13):
                return False
            checksum = zlib.crc32(kind)
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    return False
                if kind == b'IHDR' and (len(chunk) != 13 or struct.unpack('>II', chunk[:8]) != expected):
                    return False
                checksum = zlib.crc32(chunk, checksum)
                remaining -= len(chunk)
            stored = stream.read(4)
            if len(stored) != 4 or struct.unpack('>I', stored)[0] != checksum:
                return False
            seen_header |= kind == b'IHDR'
            seen_pixels |= kind == b'IDAT' and size > 0
            if kind == b'IEND':
                return size == 0 and seen_pixels and not stream.read(1)


def enable_device(scene):
    if scene.render.engine != 'CYCLES':
        return
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            if not any(dev.type == kind for dev in prefs.devices):
                continue
            for device in prefs.devices:
                device.use = device.type == kind
            scene.cycles.device = 'GPU'
            if kind != 'OPTIX' and scene.cycles.denoiser == 'OPTIX':
                scene.cycles.denoiser = 'OPENIMAGEDENOISE'
            return
        except (RuntimeError, TypeError):
            continue
    scene.cycles.device = 'CPU'
    scene.cycles.denoising_use_gpu = False
    if scene.cycles.denoiser == 'OPTIX':
        scene.cycles.denoiser = 'OPENIMAGEDENOISE'


def render_missing(scene, spool, signature, only_encode, first, last):
    spool.mkdir(exist_ok=True)
    paths = [spool / f'frame_{i:04d}.png' for i in range(first, last + 1)]
    missing = [path for path in paths if not valid_png(path, signature)]
    print(f'{len(paths) - len(missing)}/{len(paths)} valid frames in {spool}', flush=True)
    if not missing:
        return paths
    if only_encode:
        raise ValueError(f'Missing or incomplete frame: {missing[0].name}')
    # Retain incomplete files for inspection; Blender skips existing files.
    invalid = spool / 'incomplete'
    for path in missing:
        if path.exists():
            invalid.mkdir(exist_ok=True)
            fd, target = tempfile.mkstemp(prefix=path.stem + '-', suffix='.png', dir=invalid)
            os.close(fd)
            path.replace(target)
    enable_device(scene)
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 15
    scene.render.filepath = str(spool / 'frame_')
    scene.frame_start = first
    scene.frame_end = last
    scene.frame_step = 1
    scene.render.use_file_extension = True
    scene.render.use_overwrite = False
    scene.render.use_placeholder = False
    bpy.ops.render.render(animation=True)
    if not all(valid_png(path, signature) for path in missing):
        raise RuntimeError('The renderer ended with an incomplete frame sequence.')
    return paths


def encode(paths, output, signature):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = signature['width']
    scene.render.resolution_y = signature['height']
    scene.render.resolution_percentage = 100
    scene.render.fps = signature['fps']
    scene.render.fps_base = signature['fps_base']
    scene.frame_end = len(paths)
    # The PNGs already contain the source scene's view transform.
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.render.dither_intensity = 0.
    editor = scene.sequence_editor_create()
    at = 1
    for _, group in itertools.groupby(paths, key=lambda p: p.parent):
        sequence = list(group)
        strip = editor.strips.new_image(f'Rendered frames {at}', str(sequence[0]), channel=1, frame_start=at)
        for path in sequence[1:]:
            strip.elements.append(path.name)
        strip.frame_final_duration = len(sequence)
        at += len(sequence)
    scene.render.use_sequencer = True
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.ffmpeg.constant_rate_factor = 'HIGH'
    scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=output.stem + '-', suffix='.mp4', dir=output.parent)
    os.close(fd)
    temp = Path(filename)
    try:
        scene.render.filepath = str(temp)
        bpy.ops.render.render(animation=True)
        qc = bpy.data.scenes.new('Check encoded movie')
        movie = qc.sequence_editor_create().strips.new_movie('Master', str(temp), channel=1, frame_start=1)
        clip = bpy.data.movieclips.load(str(temp))
        try:
            valid = (movie.frame_duration == len(paths) and
                     abs(movie.fps - signature['fps'] / signature['fps_base']) < .001 and
                     tuple(clip.size) == (signature['width'], signature['height']))
        finally:
            bpy.data.movieclips.remove(clip)
            bpy.data.scenes.remove(qc)
        if not valid:
            raise RuntimeError('Encoded movie has unexpected dimensions, frame count, or frame rate.')
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Wrote {output} ({len(paths)} frames)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, help='Persistent PNG frame cache directory')
    parser.add_argument('--output', type=Path, help='Destination H.264 MP4')
    parser.add_argument('--encode-only', action='store_true')
    parser.add_argument('--native-sampling', action='store_true', help='Use the source .blend sampling settings throughout')
    parser.add_argument('--adaptive-from', type=int, help='First frame using a validated alternate adaptive preset')
    parser.add_argument('--adaptive-threshold', type=float)
    parser.add_argument('--min-samples', type=int)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    if not bpy.data.filepath:
        parser.error('Open the production .blend with Blender -b before running this script.')
    blend = Path(bpy.data.filepath)
    scene = bpy.context.scene
    output = (args.output or Path(bpy.path.abspath(scene.render.filepath))).resolve()
    signature = source_signature(scene, blend)
    alternate = (args.adaptive_from, args.adaptive_threshold, args.min_samples)
    if args.native_sampling and any(v is not None for v in alternate):
        parser.error('--native-sampling and a custom adaptive preset cannot be combined.')
    if (not args.native_sampling and all(v is None for v in alternate) and
            scene.name == 'Naiwa Falls from the Sky' and signature['samples'] == 64):
        # The actual edit marker also follows a new collision time on replays.
        landing = scene.timeline_markers.get('05 • The landing')
        if landing is not None:
            args.adaptive_from = landing.frame
            args.adaptive_threshold = .04
            args.min_samples = 8
            alternate = (args.adaptive_from, args.adaptive_threshold, args.min_samples)
    if any(v is not None for v in alternate):
        if any(v is None for v in alternate):
            parser.error('Use --adaptive-from, --adaptive-threshold and --min-samples together.')
        if not signature['first'] <= args.adaptive_from <= signature['last']:
            parser.error('The adaptive preset must begin within the movie timeline.')
        if not 0. < args.adaptive_threshold < 1. or not 1 <= args.min_samples <= signature['samples']:
            parser.error('Use a noise threshold between 0 and 1 and a minimum up to the native sample cap.')
    spool = select_spool((args.frames or blend.parent / '.render_frames').resolve(), signature)
    with cache_lock(spool):
        marker = spool / 'render_source.json'
        if marker.exists():
            if json.loads(marker.read_text(encoding='utf8')) != signature:
                raise ValueError(f'An incompatible render cache occupies {spool}')
        else:
            temp = spool / 'render_source.tmp'
            temp.write_text(json.dumps(signature, indent=2) + '\n', encoding='utf8')
            temp.replace(marker)
        first, last = signature['first'], signature['last']
        if args.adaptive_from is None:
            frames = render_missing(scene, spool, signature, args.encode_only, first, last)
        else:
            print(f'Adaptive sampling from frame {args.adaptive_from}: threshold {args.adaptive_threshold}, '
                  f'minimum {args.min_samples}, maximum {signature["samples"]}', flush=True)
            frames = render_missing(scene, spool, signature, args.encode_only, first, args.adaptive_from - 1)
            scene.cycles.adaptive_threshold = args.adaptive_threshold
            scene.cycles.adaptive_min_samples = args.min_samples
            variant = spool / f'adaptive-{args.adaptive_threshold:.8g}-min-{args.min_samples}'
            frames += render_missing(scene, variant, signature, args.encode_only, args.adaptive_from, last)
        encode(frames, output, signature)


if __name__ == '__main__':
    main()
