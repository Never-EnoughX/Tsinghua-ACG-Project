"""Encode the newly rendered glass entry and both roll-offs on one continuous clock."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import struct

import bpy
import numpy as np


HERE = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 720, 24


def check_png(path):
    with path.open("rb") as stream:
        header = stream.read(24)
        if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
                or struct.unpack(">II", header[16:24]) != (WIDTH, HEIGHT)):
            raise ValueError(f"Unexpected image format or resolution: {path}")
        stream.seek(-12, 2)
        if stream.read() != bytes.fromhex("0000000049454e44ae426082"):
            raise ValueError(f"Incomplete source image: {path}")


def add_sequence(sequence, label, folder, count, first_frame):
    names = [folder / f"frame_{i:04d}.png" for i in range(count)]
    for path in names:
        check_png(path)
    strip = sequence.strips.new_image(label, str(names[0]), channel=1, frame_start=first_frame)
    for path in names[1:]:
        strip.elements.append(path.name)
    strip.frame_final_duration = count
    return strip


def entry_frames():
    return HERE / "cache/entry_frames"


def run(args):
    sys.path.insert(0,str(HERE))
    from film.lotus_frame_inputs import validate
    frames=[validate(section,WIDTH,40) for section in ('entry','rabbit')]
    (HERE/'results/render_inputs.json').write_text(json.dumps(frames,indent=2),encoding='utf8')
    with np.load(HERE/'cache/entry_water/body_coupled.npz') as first:
        prefix_time=first['time']
    if len(prefix_time)!=145 or not np.allclose(prefix_time,np.arange(145)/FPS):
        raise ValueError("Unexpected entry simulation clock")
    with np.load(args.dynamics, allow_pickle=False) as cache:
        times = np.asarray(cache["time"], dtype=float).ravel()
    duration = float(times[-1] - times[0])
    tail_count = round(duration * FPS)
    if abs(duration * FPS - tail_count) > .001 or np.any(np.diff(times) <= 0):
        raise ValueError("Simulation clock is not aligned with the film")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.dither_intensity = 0.
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.use_sequencer = True
    sequence = scene.sequence_editor_create()
    first_count = len(prefix_time)-1
    add_sequence(sequence, "Naiwa enters the glass tank", entry_frames(), first_count, 1)
    add_sequence(sequence, "Five bunnies slide from the potted lotus", args.frames, tail_count, first_count+1)
    count = first_count + tail_count
    scene.frame_start, scene.frame_end = 1, count
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    target = HERE / "Naiwa_Lotus_Tank.mp4"
    temporary = target.with_name(target.stem+"-encoding.mp4")
    scene.render.filepath = str(temporary)
    bpy.ops.render.render(animation=True)
    decoder = bpy.data.scenes.new("Check encoded track")
    clip = decoder.sequence_editor_create().strips.new_movie("Check", str(temporary), channel=1, frame_start=1)
    media = clip.elements[0]
    if (clip.frame_duration, clip.fps, media.orig_width, media.orig_height) != (count, FPS, WIDTH, HEIGHT):
        raise ValueError("Encoded timing or image size differs from the project")
    bpy.data.scenes.remove(decoder)
    temporary.replace(target)
    record = dict(file=target.name,width=WIDTH,height=HEIGHT,fps=FPS,frames=count,seconds=count/FPS,
                  entry_frames=first_count,continuation_frames=tail_count,entry_source="cache/entry_frames",
                  continuation_start_s=first_count/FPS,size_bytes=target.stat().st_size,
                  sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (HERE/"film.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=HERE/".render_work/film")
    parser.add_argument("--dynamics", type=Path, default=HERE/"cache/contact.npz")
    run(parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []))
