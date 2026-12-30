"""Build the classroom films. The production solver and release data stay read-only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "Naiwa_Final/variants/lotus_buoyant/showcase/pressure_results"


def tool(env, default):
    command = os.environ.get(env, default)
    if not shutil.which(command):
        raise SystemExit(f"Cannot find {command}. Put {default} on PATH or set {env}.")
    return command


def movie():
    path = RELEASE / "Naiwa_Lotus_Buoyant_Showcase.mp4"
    data = json.loads(
        (RELEASE / "results/showcase_playback.json").read_text(encoding="utf8")
    )
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != data["sha256"]:
            raise ValueError("Expected the original 468-frame pressure film.")
    return path


def blender(script, *args):
    subprocess.run(
        [
            tool("BLENDER_BINARY", "blender"),
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / script),
            "--",
            *map(str, args),
        ],
        check=True,
    )


def encode(out, inputs, filters, name, frames, fps, keys=()):
    """Check decoded frame count and continuous timestamps before publishing an MP4."""
    ff = tool("FFMPEG_BINARY", "ffmpeg")
    key_args = (
        ["-force_key_frames", ",".join(str(v / fps) for v in keys)] if keys else []
    )
    path = out / (name + ".mp4")
    partial = out / (name + ".part.mp4")
    subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-nostdin",
            "-y",
            *map(str, inputs),
            "-filter_complex_threads",
            "5",
            "-filter_complex",
            filters,
            "-map",
            "[out]",
            "-an",
            "-r",
            str(fps),
            "-fps_mode",
            "cfr",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-profile:v",
            "main",
            "-level:v",
            "4.0",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-maxrate",
            "5900k",
            "-bufsize",
            "6800k",
            "-threads",
            "5",
            "-g",
            str(fps // 2),
            "-bf",
            "0",
            "-refs",
            "2",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-video_track_timescale",
            "12000",
            "-movflags",
            "+faststart",
            *key_args,
            str(partial),
        ],
        check=True,
        cwd=out,
    )
    report = subprocess.check_output(
        [
            ff,
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(partial),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "framehash",
            "-hash",
            "md5",
            "-",
        ],
        text=True,
    )
    decoded = [
        tuple(map(int, row.split(",")[2:4]))
        for row in report.splitlines()
        if row.startswith("0,")
    ]
    if f"#tb 0: 1/{fps}" not in report or decoded != [(i, 1) for i in range(frames)]:
        raise ValueError(
            f"{name}: unexpected timestamps or length ({len(decoded)} frames)"
        )
    partial.replace(path)
    print(f"{path}: {frames} frames, {fps} fps, {frames / fps:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for task, stages in [
        ("clips", ()),
        ("impact", ("replay", "render", "encode")),
        ("orbit", ("keys", "project", "encode")),
    ]:
        cli = tasks.add_parser(task)
        cli.add_argument(
            "--out",
            type=Path,
            default=HERE / "build" / task,
            help="Working directory for this task",
        )
        if stages:
            cli.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
            cli.add_argument(
                "--stage",
                choices=("all", *stages),
                default="all",
                help="Run a single stage using the same --out from an earlier stage",
            )
        if task == "orbit":
            cli.add_argument(
                "--font", type=Path, help="Italic TrueType font for Thanks!"
            )
            cli.add_argument(
                "--warmup",
                action="store_true",
                help="Hold the first frame for 1.5 s as in the slide deck",
            )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.task == "clips":
        from slow_motion.cuts import clips

        clips(movie(), out, encode)
    elif args.task == "impact":
        from slow_motion.cuts import section_clip

        if args.stage in ("all", "replay"):
            subprocess.run(
                [sys.executable, "-B", str(HERE / "slow_motion/replay.py"), str(out)],
                check=True,
            )
        if args.stage in ("all", "render"):
            blender("slow_motion/section.py", out, args.device, 528, 690)
        if args.stage in ("all", "encode"):
            section_clip(movie(), out, encode)
    else:
        from orbit.build import project, finish

        if args.stage in ("all", "keys"):
            blender("orbit/camera.py", out, args.device)
        if args.stage in ("all", "project"):
            project(out)
        if args.stage in ("all", "encode"):
            finish(movie(), out, args.font, args.warmup, encode)


if __name__ == "__main__":
    main()
