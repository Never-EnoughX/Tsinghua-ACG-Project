"""Render the frozen solids and liquid at 1080p from a single oblique detail view."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import importlib.util
import json
import os
import subprocess

HERE = Path(__file__).resolve().parents[1]
from rendering.detail_camera import camera_id, camera_pose, pose_name

WIDTH, SAMPLES = 1920, 64
CANONICAL = HERE / ".render_work/detail"
default_work = CANONICAL if "NAIWA_DETAIL_POSE" not in os.environ else (
    CANONICAL.parent / "detail_candidates" / pose_name()
)
WORK = Path(os.environ.get("NAIWA_DETAIL_WORK", default_work)).resolve()

# The validation globals live in a private namespace so side, overhead and
# detail shots can all be verified from one Python process.
spec = importlib.util.spec_from_file_location("_detail_validation", HERE / "rendering/render_fixed_side.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
validation.CANONICAL, validation.WORK = CANONICAL, WORK
validation.WIDTH, validation.SAMPLES = WIDTH, SAMPLES
validation.camera_id, validation.camera_pose = camera_id, camera_pose
inputs, correct_image, pending = validation.inputs, validation.correct_image, validation.pending
SECTIONS = validation.SECTIONS


def worker(section, frames):
    from rendering import render_lotus
    original = render_lotus.base.camera

    def camera(name, eye, focus, lens):
        if (tuple(eye), tuple(focus), lens) != camera_pose():
            raise ValueError("The requested detail view changed during rendering.")
        obj = original(name, eye, focus, lens)
        obj.data.type = "PERSP"
        obj.data.sensor_fit = "HORIZONTAL"
        obj.data.sensor_width = 36.
        obj.data.shift_x = obj.data.shift_y = 0.
        obj.data.dof.use_dof = False
        return obj

    render_lotus.base.camera = camera
    try:
        validation.worker(section, frames)
    finally:
        render_lotus.base.camera = original


def run(blender, sections, verify):
    WORK.mkdir(parents=True, exist_ok=True)
    for section in sections:
        expected = inputs(section)
        with validation.section_lock(WORK, section):
            missing = pending(section, expected, expected)
            if verify:
                if missing:
                    raise ValueError(f"{section}: {len(missing)} detail frames require a render.")
                print(f"{section}: {len(expected)} verified frames.", flush=True)
                continue
            manifest = WORK / section / "lotus-render.json"
            with (WORK / f"{section}.log").open("a", encoding="utf8") as log:
                for start in range(0, len(missing), 12):
                    group = missing[start:start+12]
                    for attempt in range(3):
                        if manifest.exists():
                            rows = json.loads(manifest.read_text())
                            for i in group:
                                rows.pop(f"frame_{i:04d}.png", None)
                            tmp = manifest.with_suffix(".new")
                            tmp.write_text(json.dumps(rows, indent=2))
                            tmp.replace(manifest)
                        subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1",
                                        "-P", str(Path(__file__).resolve()), "--", "--section", section,
                                        "--frames", *map(str, group)], cwd=HERE, env=dict(os.environ,
                                        NAIWA_DETAIL_WORK=str(WORK)), stdout=log, stderr=subprocess.STDOUT)
                        group = pending(section, group, expected)
                        if not group:
                            break
                    if group:
                        raise RuntimeError(f"{section}: incomplete detail frames {group}; see {log.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if "--" in sys.argv:
        parser.add_argument("--section", required=True, choices=SECTIONS)
        parser.add_argument("--frames", required=True, type=int, nargs="+")
        args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
        worker(args.section, args.frames)
    else:
        parser.add_argument("--blender", type=Path, default=Path("blender"))
        parser.add_argument("--only", choices=SECTIONS)
        parser.add_argument("--verify", action="store_true")
        args = parser.parse_args()
        run(args.blender, (args.only,) if args.only else SECTIONS, args.verify)
