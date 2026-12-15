"""Run the local numerical experiment and optionally render the Blender film."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from runtime import simulation_python

ROOT = Path(__file__).resolve().parent


def render_saved(blender,output):
    film = output/"film"
    scene = film/"Naiwa_Pond.blend"
    if not scene.is_file():
        raise SystemExit(f"Missing saved Blender scene: {scene}")
    subprocess.run([str(blender),"--background",str(scene),"--python-exit-code","1","--python",
                    str(ROOT/"render_master.py"),"--","--frames",str(output/".render_frames"),
                    "--output",str(film/"Naiwa_Falls.mp4")],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "replay")
    parser.add_argument("--scene", type=Path, default=ROOT / "scene.json")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--film", action="store_true", help="build the .blend and encode the movie")
    parser.add_argument("--resume-film",action="store_true",help="render missing frames from an already built .blend")
    parser.add_argument("--water", action="store_true", help="also bake the local 3D impact surface and fine ripples")
    parser.add_argument("--water-arch", choices=("cuda","cpu"), default=os.environ.get("NAIWA_TAICHI_ARCH","cuda"))
    parser.add_argument("--mass", type=float)
    parser.add_argument("--count", type=int)
    parser.add_argument("--blender", type=Path, help="Blender 5.2 executable")
    args = parser.parse_args()
    os.environ["NAIWA_TAICHI_ARCH"]=args.water_arch
    output = args.output.resolve()
    blender = args.blender or shutil.which("blender")
    if not blender:
        base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
        versions = sorted(base.glob("Blender */blender.exe"))
        blender = versions[-1] if versions else None
    if (args.film or args.resume_film) and not blender:
        parser.error("Use --blender with the path to Blender 5.2.")
    if args.resume_film:
        if args.film or args.water or args.validate or args.count is not None or args.mass is not None:
            parser.error("--resume-film works on the existing scene using its original numerical settings")
        render_saved(blender,output)
        return
    python = simulation_python()
    results = output / "results"
    scene = str(args.scene.resolve())
    cache = str(results / "scene.npz")
    command = [python, str(ROOT / "simulate.py"), "--output", str(results), "--scene", scene]
    if args.mass is not None:
        command.extend(("--mass", str(args.mass)))
    if args.count is not None:
        command.extend(("--count", str(args.count)))
    if args.validate:
        command.append("--validate")
    subprocess.run(command, check=True)
    if args.validate:
        verify = [python, str(ROOT / "check_results.py"), "--cache", cache, "--scene", scene]
        if args.count is not None:
            verify.extend(("--count", str(args.count)))
        if args.scene.resolve() == ROOT / "scene.json" and args.count is None and args.mass is None:
            verify.append("--require-landings")
        subprocess.run(verify, check=True)
        backend = "gpu" if args.water_arch=="cuda" else "cpu"
        subprocess.run([python,str(ROOT/"test_water.py"),"--output",
                        str(results/f"{backend}_water_check.json")],check=True)
    if args.water or args.film:
        local = [python, str(ROOT / "impact_water.py"), "--cache", cache, "--output",
                 str(results / "impact_water"), "--arch", args.water_arch]
        if args.validate:
            local.append("--compare")
        subprocess.run(local,check=True)
        subprocess.run([python, str(ROOT / "ripple_bake.py"), "--cache", cache],check=True)
    if args.film:
        blender_cli = [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python"]
        subprocess.run([*blender_cli, str(ROOT / "skin_binding.py"), "--", "--cache", cache], check=True)
        subprocess.run([*blender_cli, str(ROOT / "build_film.py"), "--", "--stills",
                        "--cache", cache, "--output", str(output / "film")], check=True)
        render_saved(blender,output)
    print(f"Results in {output}", flush=True)


if __name__ == "__main__":
    main()
