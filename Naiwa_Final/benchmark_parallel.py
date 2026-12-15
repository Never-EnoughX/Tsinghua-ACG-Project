"""Benchmark the production FLIP kernels from a shared water-entry checkpoint.

python benchmark_parallel.py --backend all
python benchmark_parallel.py --backend cpu1,cpu4   # CUDA can follow separately
All modes share the same particle IDs, FP32 pressure state and body/water
inputs. The CPU1 reference is generated once and checkpoint I/O is untimed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
from impact_mesh import crest_skin, sample_height, surface_mesh
from impact_water import LocalWater, driving_data, driving_digest
import taichi as ti

ROOT = Path(__file__).resolve().parent
DX = 0.055
DT = 1.0 / 144.0
PRESSURE_ITERATIONS = 32
START_FRAME = 18
CHECKPOINT_FORMAT = 2


def put_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def stage(sim, previous, current, a, b, u):
    rate = (current - previous) * 24.0
    sim.boundary.from_numpy(
        np.stack((previous + u * (current - previous), rate), axis=-1).astype(
            np.float32
        )
    )
    speeds = (b - a) * 24.0
    sim.node.from_numpy(np.stack((a + u * (b - a), speeds), axis=-1).astype(np.float32))
    sim.hull_enable[None] = 1


def states(sim):
    return {
        "position": sim.p.to_numpy(),
        "velocity": sim.v.to_numpy(),
        "pressure": sim.pressure.to_numpy(),
    }


def restore(sim, state):
    sim.p.from_numpy(state["position"])
    sim.v.from_numpy(state["velocity"])
    sim.pressure.from_numpy(state["pressure"])
    ti.sync()


def system_cpu():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def run_worker(args, mode):
    directory = args.workdir
    directory.mkdir(parents=True, exist_ok=True)
    inputs = driving_data(args.cache, (START_FRAME + 1) / 24.0 + 1.0e-7)
    times, _, ax, ay, levels, node_xy, nodes, gravity = inputs
    if len(times) != START_FRAME + 2 or not np.allclose(np.diff(times), 1 / 24.0):
        raise ValueError("Benchmark needs a 24 fps production cache covering frame 19")
    gravity = float(gravity)
    digest = driving_digest(inputs)
    code = hashlib.sha256(
        (ROOT / "impact_water.py").read_bytes() + (ROOT / "impact_mesh.py").read_bytes()
    ).hexdigest()
    tag = f"v{CHECKPOINT_FORMAT}-{digest[:12]}-{code[:8]}"
    checkpoint = directory / (tag + "-checkpoint.npz")
    gold = directory / (tag + "-reference.npz")
    summary_path = directory / (tag + "-" + mode + ".json")
    threads = {"cpu1": 1, "cpu4": 4, "cuda": 1}[mode]
    ti.init(
        arch=ti.cuda if mode == "cuda" else ti.cpu,
        default_fp=ti.f32,
        enable_fallback=False,
        cpu_max_num_threads=threads,
        offline_cache=False,
        offline_cache_file_path=str(ROOT / ".taichi-cache"),
        log_level=ti.WARN,
    )
    sim = LocalWater(DX, node_xy)
    gx, gy = np.meshgrid(sim.x, sim.y, indexing="ij")
    main = np.asarray(
        [sample_height(gx, gy, ax, ay, s) for s in levels], dtype=np.float32
    )
    if not checkpoint.exists():
        if mode != "cpu1":
            raise ValueError(
                "Run cpu1 first to generate the identical reference checkpoint"
            )
        print("Building deterministic CPU1 checkpoint", flush=True)
        for f in range(1, START_FRAME + 1):
            for k in range(1, 7):
                stage(sim, main[f - 1], main[f], nodes[f - 1], nodes[f], k / 6)
                sim.advance(DT, gravity, PRESSURE_ITERATIONS)
        ti.sync()
        np.savez(checkpoint, **states(sim))
    with np.load(checkpoint) as file:
        initial = {key: file[key] for key in file}

    def advance_frame(timed=False):
        elapsed = 0.0
        f = START_FRAME + 1
        for k in range(1, 7):
            stage(sim, main[f - 1], main[f], nodes[f - 1], nodes[f], k / 6)
            if timed:
                ti.sync()
                tic = perf_counter()
            sim.advance(DT, gravity, PRESSURE_ITERATIONS)
            if timed:
                ti.sync()
                elapsed += perf_counter() - tic
        return elapsed

    restore(sim, initial)
    advance_frame(True)
    sim.divergence()
    ti.sync()
    kernel_times = []
    frame_times = []
    numerical_times = []
    meshing_times = []
    positions = None
    velocity = None
    divergence = None
    faces_count = None
    for trial in range(args.trials):
        restore(sim, initial)
        kernel_times.append(advance_frame(True))
        restore(sim, initial)
        begin = perf_counter()
        advance_frame()
        ti.sync()
        positions = sim.p.to_numpy()
        velocity = sim.v.to_numpy()
        solved_at = perf_counter()
        # Projected state is already resident. Reconstruct that state's
        # visible world-space display mesh, without writing image or NPZ files.
        verts, faces = surface_mesh(
            positions,
            sim.spacing,
            sim.lo,
            np.asarray(sim.shape) * DX,
            ax,
            ay,
            levels[-1],
            1.0,
        )
        verts, faces, _ = crest_skin(verts, faces, ax, ay, levels[-1])
        end = perf_counter()
        frame_times.append(end - begin)
        numerical_times.append(solved_at - begin)
        meshing_times.append(end - solved_at)
        faces_count = len(faces)
        wet = sim.cell.to_numpy() == 1
        pre = sim.div.to_numpy()[wet]
        sim.divergence()
        ti.sync()
        post = sim.div.to_numpy()[wet]
        divergence = (
            float(np.sqrt(np.mean(pre.astype(float) ** 2))),
            float(np.sqrt(np.mean(post.astype(float) ** 2))),
        )
        print(
            f"{mode} {trial + 1}/{args.trials}: {kernel_times[-1]:.4f}s resident solve; {frame_times[-1]:.4f}s frame",
            flush=True,
        )
    if mode == "cpu1":
        np.savez(gold, positions=positions, velocity=velocity, divergence=divergence)
    with np.load(gold) as reference:
        dp = np.linalg.norm(positions - reference["positions"], axis=1)
        dv = np.linalg.norm(velocity - reference["velocity"], axis=1)
        reference_div = float(reference["divergence"][1])
        rel_v = float(
            np.sqrt(np.mean(dv**2))
            / max(1.0e-12, np.sqrt(np.mean(np.sum(reference["velocity"] ** 2, axis=1))))
        )
        height_delta = float(
            abs(positions[:, 2].max() - reference["positions"][:, 2].max())
        )
    checks = {
        "particle_position_rms": float(np.sqrt(np.mean(dp**2))),
        "particle_position_p99": float(np.quantile(dp, 0.99)),
        "particle_position_max": float(dp.max()),
        "velocity_relative_rms": rel_v,
        "peak_height_difference": height_delta,
        "divergence_before_rms": divergence[0],
        "divergence_after_rms": divergence[1],
        "absolute_residual_difference": abs(divergence[1] - reference_div),
        "finite": bool(np.isfinite(positions).all() and np.isfinite(velocity).all()),
    }
    checks["passed"] = bool(
        checks["finite"]
        and checks["particle_position_rms"] <= 0.02 * DX
        and rel_v <= 0.06
        and height_delta <= 0.03 * DX
        and abs(divergence[1] - reference_div) <= 0.002
        and divergence[1] < divergence[0]
    )
    result = {
        "backend": ti.lang.impl.current_cfg().arch.name,
        "cpu_worker_threads": threads if mode != "cuda" else None,
        "kernel_seconds": kernel_times,
        "kernel_median_s": float(np.median(kernel_times)),
        "numerical_frame_s_including_transfer": numerical_times,
        "in_memory_frame_seconds": frame_times,
        "mesh_seconds": meshing_times,
        "in_memory_frame_median_s": float(np.median(frame_times)),
        "final_mesh_faces": faces_count,
        "physics_checks": checks,
    }
    if mode == "cuda":
        try:
            result["device"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    put_json(summary_path, result)
    modes = {}
    for variant in ("cpu1", "cpu4", "cuda"):
        path = directory / (tag + "-" + variant + ".json")
        if path.exists():
            modes[variant] = json.loads(path.read_text(encoding="utf8"))
    baseline = modes["cpu1"]
    for entry in modes.values():
        entry["kernel_speedup_vs_cpu1"] = (
            baseline["kernel_median_s"] / entry["kernel_median_s"]
        )
        entry["in_memory_frame_speedup_vs_cpu1"] = (
            baseline["in_memory_frame_median_s"] / entry["in_memory_frame_median_s"]
        )
    summary = {
        "scene": "Actual first water-entry frame after a deterministic CPU1 checkpoint",
        "frame_begin_s": float(times[-2]),
        "frame_end_s": float(times[-1]),
        "substeps": 6,
        "particles": sim.n,
        "grid": list(map(int, sim.shape)),
        "dx": DX,
        "pressure_iterations_per_step": 32,
        "inputs_sha256": digest,
        "solver_sha256": code,
        "checkpoint_generated_with": "single-thread CPU, seed 29",
        "cpu": system_cpu(),
        "taichi": ".".join(map(str, ti.__version__)),
        "precision": "float32",
        "timing": "Resident kernel timings synchronize before and after each substep. In-memory frame includes six production substeps, boundary interpolation/upload, particle/velocity download and surface reconstruction. Initialization, compilation, checkpoint reset, disk I/O, export and Cycles are excluded. A warm complete solve precedes all timed trials.",
        "tolerances": {
            "position_rms": 0.02 * DX,
            "velocity_relative_rms": 0.06,
            "peak_height": 0.03 * DX,
            "residual_rms_difference": 0.002,
        },
        "modes": modes,
    }
    put_json(args.output, summary)
    if not checks["passed"]:
        raise RuntimeError(f"Backend physics comparison failed: {checks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "results/scene.npz")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/parallel_speedup.json"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "naiwa-flip-benchmark",
    )
    parser.add_argument(
        "--backend", default="all", help="all or comma-separated cpu1,cpu4,cuda"
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--worker", choices=("cpu1", "cpu4", "cuda"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.trials < 3:
        parser.error("At least three measured repetitions are required")
    if args.worker:
        run_worker(args, args.worker)
    else:
        modes = (
            ("cpu1", "cpu4", "cuda")
            if args.backend == "all"
            else args.backend.split(",")
        )
        if any(mode not in ("cpu1", "cpu4", "cuda") for mode in modes):
            parser.error("Unknown backend")
        for mode in modes:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    mode,
                    "--cache",
                    str(args.cache),
                    "--output",
                    str(args.output),
                    "--workdir",
                    str(args.workdir),
                    "--trials",
                    str(args.trials),
                ],
                check=True,
            )
