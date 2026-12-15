"""Reproduce two CPU algorithm timings on measurements from the final numerical scene.

Run with the project's Taichi/NumPy Python. The short replay gathers solver
inputs on CPU; no new film, cache, or rendering is produced.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["NAIWA_TAICHI_ARCH"] = "cpu"

import numpy as np
from float_body import FloatBody
from physics import scan_sole_points
from rigid import TorsoSurface, rotation, scan_collision_sites
from simulate import load_config, run_scene

ROOT = Path(__file__).resolve().parent


def timed_functions(functions, repeats, inner=1):
    """Alternate the order and retain individual wall times, normalized per workload."""
    samples = {name: [] for name in functions}
    for fn in functions.values():
        fn()
    names = list(functions)
    for repetition in range(repeats):
        order = names[repetition % len(names) :] + names[: repetition % len(names)]
        for name in order:
            fn = functions[name]
            start = time.perf_counter_ns()
            for _ in range(inner):
                fn()
            samples[name].append((time.perf_counter_ns() - start) / 1e6 / inner)
    return {name: {"median_ms": float(np.median(v)), "wall_ms": v} for name, v in samples.items()}


def reference_vertices(path):
    rows = []
    with path.open(encoding="utf-8") as src:
        active = False
        for line in src:
            if line.startswith("o "):
                active = line.strip() in ("o Body", "o Belly")
            elif active and line.startswith("v "):
                x, height, forward = map(float, line.split()[1:])
                rows.append((x, height - 1.585, forward))
    return np.asarray(rows)


class ScannedCells:
    """Obtain occupied cell maxima by scanning the same pre-binned OBJ vertices."""

    def __init__(self, shape, keys, z):
        self.shape = shape
        self.keys = keys
        self.z = z
        self.known = {}

    def __getitem__(self, coord):
        row, col = coord
        queries, indices = np.unique(row * self.shape[1] + col, return_inverse=True)
        for key in queries:
            if key not in self.known:
                self.known[key] = self.z.max(where=self.keys == key, initial=-2.0)
        return np.asarray([self.known[k] for k in queries])[indices]


def collision_tests(cache, max_batches, repeats):
    obj = ROOT / "assets/naiwa/Naiwa.obj"
    start = time.perf_counter()
    accelerated = TorsoSurface(obj)
    ctor_ms = (time.perf_counter() - start) * 1000
    vertices = reference_vertices(obj)
    indices = np.rint((vertices[:, :2] - accelerated.base) / accelerated.dx).astype(int)
    shape = accelerated.h.shape
    assert np.all(indices >= 0) and np.all(indices < np.array(shape[::-1]))
    ix, iy = indices.T
    raw = ScannedCells(shape, iy * shape[1] + ix, vertices[:, 2])
    ref = object.__new__(TorsoSurface)
    ref.base, ref.dx = accelerated.base, accelerated.dx

    def build_table():
        table = np.full(shape, -2.0)
        np.maximum.at(table, (iy, ix), vertices[:, 2])
        return table

    assert np.array_equal(accelerated.h, build_table())

    def scanned(batch):
        raw.known.clear()
        ref.h = raw
        return ref.height(batch)

    def rebuilt(batch):
        ref.h = build_table()
        return ref.height(batch)

    positions = cache["bunny_pos"]
    quats = cache["bunny_quat"]
    times = cache["time"]
    departures = cache["bunny_departure_s"]
    radius = cache["bunny_radius"]
    top = cache["body_node_z"].max(axis=1)
    eligible = (times[:, None] > departures) & (
        positions[:, :, 2] - 2 * radius <= top[:, None] + 0.75
    )
    eligible &= (abs(positions[:, :, 0]) <= 1.22) & (abs(positions[:, :, 1]) <= 1.89)
    frame_actor = np.argwhere(eligible)
    selected = frame_actor[
        np.linspace(0, len(frame_actor) - 1, min(len(frame_actor), max_batches), dtype=int)
    ]
    proxy = {}
    for r in np.unique(radius):
        proxy[r] = scan_collision_sites(scan_sole_points(ROOT / "assets/bunny/bunny.ply", r), r)
    batches = [
        (positions[f, j] + proxy[radius[j]] @ rotation(quats[f, j]).T)[:, :2] for f, j in selected
    ]
    height_error = normal_error = 0.0
    valid = 0
    for xy in batches:
        height, normal = accelerated.height(xy)
        valid += int(np.count_nonzero(height > -3))
        for fn in (scanned, rebuilt):
            candidate, cn = fn(xy)
            height_error = max(height_error, float(abs(height - candidate).max()))
            normal_error = max(normal_error, float(abs(normal - cn).max()))
    assert height_error < 1.0e-12 and normal_error < 1.0e-12

    funcs = {
        "scan_requested_cells": scanned,
        "vectorized_rebuild_per_batch": rebuilt,
        "production_grid": accelerated.height,
    }
    measurements = timed_functions(
        {name: (lambda f=f: [f(xy) for xy in batches]) for name, f in funcs.items()}, repeats
    )
    lookup = measurements["production_grid"]["median_ms"]
    setup = timed_functions({"build_table": build_table}, repeats, inner=8)["build_table"]
    rebuild = measurements["vectorized_rebuild_per_batch"]["median_ms"]
    return {
        "scope": "CPU shoulder/flank static height-envelope lookup; excludes moving hull correction, XPBD, rabbit integration, water and rendering.",
        "methods": "All methods share production bilinear interpolation and normals on the same discrete surface. The scan deduplicates requested cells within each rabbit pose; the vectorized baseline rasterizes all pre-binned vertices once per pose. Production rasterizes the static shape once.",
        "vertices": len(vertices),
        "grid_rows_cols": list(shape),
        "cell_spacing": accelerated.dx,
        "lookup_table_bytes": int(accelerated.h.nbytes),
        "complexity": "One O(vertices + grid cells) rasterization, then four table reads per point. Per-batch vectorized rebuilding repeats the rasterization for each active pose.",
        "possible_saved_pose_batches": len(frame_actor),
        "batches": len(selected),
        "query_points": sum(map(len, batches)),
        "frames_in_sample": len(np.unique(selected[:, 0])),
        "rabbit_ids_zero_based": np.unique(selected[:, 1]).tolist(),
        "points_on_valid_surface": valid,
        "geometry_load_and_grid_ms_single_observation": ctor_ms,
        "prebinned_vertices_to_grid": setup,
        "timings": measurements,
        "speedup_vs_scan": measurements["scan_requested_cells"]["median_ms"] / lookup,
        "speedup_vs_vectorized_rebuild": rebuild / lookup,
        "speedup_vs_rebuild_including_one_grid_setup": rebuild / (lookup + setup["median_ms"]),
        "max_height_error": height_error,
        "max_normal_component_error": normal_error,
    }


def implicit_tests(cache, cfg, repeats):
    """Capture every actual pre-contact nodal RHS from a short, verified production replay."""
    rhs = []
    velocities = []
    advance = FloatBody.advance

    def capture(body, dt, force, gravity):
        rhs.append(body.mass * body.v + dt * (force - body.mass * gravity - body.K @ body.q))
        advance(body, dt, force, gravity)
        velocities.append(body.v.copy())

    with patch.object(FloatBody, "advance", capture):
        short, _ = run_scene({**cfg, "bunny_count": 0, "seconds": 2.25}, retain_water=False)
    first = len(short["time"])
    replay_error = float(np.abs(short["body_node_z"] - cache["body_node_z"][:first]).max())
    assert replay_error < 1.0e-9
    mass = cache["body_node_mass"]
    body = FloatBody(cfg, mass / mass.sum(), 0.0)
    dt = 1 / (cfg["fps"] * cfg["substeps"])
    A = np.diag(body.mass) + dt * body.C + dt**2 * body.K
    inverse = np.linalg.inv(A)

    def direct():
        return [np.linalg.solve(A, b) for b in rhs]

    def cached():
        return [inverse @ b for b in rhs]

    reference = np.asarray(direct())
    reused = np.asarray(cached())
    difference = float(abs(reference - reused).max())
    actual_error = float(np.max(abs(np.asarray(velocities) - reused)))
    assert difference < 1.0e-11 and actual_error < 1.0e-11
    clocks = timed_functions(
        {"direct_solve": direct, "cached_inverse_times_vector": cached}, repeats, inner=4
    )
    inv_setup = timed_functions({"inverse": lambda: np.linalg.inv(A)}, repeats, inner=32)["inverse"]
    elapsed = clocks["cached_inverse_times_vector"]["median_ms"]
    ref_elapsed = clocks["direct_solve"]["median_ms"]
    return {
        "scope": "CPU 15-node implicit velocity solve only; both methods receive the same assembled matrix and the same physical right-hand sides. Fixed-step inverse reused as in FloatBody.advance.",
        "source": "Zero-to-2.25 s water-entry replay; every RHS captured before the original FloatBody.advance, every solved velocity captured just after. No rabbit departs before 4 s.",
        "time_step": dt,
        "matrix_dimensions": list(A.shape),
        "input_substeps": len(rhs),
        "saved_replay_frames": first,
        "replay_max_node_height_error_vs_film": replay_error,
        "max_abs_velocity_error": difference,
        "max_abs_error_vs_production_velocity": actual_error,
        "max_abs_linear_residual": float(abs(reused @ A.T - np.asarray(rhs)).max()),
        "one_time_inverse": inv_setup,
        "timings": clocks,
        "speedup": ref_elapsed / elapsed,
        "speedup_including_one_setup": ref_elapsed / (elapsed + inv_setup["median_ms"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "results/scene.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/algorithm_speedup.json")
    parser.add_argument("--batches", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--note", default="", help="Record other workloads or machine conditions during timing."
    )
    args = parser.parse_args()
    if args.repeats < 3 or args.batches < 1:
        parser.error("At least three repeats and one pose batch are needed.")
    with args.cache.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    with np.load(args.cache, allow_pickle=False) as cache:
        results = {
            "scene_sha256": digest,
            "repeats": args.repeats,
            "time_unit": "ms",
            "run_conditions": args.note,
            "hardware": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "method": "Alternating benchmark order, one unmeasured warm-up, medians of monotonic wall-clock measurements, single-thread BLAS.",
            "collision": collision_tests(cache, args.batches, args.repeats),
            "implicit": implicit_tests(cache, load_config(), args.repeats),
        }
    results["recorded_at"] = datetime.now().astimezone().isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
