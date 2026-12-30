"""Recompute the first impact in the moving body frame with the published pressure history."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SCENE = Path(__file__).resolve().parents[2] / "Naiwa_Final/variants/lotus_buoyant"
SHOW = SCENE / "showcase"
CACHE = SHOW / "pressure_results/cache"
FIRST, STOP = 528, 690  # mechanical substeps after the six-second entry stage
POINT = (73, 43)
HZ = 384


def replay(output):
    """Build the production overlay in an empty, disposable tree before importing dynamics."""
    import tempfile

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="naiwa-replay-") as tmp:
        stage = Path(tmp) / "trial"
        subprocess.run(
            [sys.executable, "-B", str(SHOW / "run.py"), str(stage), "--prepare-only"],
            check=True,
        )
        # A separate process releases the BVH DLL before Windows removes the trial tree.
        scene = stage / "Naiwa_Final/variants/lotus_buoyant"
        # The pose and wet blade at 6 s are the actual initial conditions.
        restart = scene / "cache/entry_water"
        restart.mkdir()
        for name in ("body_coupled.npz", "plant_restart.npz"):
            shutil.copyfile(CACHE / "entry_water" / name, restart / name)
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                str(output),
                "--prepared",
                str(scene),
            ],
            check=True,
            cwd=scene,
            env=dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
            ),
        )


def integrate(scene, output):
    sys.path.insert(0, str(scene))
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise RuntimeError("Add g++ or clang++ with C++17 support to PATH.")
    if os.name == "nt":
        dll_path = os.add_dll_directory(str(Path(compiler).resolve().parent))
    from dynamics.online_bunnies import OnlineBunnies
    from dynamics.bunny_contact import matrix
    from dynamics.pressure_body import RecordedPressure
    from dynamics.support_search import library

    library(True)
    sim = OnlineBunnies()
    loads = RecordedPressure(CACHE)
    with np.load(CACHE / "water/body_coupled.npz") as water:
        planes = water["incident_plane"]
    with np.load(CACHE / "contact.npz") as recorded:
        samples = recorded["rabbit_sub_pos"]
        grids = recorded["belly_grid_delta"]
        radius = recorded["bunny_radius"][0]
        axes = [recorded["belly_grid_" + key] for key in ("x", "y", "height")]
        np.testing.assert_allclose(
            recorded["position"][0], sim.body.pose()[0], atol=1e-9
        )
    with np.load(CACHE / "pressure_exchange_frog.npz") as recorded:
        if (
            str(recorded["contact_sha256"])
            != hashlib.sha256((CACHE / "contact.npz").read_bytes()).hexdigest()
        ):
            raise ValueError(
                "The release trajectories and pressure archive do not match."
            )
    indices, heights, centers, rotations = [], [], [], []
    errors, grid_errors = [], []

    def observe(state, t):
        i = round(t * HZ)
        if not FIRST <= i < STOP:
            return
        # Remove whole-body heave and roll. Both bunny and deformed skin are now in
        # the same coordinate frame as the reference surface.
        center, quat = state.body.pose()
        R = matrix(quat)
        bunny = state.toys[0]
        skin = state.skin
        grid = skin.local_field()[::2, ::2] + np.einsum(
            "xyk,k->xy", skin.grid_basis[::2, ::2], skin.q
        )
        indices.append(i)
        heights.append(grid.astype(np.float32))
        centers.append((bunny.p - center) @ R)
        rotations.append(bunny.rot.T @ R)
        errors.append(float(np.max(np.abs(bunny.p - samples[i, 0]))))
        if i % 16 == 0:
            grid_errors.append(float(np.max(np.abs(grid - grids[i // 16]))))

    # One water step advances two mechanical steps. Impulses lag by one water step.
    for k in range(STOP // 2):
        J = loads.J[k - 1] if k else np.zeros((5, 3))
        T = loads.T[k - 1] if k else np.zeros((5, 3))
        sim.advance(planes[k // 8], J, T, frog_load=loads.get(k, J, T), observe=observe)

    np.testing.assert_array_equal(indices, np.arange(FIRST, STOP))
    displacement = np.asarray(heights)
    depth = -displacement[:, POINT[0], POINT[1]]
    result = {
        "substeps_hz": HZ,
        "frames": len(indices),
        "marker": POINT,
        "peak_substep": indices[int(depth.argmax())],
        "peak_cm": 100 * float(depth.max()),
        "step_618_cm": 100 * float(depth[618 - FIRST]),
        "max_bunny_coordinate_error_m": max(errors),
        "max_saved_grid_error_m": max(grid_errors),
    }
    print(json.dumps(result, indent=2))
    # A fresh CPU replay can differ slightly from the H100 run. Flag a change to
    # the dynamics or time alignment before drawing the section.
    if (
        not np.isfinite(displacement).all()
        or not np.isfinite(errors + grid_errors).all()
    ):
        raise ArithmeticError("The replay produced non-finite samples.")
    if max(errors + grid_errors) > 1e-4:
        raise ValueError("First impact differs from the release by more than 0.1 mm.")
    np.savez_compressed(
        output / "impact.npz",
        idx=indices,
        grid=displacement,
        p=centers,
        R=rotations,
        X=axes[0],
        Y=axes[1],
        H=axes[2],
        radius=radius,
        point=POINT,
    )
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    if os.name == "nt":
        dll_path.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepared", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepared:
        integrate(args.prepared, args.output)
    else:
        replay(args.output)
