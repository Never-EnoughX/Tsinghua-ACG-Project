"""Compare pressure integrated by FLIP with the linear and angular impulses applied to the actual toys."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def check(path, output):
    with np.load(path, allow_pickle=False) as f:
        time = f["time"]
        faces = f["wet_faces"]
        measured = [f["measured_impulse"], f["measured_angular_impulse"]]
        applied = [f["applied_impulse"], f["applied_angular_impulse"]]
        measured_time = f["measured_time"] if "measured_time" in f else time
        applied_time = f["applied_time"] if "applied_time" in f else time
    if (time.ndim != 1 or len(time) < 2 or np.any(np.diff(time) <= 0)
            or faces.shape != (len(time), 5) or np.any(faces < 0)
            or not np.allclose(faces, np.rint(faces))):
        raise ValueError("The pressure audit requires an ordered clock and a wet-face count for every rabbit")
    if (measured_time.shape != time.shape or applied_time.shape != time.shape or
            not np.isfinite([time,measured_time,applied_time]).all()):
        raise ValueError("Missing or malformed pressure transfer time stamps")
    lag = applied_time-measured_time
    if lag.min() < -1.e-7 or lag.max() > np.max(np.diff(time))+1.e-7:
        raise ValueError("Pressure was applied before measurement or more than one fluid step later")
    dry = faces == 0
    reports = {}
    passed = True
    for label, fluid, body in zip(("linear", "angular_about_mass_center"), measured, applied):
        if any(v.shape != (*faces.shape, 3) or not np.isfinite(v).all() for v in (fluid, body)):
            raise ValueError(f"Malformed {label} pressure data")
        observed = np.linalg.norm(fluid, axis=-1)
        received = np.linalg.norm(body, axis=-1)
        residual = np.linalg.norm(body-fluid, axis=-1)
        maxima = np.max(observed, axis=0)
        tolerance = 2.e-6 + 1.e-5*maxima
        abs_error = np.max(residual, axis=0)
        dry_max = np.max(np.where(dry, received, 0.), axis=0)
        valid = bool(np.all(abs_error <= tolerance) and np.all(dry_max <= tolerance))
        reports[label] = dict(
            maximum_measured=maxima.tolist(), maximum_difference=abs_error.tolist(),
            maximum_applied_when_no_wet_faces=dry_max.tolist(),
            sum_of_magnitudes_by_toy=observed.sum(axis=0).tolist(),
            accumulated_vector_difference=(body-fluid).sum(axis=0).tolist(), passed=valid)
        passed &= valid
    result = dict(passed=passed, records=len(time), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  time_interval_seconds=[float(time[0]), float(time[-1])],
                  transfer_delay_seconds=[float(lag.min()),float(lag.max())],
                  wet_intervals_per_toy=np.sum(~dry,axis=0).tolist(), impulses=reports,
                  note="Impulses recorded at the same transfer interval, paired by toy ID. "
                       "Angular impulse uses the world-space rigid mass center used for that transfer.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(result), flush=True)
    if not passed:
        raise ValueError("A directly applied pressure impulse differs from the measured wet-boundary impulse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", type=Path, default=HERE/"cache/pressure_exchange.npz")
    parser.add_argument("--output", type=Path, default=HERE/"results/pressure_exchange.json")
    args = parser.parse_args()
    check(args.exchange, args.output)
