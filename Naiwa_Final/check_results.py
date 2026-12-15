"""Independently check a saved numeric cache, including the free-flight interval."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(cache, config, require_landings=False):
    t = cache["time"]
    pos = cache["bunny_pos"]
    vel = cache["bunny_vel"]
    quat = cache["bunny_quat"]
    airborne = cache["bunny_airborne"]
    count = pos.shape[1]
    require(count == config["bunny_count"], "Unexpected number of rigid bodies")
    require(len(t) > 1 and np.all(np.diff(t) > 0), "Frame clock must increase")
    require(pos.shape == vel.shape == (len(t), count, 3), "Rigid-state dimensions")
    require(quat.shape == (len(t), count, 4), "Rigid orientation dimensions")
    require(np.isfinite(pos).all() and np.isfinite(vel).all(), "Nonfinite rigid dynamics")
    require(np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=2.e-4), "Invalid orientation")
    require(np.min(cache["min_volume_ratio"]) > 0, "Inverted abdominal tetrahedron")
    require(np.isfinite(cache["water_z"]).all(), "Nonfinite water elevation")
    hull={}
    if "body_node_z" in cache:
        from float_body import weights_for
        xy,z=cache["body_node_xy"],cache["body_node_z"]
        mass=cache["body_node_mass"]
        mean=cache["torso_z"]
        require(z.shape==(len(t),len(xy)) and np.isfinite(z).all(),"Invalid flotation lattice")
        require(np.allclose(z@mass/mass.sum(),mean,atol=1.e-8),"Body centre inconsistent with nodal masses")
        local=cache["belly_relative_delta"]
        physical=cache["belly_delta"]
        carried=(z-mean[:,None])@weights_for(cache["belly_rest"][:,:2]).T
        require(np.allclose(physical[:,:,2]-carried,local[:,:,2],atol=1.e-6),"Belly deformation double counted")
        require(np.allclose(np.maximum(0.,-local[:,:,2].min(axis=1)),cache["indentation"],atol=1.e-6),
                "Belly indentation should exclude body pitch, roll and bending")
        A=np.column_stack((np.ones(len(xy)),xy))
        fit=np.linalg.lstsq(A,z.T,rcond=None)[0]
        residual=float(np.max(abs(z.T-A@fit)))
        if require_landings:
            require(residual>1.e-4 and cache["indentation"].max()>1.e-3,
                    "The film must show independent body bending and belly deformation")
        hull={"body_nodes":len(xy),"maximum_departure_from_a_rigid_plane":residual,
              "peak_indentation_relative_to_body":float(cache["indentation"].max()),
              "water_device":str(cache["water_device"])}
    ribbon = cache["ribbon_pos"].reshape(len(t), -1, 5, 3)
    anchors = ribbon[:, [0, -1]]
    require(np.max(np.abs(anchors - anchors[0])) < 1.e-5, "Ribbon attachment drift")
    departures = cache["bunny_departure_s"]
    impulses = cache["belly_impulse"]
    pair_impulses = cache["bunny_pair_impulse"]
    kinds = []
    events = []
    for j in range(count):
        # Compare adjacent untouched free-flight samples. The first sample can
        # include the artist's entry cue, so leave a full frame on either side.
        free = (airborne[:-1, j] & airborne[1:, j] &
                (t[:-1] >= departures[j] + 1.01 / config["fps"]))
        if not np.any(free):
            require(not require_landings, f"Rabbit {j+1} has no complete free-flight steps")
        else:
            dt = np.diff(t)[free, None]
            measured_acceleration = np.diff(vel[:, j], axis=0)[free] / dt
            gravity = np.array([0., 0., -config["gravity"]])
            require(np.max(abs(measured_acceleration - gravity)) < .015, f"Rabbit {j+1} free-flight acceleration")
            mean_velocity = .5 * (vel[1:, j][free] + vel[:-1, j][free])
            error = abs(np.diff(pos[:, j], axis=0)[free] - dt * mean_velocity)
            # Semi-implicit substeps incur half a substep of velocity bias.
            tolerance = .6 * config["gravity"] / (config["fps"]**2 * config["substeps"]) + 8.e-5
            require(error.max() < tolerance, f"Rabbit {j+1} position/velocity consistency")
        hit = np.flatnonzero((impulses[:,j] > 1.e-6) | (pair_impulses[:,j] > 1.e-6))
        if require_landings:
            require(len(hit) > 0 and t[hit[0]] > departures[j], f"Rabbit {j+1} lacks a contact impulse")
        kinds.append(None if not len(hit) else ("abdomen" if impulses[hit[0],j]>1.e-6 else "another rabbit"))
        events.append(None if not len(hit) else round(float(t[hit[0]]), 4))
    if require_landings:
        require(abs(t[-1] - config["seconds"]) <= 0.5 / config["fps"] + 1.e-8, "Unexpected scene duration")
        require(all(a < b for a, b in zip(events, events[1:])), "First contacts must occur in order")
    return {"frames": len(t), "bodies": count, "contact_frames_s": events,"contact_with":kinds,
            "minimum_saved_tetrahedron_volume_ratio": float(cache["min_volume_ratio"].min()),**hull}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "results/scene.npz")
    parser.add_argument("--scene", type=Path, default=ROOT / "scene.json")
    parser.add_argument("--count", type=int, help="Match an override used by simulate.py")
    parser.add_argument("--require-landings", action="store_true")
    parser.add_argument("--reference", type=Path, help="Compare against an independently regenerated numerical cache")
    parser.add_argument("--output", type=Path, help="Write the audit as JSON")
    args = parser.parse_args()
    config = json.loads(args.scene.read_text(encoding="utf-8"))
    if args.count is not None:
        config["bunny_count"] = args.count
    with np.load(args.cache, allow_pickle=False) as cache:
        report = check(cache, config, args.require_landings)
        if args.reference:
            with np.load(args.reference,allow_pickle=False) as reference:
                require(set(cache.files)==set(reference.files),"Cache schemas differ")
                for key in sorted(cache.files):
                    require(np.array_equal(cache[key],reference[key]),f"Independent rebuild differs at {key}")
                report["identical_arrays_in_independent_run"]=len(cache.files)
        record=json.dumps(report,indent=2)
        if args.output:
            args.output.write_text(record,encoding="utf8")
        print(record)
