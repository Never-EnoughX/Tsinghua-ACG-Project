"""Run the numerical scene and export one portable frame cache with NumPy."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from physics import Abdomen, Pond, abdominal_proxy, signed_volumes, scan_sole_points
from rigid import (
    FreeToy,
    TorsoSurface,
    scan_collision_sites,
    product,
    with_rotation,
    rotation,
    LOBE_CENTERS,
    LOBE_RADII,
)
from ribbon import BAND_NORMAL, simulate_ribbon_sequence
from taichi_water import runtime_info
from float_body import NODE_XY, weights_for

ROOT = Path(__file__).resolve().parent


def load_config(path=None):
    return json.loads(Path(path or ROOT / "scene.json").read_text(encoding="utf8"))


def run_scene(cfg, *, equilibrated=False, incoming=False, test_load_xy=None, retain_water=True):
    fps, steps = cfg["fps"], cfg["substeps"]
    if (
        min(
            fps,
            steps,
            cfg["seconds"],
            cfg["bunny_mass"],
            cfg["torso_mass"],
            cfg["belly_mass"],
            cfg["bunny_radius"],
        )
        <= 0
    ):
        raise ValueError("Time steps, duration, radii and masses must be positive")
    if cfg["bunny_count"] < 0 or not cfg["takeoff_variation"]:
        raise ValueError("Use a nonnegative bunny count and at least one cue variation")
    time = np.arange(round(fps * cfg["seconds"]) + 1) / fps
    dt = 1 / (fps * steps)
    n = len(time)
    count = cfg["bunny_count"]
    mass, radius = cfg["bunny_mass"], cfg["bunny_radius"]
    water = Pond(cfg)
    z = cfg["fall_height"]
    if equilibrated:
        low, high = -0.9, 0.6
        for _ in range(60):
            z = (low + high) / 2
            buoyant_mass = water.columns(z, 0).sum() * water.dx**2 * water.rho
            if buoyant_mass > cfg["torso_mass"] + cfg["belly_mass"]:
                low = z
            else:
                high = z
        water.previous = water.columns(z, 0)
    if incoming:
        water.eta += 0.12 * np.exp(-(((water.x + 1.45) / 0.40) ** 2) - ((water.y - 0.48) / 0.58) ** 2)
    proxy = abdominal_proxy(ROOT / "assets/naiwa/Naiwa.obj")
    body = Abdomen(proxy, cfg, z, water.mass_fraction)
    if test_load_xy is not None:
        test_force = cfg["bunny_mass"] * cfg["gravity"] * weights_for([test_load_xy])[0]
    sole = scan_sole_points(ROOT / "assets/bunny/bunny.ply", radius) if count else None
    surface = TorsoSurface(ROOT / "assets/naiwa/Naiwa.obj") if count else None
    sites = scan_collision_sites(sole, radius) if count else None
    depart = cfg["first_departure"]
    departures = depart + np.arange(count) * cfg["departure_interval"]
    ribbon = simulate_ribbon_sequence(time, departures, mass=mass, radius=radius)
    starts = np.column_stack(
        [np.interp(departures, time, ribbon["support_pos"][:, k]) for k in range(3)]
    )
    yaws = [
        with_rotation(np.array([1.0, 0, 0, 0]), [0.0, 0.0, np.deg2rad((0, -14, 14, -6, 8)[i % 5])])
        for i in range(count)
    ]
    takeoff = np.asarray(cfg["stage_velocity"]) + np.array(
        [cfg["takeoff_variation"][i % len(cfg["takeoff_variation"])] for i in range(count)]
    ).reshape(count, 3)
    prepare_q = np.zeros((len(time), count, 4))
    prepare_omega = np.zeros((len(time), count, 3))
    for i in range(count):
        previous = 0.0
        for frame, t in enumerate(time):
            lean = 0.35 if ribbon["bunny_supported"][frame, i] else 0.0
            next_angle = previous + 0.28 * (lean - previous)
            prepare_q[frame, i] = product(
                with_rotation(np.array([1.0, 0, 0, 0]), np.array([0, next_angle, 0.0])), yaws[i]
            )
            prepare_omega[frame, i, 1] = (next_angle - previous) * fps
            previous = next_angle
    toys = [None] * count
    bbox = (n, count)
    cache = dict(
        time=time,
        water_x=water.axis,
        water_y=water.axis,
        pond_depth=np.array(cfg["pond_depth"]),
        gravity=np.array(cfg["gravity"]),
        bunny_displaced_volume=np.zeros(n),
        belly_rest=body.surface,
        belly_faces=body.faces,
        torso_z=np.empty(n),
        body_node_xy=NODE_XY.copy(),
        body_node_rest_z=np.zeros(len(NODE_XY)),
        body_node_mass=body.hull.mass.copy(),
        body_node_z=np.empty((n, len(NODE_XY))),
        body_node_delta=np.empty((n, len(NODE_XY))),
        belly_delta=np.empty((n, body.n, 3), np.float32),
        belly_relative_delta=np.empty((n, body.n, 3), np.float32),
        bunny_radius=np.full(count, radius),
        bunny_pos=np.empty((*bbox, 3), np.float32),
        belly_impulse=np.zeros(bbox),
        bunny_pair_impulse=np.zeros(bbox),
        bunny_vz=np.zeros(bbox),
        bunny_quat=prepare_q.copy(),
        bunny_omega=prepare_omega.copy(),
        bunny_vel=np.zeros((*bbox, 3)),
        bunny_airborne=np.zeros(bbox, dtype=bool),
        bunny_departure_s=departures,
        probe=np.empty(n),
        indentation=np.empty(n),
        min_volume_ratio=np.empty(n),
        **ribbon,
    )
    if retain_water:
        cache["water_z"] = np.empty((n, len(water.axis), len(water.axis)), np.float32)
    wave_peaks = np.zeros(n)
    contacts = [None] * count
    volume_minimum = 1.0
    entries = []
    initial_fluid = (water.eta.sum() - water.previous.sum()) * water.dx**2
    mass_error = 0.0
    for frame, end in enumerate(time):
        for sub in range(steps if frame else 0):
            tick = time[frame - 1] + (sub + 1) * dt
            for j in range(count):
                if toys[j] is None and tick > departures[j] + 1e-9:
                    i = min(n - 1, int(round(departures[j] * fps)))
                    toys[j] = FreeToy(
                        starts[j],
                        takeoff[j],
                        prepare_q[i, j],
                        [-0.12, 0.20, 0.05],
                        mass,
                        radius,
                        sites,
                        surface,
                        cfg["contact_friction"],
                    )
                    toys[j].gravity_scale = cfg.get("toy_gravity_factor", 1.0)
                    toys[j].fluid_density = water.rho
                toy = toys[j]
                if toy is not None:
                    toy.clock = tick
                    toy.bottom = -cfg["pond_depth"]
                    toy.water_level = water.level_at(toy.p[:2])
            active = [t for t in toys if t is not None]
            force = water.buoyancy(body.hull, dt)
            if test_load_xy is not None and 0.6 < tick < 2.35:
                # Smoothly apply and remove an off-center diagnostic weight.
                envelope = min(1.0, (tick - 0.6) / 0.20, (2.35 - tick) / 0.20)
                force -= test_force * envelope
            body.step(dt, force, active)
            volume_minimum = min(
                volume_minimum, float(np.min(signed_volumes(body.x, body.tets) / body.volume))
            )
            water.step(body.hull, dt, active)
            if not entries and water.previous.sum() > 0:
                entries.append(float(tick))
            for j, toy in enumerate(toys):
                if toy is not None:
                    cache["belly_impulse"][frame, j] += toy.impulse
                    cache["bunny_pair_impulse"][frame, j] += toy.pair_impulse
                    if contacts[j] is None:
                        contacts[j] = toy.first_contact
        cache["torso_z"][frame] = body.z
        cache["body_node_z"][frame] = body.hull.q
        cache["body_node_delta"][frame] = body.hull.mode_heights()
        if retain_water:
            cache["water_z"][frame] = water.eta
        wave_peaks[frame] = water.eta.max()
        cache["bunny_displaced_volume"][frame] = water.toy_columns.sum() * water.dx**2
        cache["probe"][frame] = (water.eta[water.probe] * water.probe_weights).sum()
        local = body.x[: body.n] - [0, 0, body.z] - body.surface
        cache["belly_delta"][frame] = local
        local[:, 2] -= body.material[: body.n] @ cache["body_node_delta"][frame]
        cache["belly_relative_delta"][frame] = local
        cache["indentation"][frame] = max(0.0, -local[:, 2].min())
        ratio = signed_volumes(body.x, body.tets) / body.volume
        cache["min_volume_ratio"][frame] = ratio.min()
        balance = (water.eta.sum() - water.previous.sum() - water.toy_columns.sum()) * water.dx**2
        mass_error = max(mass_error, abs(balance - initial_fluid))
        for j, toy in enumerate(toys):
            if toy is not None:
                cache["bunny_pos"][frame, j] = toy.p
                cache["bunny_vel"][frame, j] = toy.v
                cache["bunny_vz"][frame, j] = toy.v[2]
                cache["bunny_quat"][frame, j] = toy.q
                cache["bunny_omega"][frame, j] = toy.omega
                cache["bunny_airborne"][frame, j] = toy.first_contact is None
            else:
                cache["bunny_pos"][frame, j] = ribbon["queue_pos"][frame, j]
                if np.isclose(end, departures[j]):
                    cache["bunny_vel"][frame, j] = takeoff[j]
    # -1 is the finite sentinel for an absent impact in a short/perturbed run.
    cache["bunny_first_contact_s"] = np.array([t if t is not None else -1 for t in contacts])
    cache["bunny_land_xy"] = np.array(
        [
            toy.first_pos[:2] if toy is not None and toy.first_pos is not None else [0.0, 0.0]
            for toy in toys
        ]
    ).reshape(count, 2)
    if not all(np.isfinite(a).all() for a in cache.values()):
        raise RuntimeError("Non-finite state in simulation")
    if volume_minimum <= 0:
        raise RuntimeError(
            "A belly tetrahedron inverted within a solver step. Increase substeps or reduce the impact load."
        )
    runtime = runtime_info()
    cache["water_backend"] = np.array(runtime["arch"])
    cache["water_device"] = np.array(runtime.get("device", runtime["arch"]))
    metrics = dict(
        first_water_entry_s=entries[0] if entries else None,
        contact_s=contacts,
        peak_indentation=float(cache["indentation"].max()),
        min_volume_ratio=float(cache["min_volume_ratio"].min()),
        maximum_water_height=float(wave_peaks.max()),
        peak_contact_impulse_per_frame=float(cache["belly_impulse"].max()) if count else 0.0,
        volume_balance_error=mass_error,
        frames=n,
        substeps=steps,
        proxy_tetrahedra=len(body.tets),
        ribbon_impulse=float(ribbon["support_impulse"].sum()),
        proxy_surface_nodes=body.n,
        departures_s=departures.tolist(),
        landing_xy=cache["bunny_land_xy"].tolist(),
        first_contact_kind=[toy.first_kind if toy is not None else None for toy in toys],
        first_belly_contact_s=[toy.first_belly if toy else None for toy in toys],
        first_toy_water_contact_s=[toy.first_water if toy else None for toy in toys],
        peak_bunny_displaced_volume=float(cache["bunny_displaced_volume"].max()),
        hit_belly=[bool(toy and toy.hit_belly) for toy in toys],
        peak_impulse_per_rabbit=cache["belly_impulse"].max(axis=0).tolist(),
        substep_min_volume_ratio=volume_minimum,
        maximum_proxy_penetration=[toy.max_penetration if toy else 0.0 for toy in toys],
        final_positions=cache["bunny_pos"][-1].tolist(),
        final_speeds=np.linalg.norm(cache["bunny_vel"][-1], axis=1).tolist(),
        final_torso_z=float(body.z),
        water_runtime=runtime,
    )
    return cache, metrics


def paired_metrics(base, loaded, start):
    selection = loaded["time"] >= start
    d_torso = base["torso_z"] - loaded["torso_z"]
    d_belly = loaded["indentation"] - base["indentation"]
    d_probe = loaded["probe"] - base["probe"]
    return {
        "extra_indentation": float(d_belly[selection].max()),
        "extra_sinkage": float(d_torso[selection].max()),
        "peak_probe_difference": float(abs(d_probe[selection]).max()),
    }


def hull_response(time, elevations):
    """Extract tilt and genuine nonplanar bending independently of the render skin."""
    design = np.column_stack((np.ones(len(NODE_XY)), NODE_XY))
    coeff = np.linalg.lstsq(design, elevations.T, rcond=None)[0].T
    residual = elevations - coeff @ design.T
    angles = np.rad2deg(np.arctan(coeff[:, 1:]))
    rise = {}
    for label, mask in [
        ("left", NODE_XY[:, 0] < -0.5),
        ("right", NODE_XY[:, 0] > 0.5),
        ("head", NODE_XY[:, 1] > 0.8),
        ("tail", NODE_XY[:, 1] < -0.8),
    ]:
        coordinate = elevations[:, mask].mean(axis=1)
        f = int(np.argmax(abs(coordinate)))
        rise[label] = {"signed_peak_displacement": float(coordinate[f]), "peak_time_s": float(time[f])}
    roll_f = int(np.argmax(abs(angles[:, 0])))
    pitch_f = int(np.argmax(abs(angles[:, 1])))
    return {
        "max_signed_roll_deg": float(angles[roll_f, 0]),
        "roll_peak_time_s": float(time[roll_f]),
        "max_signed_pitch_deg": float(angles[pitch_f, 1]),
        "pitch_peak_time_s": float(time[pitch_f]),
        "max_node_height_spread": float(np.ptp(elevations, axis=1).max()),
        "max_deviation_from_best_fit_plane": float(abs(residual).max()),
        "regions": rise,
    }


def audit_film(cfg, cache, metrics):
    """Verify the serialized-precision output independently of per-step flags."""
    count = cfg["bunny_count"]
    time = cache["time"]
    starts = metrics["departures_s"]
    positions = cache["bunny_pos"].astype(float)
    vel = cache["bunny_vel"]
    qnorm = np.linalg.norm(cache["bunny_quat"], axis=2)
    release_error = []
    first_motion = []
    flight_error = []
    pos_error = []
    samples = []
    dt = 1 / cfg["fps"]
    sub = dt / cfg["substeps"]
    g = np.array([0.0, 0.0, -cfg["gravity"]])
    for j, leave in enumerate(starts):
        f = int(np.argmin(abs(time - leave)))
        release_error.append(float(np.linalg.norm(positions[f, j] - cache["support_pos"][f])))
        first_motion.append((positions[f + 1, j] - positions[f, j]).tolist())
        flying = cache["bunny_airborne"][:, j]
        before = np.flatnonzero(flying[:-1] & flying[1:])
        if not len(before):
            raise RuntimeError("No freely integrated samples for rabbit " + str(j + 1))
        samples.append(int(len(before) + 1))
        flight_error.append(float(abs(vel[before + 1, j] - vel[before, j] - g * dt).max()))
        pos_error.append(
            float(
                abs(
                    positions[before + 1, j]
                    - positions[before, j]
                    - vel[before, j] * dt
                    - 0.5 * g * dt * (dt + sub)
                ).max()
            )
        )
    pair_clearance = None
    compound_overlap = 0.0
    if count > 1:
        pair_clearance = float(
            min(
                np.linalg.norm(positions[:, i] - positions[:, j], axis=1).min() - 2 * cfg["bunny_radius"]
                for i in range(count)
                for j in range(i)
            )
        )
        radii = cfg["bunny_radius"] * LOBE_RADII
        lobes = cfg["bunny_radius"] * LOBE_CENTERS
        for f, t in enumerate(time):
            centers = [
                positions[f, j] + lobes @ rotation(cache["bunny_quat"][f, j]).T
                for j, leave in enumerate(starts)
                if t > leave
            ]
            for j, b in enumerate(centers):
                for a in centers[:j]:
                    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
                    compound_overlap = max(
                        compound_overlap, float((radii[:, None] + radii[None, :] - distances).max())
                    )
    hull_at_belly = cache["body_node_delta"] @ weights_for(cache["belly_rest"][:, :2]).T
    seam_error = float(
        abs(hull_at_belly + cache["belly_relative_delta"][:, :, 2] - cache["belly_delta"][:, :, 2]).max()
    )
    center_error = float(
        abs(
            cache["body_node_z"] @ cache["body_node_mass"] / sum(cache["body_node_mass"])
            - cache["torso_z"]
        ).max()
    )
    recovered = []
    skin_z = cache["belly_relative_delta"][:, :, 2]
    for impact in metrics["first_belly_contact_s"]:
        if impact is None:
            recovered.append(None)
            continue
        prior = max(0, int(np.searchsorted(time, impact)) - 1)
        early = np.flatnonzero((time >= impact) & (time <= impact + 0.32))
        if not len(early):
            recovered.append(None)
            continue
        compression = skin_z[prior] - skin_z[early]
        f, k = np.unravel_index(int(np.argmax(compression)), compression.shape)
        peak = early[f]
        after = np.flatnonzero((time >= time[peak]) & (time <= impact + 0.72))
        bounce = after[np.argmax(skin_z[after, k])]
        recovered.append(
            dict(
                node=int(k),
                max_compression=float(compression[f, k]),
                peak_time_s=float(time[peak]),
                recovery=float(skin_z[bounce, k] - skin_z[peak, k]),
                recovery_time_s=float(time[bounce]),
            )
        )
    passed = (
        all(t is not None for t in metrics["contact_s"])
        and cache["bunny_supported"].sum(axis=1).max() == 1
        and np.all(cache["bunny_supported"].sum(axis=0) > 0)
        and np.all(cache["bunny_visible"])
        and all(d[0] > 0 and d[2] > 0 for d in first_motion)
        and max(flight_error) < 1e-7
        and max(pos_error) < 2e-6
        and np.max(abs(qnorm - 1)) < 2e-7
        and metrics["substep_min_volume_ratio"] > 0
        and seam_error < 1.0e-6
        and center_error < 1.0e-9
        and all(
            kind in {"belly", "torso", "water", "rabbit", "pond_floor"}
            for kind in metrics["first_contact_kind"]
        )
    )
    report = dict(
        passed=bool(passed),
        free_flight_velocity_error=flight_error,
        free_flight_position_error=pos_error,
        free_flight_samples=samples,
        max_quaternion_norm_error=float(abs(qnorm - 1).max()),
        min_pair_clearance=pair_clearance,
        first_post_departure_delta_xyz=first_motion,
        departure_pose_errors=release_error,
        supported_frames_each=cache["bunny_supported"].sum(axis=0).tolist(),
        max_simultaneous_on_band=int(cache["bunny_supported"].sum(axis=1).max()),
        grid_shape=list(cache["water_z"].shape[1:]),
        film_samples=len(time),
        direct_belly_contacts=int(sum(metrics["hit_belly"])),
        maximum_rigid_pair_lobe_overlap=compound_overlap,
        maximum_elastic_abdomen_reconstruction_error=seam_error,
        maximum_center_of_mass_error=center_error,
        local_belly_recovery=recovered,
        peak_rabbit_pair_impulse=cache["bunny_pair_impulse"].max(axis=0).tolist(),
    )
    if not passed:
        raise RuntimeError(f"Film audit failed: {report}")
    return report


def equilibrium_tests(cfg, out):
    """Restart three impact cases at the same hydrostatic state, then halve dt."""
    settings = {**cfg, "seconds": 4.0, "first_departure": 0.50, "bunny_count": 1}
    baseline, bm = run_scene(settings, equilibrated=True, retain_water=False)
    heavy, hm = run_scene(
        {**settings, "bunny_mass": cfg["bunny_mass"] * 1.45}, equilibrated=True, retain_water=False
    )
    empty, _ = run_scene({**settings, "bunny_count": 0}, equilibrated=True, retain_water=False)
    # Doubling both local iteration frequency and temporal resolution changes
    # contact discretization. This is a sensitivity check, not an order estimate.
    fine, fm = run_scene(
        {**settings, "substeps": 2 * cfg["substeps"]}, equilibrated=True, retain_water=False
    )
    record = {
        "single": paired_metrics(empty, baseline, 0.5),
        "heavy": paired_metrics(empty, heavy, 0.5),
        "contact_s": bm["contact_s"][0],
        "heavy_contact_s": hm["contact_s"][0],
        "min_volume_ratio": min(bm["min_volume_ratio"], hm["min_volume_ratio"], fm["min_volume_ratio"]),
        "coarse_dt": 1 / (cfg["fps"] * cfg["substeps"]),
        "fine_dt": 1 / (2 * cfg["fps"] * cfg["substeps"]),
        "coarse_contact_s": bm["contact_s"][0],
        "fine_contact_s": fm["contact_s"][0],
        "coarse_peak_indent": bm["peak_indentation"],
        "fine_peak_indent": fm["peak_indentation"],
        "coarse_min_torso": float(baseline["torso_z"].min()),
        "fine_min_torso": float(fine["torso_z"].min()),
    }
    (out / "equilibrium_tests.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    with (out / "equilibrium.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "time_s",
                "empty_torso",
                "single_torso",
                "heavy_torso",
                "empty_indent",
                "single_indent",
                "heavy_indent",
                "empty_probe",
                "single_probe",
                "heavy_probe",
                "fine_torso",
                "fine_indent",
            ]
        )
        w.writerows(
            zip(
                baseline["time"],
                empty["torso_z"],
                baseline["torso_z"],
                heavy["torso_z"],
                empty["indentation"],
                baseline["indentation"],
                heavy["indentation"],
                empty["probe"],
                baseline["probe"],
                heavy["probe"],
                fine["torso_z"],
                fine["indentation"],
            )
        )
    if record["min_volume_ratio"] <= 0 or bm["contact_s"][0] is None or hm["contact_s"][0] is None:
        raise RuntimeError("Equilibrium contact or finite-volume orientation check failed")
    return record


def matched_band_deflection(cfg, main, departures):
    # Keep the complete art-directed pull/recovery trajectory and pin motion
    # identical. Only the rabbit contact is turned off in this comparison.
    empty = simulate_ribbon_sequence(
        main["time"], departures, mass=cfg["bunny_mass"], radius=cfg["bunny_radius"], carry_load=False
    )
    difference = empty["ribbon_pos"] - main["ribbon_pos"]
    along_normal = difference @ BAND_NORMAL
    if np.any(empty["support_impulse"]) or not np.allclose(difference[:, [0, 4, -5, -1]], 0):
        raise RuntimeError(
            "Ribbon empty-control anchors or impulses do not match the controlled conditions"
        )
    f, _ = np.unravel_index(np.argmax(along_normal), along_normal.shape)
    return {
        "loaded_minus_empty_band_deflection": float(along_normal.max()),
        "matched_ribbon_control_time_s": float(main["time"][f]),
        "matched_ribbon_control_vertical_delta": float(difference[:, :, 2].max()),
    }


def validate(cfg, main, main_metrics, out):
    from whole_pond import write_wave_audit

    control, control_m = run_scene({**cfg, "bunny_count": 0}, retain_water=True)
    single, single_m = (
        (main, main_metrics)
        if cfg["bunny_count"] == 1
        else run_scene({**cfg, "bunny_count": 1}, retain_water=False)
    )
    heavy, heavy_m = run_scene(
        {**cfg, "bunny_count": 1, "bunny_mass": cfg["bunny_mass"] * 1.45}, retain_water=False
    )
    quiet_cfg = {**cfg, "seconds": 3.5, "bunny_count": 0}
    still, _ = run_scene(quiet_cfg, equilibrated=True, retain_water=False)
    wave, wave_m = run_scene(quiet_cfg, equilibrated=True, incoming=True, retain_water=False)
    right, _ = run_scene(quiet_cfg, equilibrated=True, test_load_xy=(0.48, 0.26), retain_water=False)
    left, _ = run_scene(quiet_cfg, equilibrated=True, test_load_xy=(-0.48, 0.26), retain_water=False)
    quiet_nodes = still["body_node_z"]
    right_change = right["body_node_z"] - quiet_nodes
    left_change = left["body_node_z"] - quiet_nodes
    wave_change = wave["body_node_z"] - quiet_nodes
    distributed = {
        "node_count": len(NODE_XY),
        "production": hull_response(main["time"], main["body_node_delta"]),
        "asymmetric_incident_wave": hull_response(still["time"], wave_change),
        "off_center_load": hull_response(still["time"], right_change),
        "mirror_load": hull_response(still["time"], left_change),
        "load_xy": [0.48, 0.26],
        "mass": cfg["bunny_mass"],
        "opposite_load_mirror_error": float(
            abs(right_change.reshape(-1, 5, 3) - left_change.reshape(-1, 5, 3)[:, :, ::-1]).max()
        ),
    }
    if (
        distributed["off_center_load"]["max_signed_roll_deg"]
        * distributed["mirror_load"]["max_signed_roll_deg"]
        >= 0
        or distributed["asymmetric_incident_wave"]["max_deviation_from_best_fit_plane"] < 1e-5
    ):
        raise RuntimeError("Off-center excitation failed to produce physical hull rotation and bending.")
    with (out / "distributed_body.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_s",
                *[f"{case}_node_{k}" for case in ("right", "left", "wave") for k in range(len(NODE_XY))],
            ]
        )
        writer.writerows(np.column_stack((still["time"], right_change, left_change, wave_change)))
    varied = {
        **cfg,
        "bunny_count": 1,
        "toy_gravity_factor": 1.22,
        "seconds": min(cfg["seconds"], cfg["first_departure"] + 3.6),
    }
    _, var_m = run_scene(varied, retain_water=False)
    dxy = np.asarray(var_m["landing_xy"][0]) - single_m["landing_xy"][0]
    variation = dict(
        baseline_gravity=cfg["gravity"],
        changed_gravity=cfg["gravity"] * varied["toy_gravity_factor"],
        baseline_first_contact_s=single_m["contact_s"][0],
        changed_first_contact_s=var_m["contact_s"][0],
        baseline_xy=single_m["landing_xy"][0],
        changed_xy=var_m["landing_xy"][0],
        horizontal_difference=float(np.linalg.norm(dxy)),
        changed_contact_kind=var_m["first_contact_kind"][0],
    )
    if (
        variation["horizontal_difference"] < 0.10
        or abs(variation["changed_first_contact_s"] - variation["baseline_first_contact_s"]) < 0.03
    ):
        raise RuntimeError("Gravity perturbation did not alter free-flight landing as expected")
    start = cfg["first_departure"]
    coarse_cfg = {**cfg, "water_cells": 97, "seconds": 2.75, "bunny_count": 0}
    coarse, cm = run_scene(coarse_cfg, retain_water=False)
    n = len(coarse["time"])
    grid_check = dict(
        coarse_cells=97,
        fine_cells=cfg["water_cells"],
        comparison_end_s=coarse_cfg["seconds"],
        coarse_dx=2 * cfg["pond_half_width"] / 96,
        fine_dx=2 * cfg["pond_half_width"] / (cfg["water_cells"] - 1),
        coarse_peak_height=cm["maximum_water_height"],
        fine_peak_height=float(main["water_z"][:n].max()),
        coarse_min_torso=float(coarse["torso_z"].min()),
        fine_min_torso=float(main["torso_z"][:n].min()),
        probe_rms_difference=float(np.sqrt(np.mean((main["probe"][:n] - coarse["probe"]) ** 2))),
    )
    record = dict(
        scene=main_metrics,
        control=control_m,
        single_case=single_m,
        heavy_case=heavy_m,
        water_grid_sensitivity=grid_check,
        distributed_body=distributed,
        film_audit=audit_film(cfg, main, main_metrics),
        flight_variation=variation,
        baseline_mass=cfg["bunny_mass"],
        heavy_mass=cfg["bunny_mass"] * 1.45,
        main_against_empty=paired_metrics(control, main, start),
        baseline_against_empty=paired_metrics(control, single, start),
        heavy_against_empty=paired_metrics(control, heavy, start),
        incoming_wave_heave_difference=float(abs(wave["torso_z"] - still["torso_z"]).max()),
        still_drift_final_second=float(np.ptp(still["torso_z"][-cfg["fps"] :])),
        incoming_volume_balance_error=wave_m["volume_balance_error"],
        **matched_band_deflection(cfg, main, main_metrics["departures_s"]),
    )
    preceding = control
    if cfg["bunny_count"] > 1:
        preceding, _ = run_scene({**cfg, "bunny_count": cfg["bunny_count"] - 1}, retain_water=True)
        t = main["time"] >= main_metrics["departures_s"][-1]
        record["last_rabbit_marginal_effect"] = {
            "baseline_rabbits": cfg["bunny_count"] - 1,
            "loaded_rabbits": cfg["bunny_count"],
            "max_abs_torso_difference": float(abs(preceding["torso_z"][t] - main["torso_z"][t]).max()),
            "max_abs_probe_difference": float(abs(preceding["probe"][t] - main["probe"][t]).max()),
            "max_abs_indentation_difference": float(
                abs(preceding["indentation"][t] - main["indentation"][t]).max()
            ),
            "max_earlier_rabbit_difference": float(
                np.linalg.norm(preceding["bunny_pos"][t] - main["bunny_pos"][t, :-1], axis=2).max()
            ),
        }
    write_wave_audit(main, control, preceding, cfg, out)
    with (out / "scene.npz").open("rb") as stream:
        record["scene_cache_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "validation.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    with (out / "comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "empty_torso",
                "baseline_torso",
                "heavy_torso",
                "empty_indent",
                "baseline_indent",
                "heavy_indent",
                "empty_probe",
                "baseline_probe",
                "heavy_probe",
                "baseline_impulse",
                "heavy_impulse",
                "film_torso",
                "film_indent",
                "film_probe",
                *[f"film_bunny_{i+1}_impulse" for i in range(cfg["bunny_count"])],
            ]
        )
        for row in zip(
            main["time"],
            control["torso_z"],
            single["torso_z"],
            heavy["torso_z"],
            control["indentation"],
            single["indentation"],
            heavy["indentation"],
            control["probe"],
            single["probe"],
            heavy["probe"],
            single["belly_impulse"].sum(axis=1),
            heavy["belly_impulse"].sum(axis=1),
            main["torso_z"],
            main["indentation"],
            main["probe"],
            *main["belly_impulse"].T,
        ):
            writer.writerow(row)
    passing = (
        main_metrics["min_volume_ratio"] > 0
        and heavy_m["min_volume_ratio"] > 0
        and main_metrics["volume_balance_error"] < 1e-8
        and all(t is not None for t in main_metrics["contact_s"])
        and min(record["baseline_against_empty"].values()) > 1e-5
        and record["incoming_wave_heave_difference"] > 1e-5
    )
    if not passing:
        raise RuntimeError(f"Validation failed. Inspect {out/'validation.json'}")
    print(json.dumps(record, indent=2), flush=True)
    print(json.dumps(equilibrium_tests(cfg, out), indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, default=ROOT / "scene.json")
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument("--mass", type=float)
    p.add_argument("--count", type=int)
    p.add_argument("--validate", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.scene)
    if a.mass is not None:
        cfg["bunny_mass"] = a.mass
    if a.count is not None:
        cfg["bunny_count"] = a.count
    if a.validate and cfg["bunny_count"] < 1:
        p.error("--validate requires at least one rabbit in the main film.")
    a.output.mkdir(exist_ok=True, parents=True)
    cache, metrics = run_scene(cfg)
    target = a.output / "scene.npz"
    if target.exists():
        with tempfile.NamedTemporaryFile(dir=a.output, suffix=".npz", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            np.savez_compressed(temporary, **cache)
            os.replace(temporary, target)
        except PermissionError as exc:
            raise PermissionError(
                f"Close any reader of {target}; the finished replacement is available at {temporary}"
            ) from exc
        else:
            temporary.unlink(missing_ok=True)
    else:
        with target.open("xb") as stream:
            np.savez_compressed(stream, **cache)
    (a.output / "scene_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print(json.dumps(metrics, indent=2), flush=True)
    if a.validate:
        validate(cfg, cache, metrics, a.output)


if __name__ == "__main__":
    main()
