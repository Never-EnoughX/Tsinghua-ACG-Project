"""Skinned character with half-emerged static flotation in fresh water.

The dry geometry, submerged quadrature, solid FLIP obstacle and visible mesh
share the supplied OBJ's belly-up frame: local=(x,height-1.585,forward).
Quaternions use w,x,y,z; position is the translated OBJ origin, not the COM.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tank_entry"))
from body_entry import matrix, quat_product, spin


def read_field():
    with np.load(HERE / "cache/geometry/skin_sdf.npz") as f:
        return f["sdf"], f["origin"], float(f["spacing"])


def skin_distance(points, sdf, origin, dx):
    loc = np.clip((points - origin) / dx, 0, np.array(sdf.shape) - 1.000001)
    base = loc.astype(np.int64)
    frac = loc - base
    result = np.zeros(len(points))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                a = frac[:, 0] if i else 1 - frac[:, 0]
                b = frac[:, 1] if j else 1 - frac[:, 1]
                c = frac[:, 2] if k else 1 - frac[:, 2]
                result += (
                    a * b * c * sdf[base[:, 0] + i, base[:, 1] + j, base[:, 2] + k]
                )
    return result


def quadrature(stride=4):
    """Aggregate true occupied voxels; volume and centroid survive coarsening."""
    sdf, origin, dx = read_field()
    indices = np.argwhere(sdf < 0)
    bins = indices // stride
    _, inv = np.unique(bins, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    points = origin + dx * np.stack(
        [np.bincount(inv, weights=indices[:, i]) / counts for i in range(3)], axis=1
    )
    return points, counts * dx**3, dx


def hull_support(points):
    # Exact original-surface support vertices for hundreds of view directions.
    # Only used to activate water sampling. The final floor QA checks all verts.
    dirs = []
    for i in range(176):
        z = 1.0 - 2 * (i + 0.5) / 176
        ang = i * 2.39996323
        dirs.append(
            [np.sqrt(1 - z * z) * np.cos(ang), np.sqrt(1 - z * z) * np.sin(ang), z]
        )
    ids = []
    for first in range(0, len(dirs), 8):
        ids.extend((points @ np.asarray(dirs[first : first + 8]).T).argmin(axis=0))
    return points[np.unique(ids)]


class TankBody:
    def __init__(self):
        self.local_points, self.point_volume, dx = quadrature()
        self.volume = float(self.point_volume.sum())
        with np.load(HERE / "cache/geometry/skin_surface.npz") as f:
            self.support = hull_support(f["points"])
        self.density = 1000.0
        self.density_ratio = 0.54
        self.mass = self.density_ratio * self.density * self.volume
        self.gravity = 9.81
        # Slightly lighter ventral tissue and denser dorsal core. Normalize
        # once, including the actual hand/foot/leg volumes, to exactly 0.54.
        rel = self.local_points - np.array([0.0, 0.20, 0.29])
        core = self.local_points - np.array([0.0, 0.13, -0.24])
        material = (
            1.0
            + 0.24 * np.exp(-0.5 * ((core / [0.56, 0.80, 0.23]) ** 2).sum(axis=1))
            - 0.40 * np.exp(-0.5 * ((rel / [0.49, 0.63, 0.24]) ** 2).sum(axis=1))
        )
        lump = (
            self.mass
            * material
            * self.point_volume
            / np.sum(material * self.point_volume)
        )
        self.local_com = lump @ self.local_points / self.mass
        self.arms = self.local_points - self.local_com
        second = (self.arms * lump[:, None]).T @ self.arms
        self.inertia = np.eye(3) * (np.trace(second) + self.mass * dx**2 / 6) - second
        self.inverse_inertia = np.linalg.inv(self.inertia)
        self.center_of_mass = np.array([0.40, 0.0, 3.95])
        self.velocity = np.zeros(3)
        self.quaternion = quat_product(
            spin([0.0, np.deg2rad(53), 0.0]), spin([np.deg2rad(10), 0.0, 0.0])
        )
        self.omega = np.zeros(3)
        self.angular_momentum = np.zeros(3)
        self.immersed_volume = 0.0
        self.last_water_force = np.zeros(3)
        self.last_water_torque = np.zeros(3)
        self.last_drag_power = 0.0
        self.spacing = 4 * dx
        # Linear decay captures low-speed return-flow resistance; quadratic
        # pressure drag dissipates the fast initial dive. Both remove energy.
        self.linear_drag = 2.55
        self.quadratic_drag = 0.33
        self.rotational_drag = 2.7

    def pose(self):
        return self.center_of_mass - matrix(
            self.quaternion
        ) @ self.local_com, self.quaternion.copy()

    def tilt(self):
        n = matrix(self.quaternion)[:, 2]
        return np.degrees(
            [np.arctan2(n[0], n[2]), -np.arcsin(np.clip(n[1], -1.0, 1.0))]
        )

    def hull_bottom(self):
        p, q = self.pose()
        return float(p[2] + np.min(self.support @ matrix(q)[2]))

    @property
    def angular_velocity(self):
        return self.omega

    def step(self, dt, surface_height=None, water_velocity=None, dry=False):
        r = matrix(self.quaternion)
        arms = self.arms @ r.T
        pos = self.center_of_mass + arms
        h = surface_height(pos[:, :2]) if callable(surface_height) else surface_height
        if h is None:
            h = 0.0
        wet = (
            np.zeros(len(arms))
            if dry
            else np.clip(0.5 + (h - pos[:, 2]) / self.spacing, 0.0, 1.0)
        )
        wet_v = self.point_volume * wet
        self.immersed_volume = float(wet_v.sum())
        vel = self.velocity + np.cross(self.omega, arms)
        flow = water_velocity(pos) if callable(water_velocity) else water_velocity
        if flow is not None:
            vel -= flow
        drag = (
            -self.density
            * (
                wet_v
                * (self.linear_drag + self.quadratic_drag * np.linalg.norm(vel, axis=1))
            )[:, None]
            * vel
        )
        torque_d = np.zeros(3)
        if self.immersed_volume > 0:
            centered = arms - wet_v @ arms / self.immersed_volume
            omega_v = np.cross(self.omega, centered)
            torque_d = np.cross(
                centered,
                -self.density * self.rotational_drag * wet_v[:, None] * omega_v,
            ).sum(axis=0)
        self.last_drag_power = float((drag * vel).sum() + torque_d @ self.omega)
        forces = drag.copy()
        forces[:, 2] += self.density * self.gravity * wet_v
        self.last_water_force = forces.sum(axis=0)
        self.last_water_torque = np.cross(arms, forces).sum(axis=0) + torque_d
        a = self.last_water_force / self.mass - np.array([0.0, 0.0, self.gravity])
        dv = dt * a
        self.center_of_mass += dt * (self.velocity + 0.5 * dv)
        self.velocity += dv
        self.angular_momentum += dt * self.last_water_torque
        self.omega = r @ self.inverse_inertia @ r.T @ self.angular_momentum
        self.quaternion = quat_product(spin(dt * self.omega), self.quaternion)
        self.quaternion /= np.linalg.norm(self.quaternion)
        r = matrix(self.quaternion)
        self.omega = r @ self.inverse_inertia @ r.T @ self.angular_momentum


def reference(duration=12, fps=24, substeps=8, body=None):
    body = TankBody() if body is None else body
    data = {
        k: []
        for k in (
            "time",
            "position",
            "quaternion",
            "velocity",
            "angular_velocity",
            "immersed_volume",
            "incident_plane",
            "hull_bottom",
        )
    }
    dt = 1 / (substeps * fps)
    for frame in range(round(duration * fps) + 1):
        for _ in range(substeps if frame else 0):
            body.step(dt)
        p, q = body.pose()
        for k, v in zip(
            data,
            (
                frame / fps,
                p,
                q,
                body.velocity,
                body.omega,
                body.immersed_volume,
                np.zeros(3),
                body.hull_bottom(),
            ),
        ):
            data[k].append(np.array(v, copy=True))
    return {k: np.stack(v) for k, v in data.items()}


def audit(data, bottom, half=(2.7, 2.05)):
    t, q, p = (data[k] for k in ("time", "quaternion", "position"))
    rot = np.stack([matrix(x) for x in q])
    n = len(t)
    plane = data["incident_plane"]
    a, b, c = plane.T
    wnorm = np.stack([-b, -c, np.ones(n)], axis=1)
    # For any local point its signed height from the world free-surface plane
    # follows a single dot product per frame. This avoids a geometry surrogate.
    directions = np.einsum("nj,njk->nk", wnorm, rot)
    offsets = (p * wnorm).sum(axis=1) - a
    with np.load(HERE / "cache/geometry/skin_surface.npz") as f:
        vertices, areas = f["points"].astype(float), f["area"].astype(float)
    field, origin, dx = read_field()
    volume_nodes = origin + np.argwhere(field < 0) * dx
    legs = vertices[:, 1] < -0.70
    vis_min = []
    vis_max = []
    min_z = []
    peak = []
    vol = []
    legs_wet = []
    legs_gap = []
    wall_clearance = []
    for i in range(n):
        distance = vertices @ directions[i] + offsets[i]
        wet = distance <= 0
        vis_min.append(float(distance.min()))
        vis_max.append(float(distance.max()))
        world_z = vertices @ rot[i, 2] + p[i, 2]
        min_z.append(float(world_z.min()))
        legs_gap.append(float(world_z[legs].min() - bottom))
        world_xy = vertices @ rot[i, :2].T + p[i, :2]
        wall_clearance.append(
            (
                np.min(world_xy[:, 0]) + half[0],
                half[0] - np.max(world_xy[:, 0]),
                np.min(world_xy[:, 1]) + half[1],
                half[1] - np.max(world_xy[:, 1]),
            )
        )
        peak.append(float(np.sum(areas[wet]) / areas.sum()))
        legs_wet.append(float(np.sum(areas[wet & legs]) / areas[legs].sum()))
        vol.append(float(np.mean(volume_nodes @ directions[i] + offsets[i] <= 0)))
    peak = np.asarray(peak)
    vol = np.asarray(vol)
    vis_max = np.asarray(vis_max)
    com = p + np.einsum("nij,j->ni", rot, TankBody().local_com)
    deepest = int(np.argmin(com[:, 2]))
    wet = np.flatnonzero(vol > 0.0)
    full = np.flatnonzero(vis_max <= 0.0)
    exposed = np.flatnonzero((np.arange(n) > deepest) & (vis_max > 0.01))
    vt = data["velocity"][:, 2]
    old_mesh_min = 1.68 + float(vertices[:, 2].min())
    fps = 1 / np.median(np.diff(t))
    settled = (np.abs(vt) < 0.09) & (np.abs(vol - 0.54) < 0.035)
    sustain = np.flatnonzero(np.logical_and.accumulate(settled[::-1])[::-1])
    sustain = sustain[sustain > deepest]
    interpolation_error = np.abs(
        skin_distance(vertices, sdf=field, origin=origin, dx=dx)
    )
    walls = np.amin(wall_clearance, axis=0)
    record = dict(
        fps=float(fps),
        duration_s=float(t[-1]),
        reference="unbroken incident-water plane fitted from the resolved tank water; surface-wet percentage is area weighted on the actual OBJ, volume is classified on all interior skin SDF voxels. Local air cavities and drops are excluded from this bulk-waterline measure.",
        density_ratio=0.54,
        body_density_kg_m3=540,
        water_density_kg_m3=1000,
        skinned_volume_units3=float(len(volume_nodes) * dx**3),
        visible_vertices=len(vertices),
        leg_vertices=int(legs.sum()),
        initial_lowest_mesh_height=float(min_z[0]),
        old_initial_mesh_lowest=old_mesh_min,
        first_wet_sample_s=float(t[wet[0]]) if len(wet) else None,
        previous_frame_downward_speed=float(-vt[max(wet[0] - 1, 0)])
        if len(wet)
        else None,
        max_submerged_volume_fraction=float(vol.max()),
        max_submerged_surface_fraction=float(peak.max()),
        frames_volume_at_least_98pct=int(np.count_nonzero(vol >= 0.98)),
        frames_100pct_real_mesh_below_bulk_waterline=int(len(full)),
        first_all_skin_below_s=float(t[full[0]]) if len(full) else None,
        last_all_skin_below_s=float(t[full[-1]]) if len(full) else None,
        max_depth_of_highest_skin_below_bulk_waterline=float(max(0, -vis_max.min())),
        deepest_com_s=float(t[deepest]),
        deepest_com_z=float(com[deepest, 2]),
        first_reemergence_over_1cm_s=float(t[exposed[0]]) if len(exposed) else None,
        steady_fluctuation_band_reached_s=float(t[sustain[0]])
        if len(sustain)
        else None,
        deep_to_steady_s=float(t[sustain[0]] - t[deepest]) if len(sustain) else None,
        minimum_clearance_from_floor=float(min(min_z) - bottom),
        minimum_leg_clearance_from_floor=float(min(legs_gap)),
        minimum_clearance_from_side_walls=dict(
            zip(("xminus", "xplus", "yminus", "yplus"), map(float, walls))
        ),
        visible_leg_versus_sdf_abs_error_p95_p99_max=np.quantile(
            interpolation_error[legs], [0.95, 0.99, 1]
        ).tolist(),
        final_volume_below_bulk_waterline=float(vol[-1]),
        max_leg_submerged_area_fraction=float(max(legs_wet)),
        final_visible_surface_fraction_above_water=float(1 - peak[-1]),
        final_leg_submerged_area_fraction=float(legs_wet[-1]),
        final_vertical_speed=float(vt[-1]),
        final_highest_skin_above_bulk_waterline=float(vis_max[-1]),
        com_rise_since_deepest=float(com[-1, 2] - com[deepest, 2]),
        final_degrees_from_belly_up=float(
            np.degrees(np.arccos(np.clip(rot[-1, 2, 2], -1, 1)))
        ),
        final_quarter_mean_submergence=float(vol[3 * n // 4 :].mean()),
        lowest_floor=bottom,
    )
    return record, dict(
        time=t,
        com_z=com[:, 2],
        body_vertical_speed=vt,
        volume_submerged=vol,
        surface_submerged=peak,
        legs_submerged=legs_wet,
        skin_highest_above_plane=vis_max,
        skin_lowest_z=min_z,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--duration", type=float, default=6)
    cli.add_argument("--bottom", type=float, default=-2.115)
    cli.add_argument("--half-x", type=float, default=2.7)
    cli.add_argument("--half-y", type=float, default=2.05)
    args = cli.parse_args()
    out = HERE / "results"
    out.mkdir(parents=True, exist_ok=True)
    if args.audit:
        with np.load(args.audit) as f:
            data = {k: f[k] for k in f.files}
        manifest = args.audit.parent / '.density/run.json'
        if manifest.is_file():
            geometry = json.loads(manifest.read_text(encoding='utf8'))
            args.bottom = geometry['bottom']
            args.half_x, args.half_y = geometry['tank_half_extents']
        key = "coupled"
        checksum = hashlib.sha256(args.audit.read_bytes()).hexdigest()
    else:
        data = reference(args.duration)
        key = "still"
        checksum = None
        np.savez_compressed(out / "still_water_body.npz", **data)
    results, traces = audit(data, args.bottom, (args.half_x, args.half_y))
    if key == "still":
        results["reference"] = (
            "Independent hydrostatic control in initially motionless water, integrated with the reference plane z=0. The final 3D coupled run has a separately measured surface plane."
        )
    if checksum:
        results["source_sha256"] = checksum
    (out / f"{key}_immersion.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
    np.savez_compressed(out / f"{key}_immersion_timeseries.npz", **traces)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
