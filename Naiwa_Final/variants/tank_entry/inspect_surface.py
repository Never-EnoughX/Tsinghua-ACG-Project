"""Measure the shape of the exported splash directly from the rendered geometry."""
import argparse
import json
from pathlib import Path

import numpy as np


def outline(vertices, center, pixel_size=.075):
    # Each horizontal bin contributes its highest point once; finely tessellated
    # patches would otherwise carry more weight just because they have more faces.
    rel = vertices[:, :2] - center
    distance = np.linalg.norm(rel, axis=1)
    selected = (distance >= .65) & (distance <= 1.6)
    rel, z = rel[selected], vertices[selected, 2]
    cell, inverse = np.unique(np.floor(rel / pixel_size).astype(int), axis=0, return_inverse=True)
    tops = np.full(len(cell), -np.inf)
    np.maximum.at(tops, inverse, z)
    angle = np.arctan2(cell[:, 1] + .5, cell[:, 0] + .5)
    sector = np.floor(((angle + 2 * np.pi) % (2 * np.pi)) / (np.pi / 4)).astype(int)
    if any(not np.any(sector == k) for k in range(8)):
        raise ValueError('Insufficient surface coverage around the body.')
    return [float(np.quantile(tops[sector == k], .9)) for k in range(8)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('water', type=Path)
    parser.add_argument('body', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.body, allow_pickle=False) as state:
        time = state['time'].copy()
        position = state['position'].copy()
        quat = state['quaternion']
        if len(time) < 2 or not np.all(np.diff(time) > 0) or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4):
            raise ValueError('Invalid body cache timestamps or quaternions.')
    manifest = json.loads((args.water / 'manifest.json').read_text(encoding='utf-8'))
    first_contact = manifest['first_wetted_frame_s']
    fps = manifest['fps']
    results = []
    for i, row in enumerate(manifest['frames']):
        if row['index'] != i or Path(row['file']).name != row['file']:
            raise ValueError(f'Invalid water frame mapping at {i}')
        source = args.water / row['file']
        with np.load(source, allow_pickle=False) as mesh:
            v, f = mesh['vertices'], mesh['faces']
            drops, radii = mesh['drops'], mesh['radii']
            t = row['time']
            if abs(t - i/fps) > 1e-6:
                raise ValueError(f'Invalid water frame time: {t}')
            if not (len(f) > 0 and 0 <= f.min() <= f.max() < len(v) and
                    np.isfinite(v).all() and np.isfinite(drops).all() and np.isfinite(radii).all()
                    and len(drops) == len(radii) and np.all(radii > 0)):
                raise ValueError(f'Invalid geometry at {source.name}')
            center = [np.interp(t, time, position[:, axis]) for axis in (0, 1)]
            sectors = outline(v[np.unique(f)], center)
            results.append(dict(frame=i, time=t, triangles=len(f), visible_drops=len(drops),
                                sector_p90_z=sectors, sector_range=float(np.ptp(sectors))))
    before = [f for f in results if f['time'] < first_contact - .08]
    entry = [f for f in results if first_contact <= f['time'] <= first_contact + .60]
    if not before or not entry:
        raise ValueError('Need water frames from before and during entry.')
    report = dict(frame_count=len(results), frame_rate=fps, interval='first 0.6 s after first contact',
                  sector_method='Per 0.075-wide XY bin measure top mesh height. On ring with radii 0.65 to 1.60 around the instantaneous body origin, take the 90th percentile in each of eight angular sectors. Sector range is maximum minus minimum of those eight heights, in scene units.',
                  first_contact_s=first_contact,
                  pre_entry_median_sector_range=float(np.median([f['sector_range'] for f in before])),
                  peak_entry_asymmetry=max(entry, key=lambda f: f['sector_range']),
                  peak_renderable_drops=max(f['visible_drops'] for f in results), frames=results)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('frames','sector_method')}))


if __name__ == '__main__':
    main()
