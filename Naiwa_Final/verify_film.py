"""Verify a reopened Blender film against its independent simulation cache.

Run with the .blend already opened by Blender's command line, for example
`blender -b film/Naiwa_Pond.blend -P verify_film.py -- --output results/film_validation.json`.
All Blender state used for inspection stays in memory.
"""

import argparse
import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_film import transfer_map
from float_body import weights_for


def positions(vertices):
    coords = np.empty(3 * len(vertices), dtype=np.float32)
    vertices.foreach_get('co', coords)
    return coords.reshape(-1, 3)


def boundary(mesh):
    geometry = bmesh.new()
    geometry.from_mesh(mesh)
    indices = [v.index for v in geometry.verts if v.is_boundary]
    geometry.free()
    return indices


def detailed_water(scene, manifest, time, frames):
    if not manifest.is_file():
        return 0
    collection = bpy.data.collections['Taichi • local 3D water surface']
    entries = json.loads(manifest.read_text(encoding='utf-8-sig'))['frames']
    checked = 0
    for item in entries:
        with np.load(manifest.parent / item['file'], allow_pickle=False) as source:
            coords = source['vertices']
            faces = source['faces']
            if not len(faces):
                continue
            sample = np.argmin(np.abs(time - item['time']))
            scene.frame_set(int(frames[sample]))
            visible = [o for o in collection.objects if not o.hide_render]
            assert len(visible) == 1 and not visible[0].hide_viewport
            mesh = visible[0].data
            assert len(mesh.polygons) == len(faces)
            np.testing.assert_allclose(positions(mesh.vertices), coords, atol=1e-6, rtol=0.)
            checked += 1
    assert len(collection.objects) == checked == scene['local_water_3d_frames']
    return checked


def verify(cache_path):
    with np.load(cache_path, allow_pickle=False) as archive:
        cache = {name: archive[name] for name in archive.files}
    scene = bpy.context.scene
    time = cache['time']
    impulses = cache['belly_impulse']
    contacts = np.flatnonzero((impulses > 1e-4).any(axis=1))
    first = time[contacts[0]] if len(contacts) else 5.2
    slow = (time[1:] >= first - .19) & (time[1:] <= first + .48)
    frames = np.r_[1, 1 + np.cumsum(np.where(slow, 3, 1))]
    assert scene.frame_end == frames[-1]

    water = next(o for o in scene.objects if o.name.startswith('Pond •'))
    ribbon = next(o for o in scene.objects if o.name.startswith('Ribbon •'))
    for modifier in ribbon.modifiers:
        modifier.show_viewport = False
    assert len(water.data.vertices) == len(cache['water_x']) * len(cache['water_y'])
    torso = scene.objects['Naiwa • vertical flotation']
    belly = scene.objects['Belly']
    count = cache['bunny_pos'].shape[1]
    roots = [scene.objects[f'Bunny {j + 1} • proxy center'] for j in range(count)]
    for mesh in {o.children[0].data for o in roots}:
        assert len(mesh.vertices) == 35947 and not boundary(mesh)
    textures = [im for im in bpy.data.images if im.filepath and im.source in {'FILE', 'TILED', 'SEQUENCE', 'MOVIE'}]
    assert textures and all(im.packed_files for im in textures)

    rest = positions(belly.data.shape_keys.key_blocks[0].data)
    oriented = np.c_[rest[:, 0], rest[:, 2] - 1.585, -rest[:, 1]]
    index, weights = transfer_map(oriented, cache['belly_rest'], cache['belly_faces'])
    rim = boundary(belly.data)
    weights[rim] = 0.
    part_checks = []
    body_delta = cache.get('body_node_delta')
    if body_delta is not None:
        anchors = weights_for(cache['belly_rest'][:, :2])
        skin_weights = weights_for(oriented[:, :2])
        for part in torso.children:
            if part.type != 'MESH' or part == belly:
                continue
            xyz = positions(part.data.vertices)
            chosen = np.linspace(0, len(xyz) - 1, min(len(xyz), 125)).astype(int)
            initial = xyz[chosen]
            blend = weights_for(np.c_[initial[:, 0], initial[:, 2] - 1.585])
            part_checks.append((part, chosen, initial, blend))

    errors = {name: 0. for name in ('water', 'ribbon', 'belly_skin', 'belly_seam', 'bunny_position',
                                     'torso_height', 'quaternion_chord', 'floating_parts')}

    def track(name, difference):
        errors[name] = max(errors[name], float(np.max(np.abs(difference), initial=0.)))

    active = np.flatnonzero((impulses > .1).any(axis=1))
    samples = np.unique(np.r_[0:len(time):13, active, len(time) - 1])
    for i in samples:
        scene.frame_set(int(frames[i]))
        graph = bpy.context.evaluated_depsgraph_get()
        surface = positions(water.evaluated_get(graph).data.vertices)
        track('water', surface[:, 2] - cache['water_z'][i].ravel())
        track('ribbon', positions(ribbon.evaluated_get(graph).data.vertices) - cache['ribbon_pos'][i])
        track('torso_height', torso.matrix_world.translation.z - cache['torso_z'][i])
        for j, root in enumerate(roots):
            track('bunny_position', np.array(root.matrix_world.translation) - cache['bunny_pos'][i, j])
            if 'bunny_quat' in cache:
                stored = np.array(root.matrix_world.to_quaternion())
                target = cache['bunny_quat'][i, j].astype(float)
                target /= np.linalg.norm(target)
                track('quaternion_chord', min(np.linalg.norm(stored - target), np.linalg.norm(stored + target)))

        local = cache['belly_delta'][i].astype(float, copy=True)
        if body_delta is not None:
            local[:, 2] -= anchors @ body_delta[i]
        motion = (local[index] * weights[:, :, None]).sum(axis=1)
        if body_delta is not None:
            motion[:, 2] += skin_weights @ body_delta[i]
            for part, chosen, initial, blend in part_checks:
                evaluated = part.evaluated_get(graph).data.vertices
                actual = np.array([tuple(evaluated[int(k)].co) for k in chosen])
                expected = initial.copy()
                expected[:, 1] -= blend @ body_delta[i]
                track('floating_parts', actual - expected)
        expected = rest + np.c_[motion[:, 0], -motion[:, 2], motion[:, 1]]
        actual = positions(belly.evaluated_get(graph).data.vertices)
        track('belly_skin', actual - expected)
        track('belly_seam', actual[rim] - expected[rim])

    assert errors['water'] < 2e-5 and errors['belly_seam'] < 1e-5, errors
    assert max(errors.values()) < 1.e-4, errors
    detail = detailed_water(scene, cache_path.parent / 'impact_water/manifest.json', time, frames)
    return {'simulation_samples': len(time), 'native_samples_checked': len(samples),
            'film_frames': int(frames[-1]), 'fps': scene.render.fps,
            'resolution': [scene.render.resolution_x, scene.render.resolution_y],
            'scene_water_vertices': len(water.data.vertices), 'embedded_3d_surfaces': detail,
            'embedded_images': sorted(im.name for im in textures), 'rabbit_count': count,
            'maximum_error': errors}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'results/scene.npz')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    result = json.dumps(verify(args.cache.resolve()), ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(result + '\n', encoding='utf8')
    print(result, flush=True)
