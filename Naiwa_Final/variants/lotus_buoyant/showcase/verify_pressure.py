"""Validate the pressure-coupled release without a GPU or the full mesh archive."""
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
import tempfile

from run import HERE, PRESSURE_FILES, digest, prepare

DATA = HERE / 'pressure_results'
CACHE = DATA / 'cache'
RESULTS = DATA / 'results'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_physics(work, tmp):
    from checks.check_drop_sequence import check as check_drops
    from checks.check_frog_pressure import check as check_frog
    from checks.check_pressure_exchange import check as check_exchange
    from checks.check_resurfacing import run as resurfacing

    frog = check_frog(CACHE)
    archived = read(DATA / 'frog_pressure.json')
    for stage in ('entry', 'online'):
        require(frog[stage]['sha256'] == archived[stage]['sha256'], stage + ' pressure history')
    with redirect_stdout(StringIO()):
        check_exchange(CACHE / 'pressure_exchange.npz', tmp / 'pressure.json')
        check_drops(CACHE, tmp / 'drops.json')
    drops = read(tmp / 'drops.json')
    require(drops['source_sha256'] == read(DATA / 'drop_sequence.json')['source_sha256'], 'Drop sequence')
    print('Verified both pressure histories and five belly contacts at playback seconds',
          [round(r['first_belly_display_s'], 3) for r in drops['shots']])
    actual = resurfacing(CACHE / 'contact.npz', CACHE / 'water/water_gauges.npz',
                         work / 'cache/scan_closed.npz', [1, 2, 3, 4, 5])
    saved = read(DATA / 'resurfacing.json')
    for key in ('passed', 'required_bunnies', 'track_sha256', 'gauges_sha256', 'scan_sha256'):
        require(actual[key] == saved[key], 'Resurfacing ' + key)
    def outcomes(report):
        return {row['bunny']: row['passed'] for row in report['bunnies']}
    statuses = outcomes(actual)
    require(statuses == outcomes(saved), 'Per-rabbit surfacing outcomes differ')
    print('Fully submerged and resurfaced by rabbit ID:', statuses, 'All-five criterion:', actual['passed'])


def verify_film():
    from checks.verify_detail import check_stream
    from film.lotus_frame_inputs import common_digest, frame_digest
    from rendering.showcase_camera import WIDTH, HEIGHT, SAMPLES, camera_id, camera_pose

    video = read(RESULTS / 'showcase_playback.json')
    proof = read(RESULTS / 'full-stream-check.json')
    movie = DATA / 'Naiwa_Lotus_Buoyant_Showcase.mp4'
    require(digest(movie) == video['sha256'] == proof['sha256'], 'MP4 hash')
    require(check_stream(movie, (WIDTH, HEIGHT)) == video['mp4_clock'] == proof['mp4_clock'], 'H.264 clock')
    require((video['width'], video['height'], video['samples']) == (WIDTH, HEIGHT, SAMPLES)
            and (video['physical_fps'], video['display_fps'], video['display_seconds']) == (24, '96/5', 24.375),
            'Render settings or playback speed')
    scores = video['psnr_db_by_frame']
    require(video['decoded_frames'] == video['frames'] == len(scores) == proof['frames'] == 468
            and all(math.isfinite(score) and score >= 26 for score in scores)
            and min(scores) == video['minimum_psnr_db'] == proof['minimum_decoded_psnr_db'], 'Decoded frames')
    framing = read(RESULTS / 'showcase_framing.json')
    eye, focus, lens = camera_pose()
    require(camera_id() == framing['camera_id'] == proof['camera_id'] and
            video['camera'] == framing['pose'] == [list(eye), list(focus), lens], 'Camera')
    freeze = read(RESULTS / 'lotus_freeze.json')
    for name, key in [('contact.npz', 'contact'), ('lotus.npz', 'leaf'), ('pressure_exchange.npz', 'exchange'),
                      ('water/solver.json', 'solver'), ('entry_water/manifest.json', 'entry_manifest'),
                      ('water/manifest.json', 'water_manifest')]:
        require(digest(CACHE / name) == freeze[key + '_sha256'], name)
    require(video['contact_sha256'] == freeze['contact_sha256'], 'Encoded trajectory')
    for name, expected in read(CACHE / 'entry_water/lotus_ready.json').items():
        require(digest(CACHE / 'entry_water' / name) == expected, 'Entry ' + name)
    clearance = read(RESULTS / 'entry_clearance.json')
    require(clearance['passed'] and clearance['states'] == 193 and
            clearance['rate_hz'] == 192 and not clearance['intersections'], 'Leaf clearance during entry')
    for name, expected in clearance['source_sha256'].items():
        require(digest(CACHE / 'entry_water' / name) == expected, 'Clearance ' + name)
    file = RESULTS / 'optical_hashes.json'
    require(digest(file) == freeze['optical_hashes_sha256'], 'Water hashes')
    hashes = read(file)
    require(hashes['entry_water']['F0144.npz'] == hashes['water']['F0000.npz'], 'Six-second seam')
    for section, folder, count in [('entry', 'entry_water', 144), ('rabbit', 'water', 324)]:
        water = CACHE / folder
        track = water / 'body_coupled.npz' if section == 'entry' else CACHE / 'contact.npz'
        leaf = (water if section == 'entry' else CACHE) / 'lotus.npz'
        require(digest(water / 'manifest.json') == video[folder + '_manifest_sha256'], folder)
        require(framing['source_sha256'][section] ==
                dict(track=digest(track), leaf=digest(leaf), optical_manifest=digest(water / 'manifest.json')),
                section + ' framing inputs')
        liquid = read(RESULTS / (section + '_liquid_triangles.json'))
        require(liquid['source_sha256'] == digest(track) and liquid['frame_sha256'] == hashes[folder]
                and liquid['maximum_depth_m'] <= liquid['limit_m'] <= .006, section + ' liquid geometry')
        plant = read(RESULTS / ('entry_character_plant.json' if section == 'entry' else 'character_plant.json'))
        require(plant['passed'] and plant['track_sha256'] == digest(track)
                and plant['plant_sha256'] == digest(leaf), section + ' plant geometry')
        inputs = RESULTS / 'showcase_inputs' / (section + '.json')
        require(digest(inputs) == video['input_manifests_sha256'][section] ==
                proof['input_manifests_sha256'][section], section + ' rendering log')
        rows = read(inputs)
        require(len(rows) == count == video[section + '_frames'], section + ' count')
        scenes = {post: common_digest(section, camera_id(), WIDTH, SAMPLES, water, track, leaf, post)
                  for post in ('OPENIMAGEDENOISE_GPU', 'OPENIMAGEDENOISE_CPU')}
        for i in range(count):
            name = f'frame_{i:04d}.png'
            row = rows[name]
            mesh = f'F{i:04d}.npz'
            h = hashes[folder][mesh]
            require(row['renderer'] == 'Cycles' and row['samples'] == SAMPLES and row['cast_shadow']
                    and row['frame'] == i and row['water'] == mesh and row['water_sha256'] == h
                    and row['digest'] == frame_digest(scenes[row['denoiser']], h, i), section + '/' + name)
    for still in (DATA / 'stills').glob('*/*.png'):
        rows = read(RESULTS / 'showcase_inputs' / (still.parent.name + '.json'))
        require(digest(still) == rows[still.name]['png_sha256'], still.name)
    print('Verified 468 Cycles inputs, H.264 stream and recorded decode checks.',
          video['display_seconds'], 'seconds. Minimum PSNR', min(scores), 'dB.')


def verify():
    manifest = read(DATA / 'files.json')
    for name in (*PRESSURE_FILES, 'run.py', 'pressure_results/Naiwa_Lotus_Buoyant_Showcase.mp4'):
        require(name in manifest, name)
    for name, expected in manifest.items():
        require(digest(HERE / name) == expected, name)
    for name in ('leaf_sequence', 'showcase_framing', 'bunny_pairs', 'whole_frog_contacts',
                 'leaf_triangles', 'entry_liquid_triangles', 'rabbit_liquid_triangles'):
        require(read(RESULTS / (name + '.json'))['passed'], name)
    require(read(DATA / 'bunny_glass.json')['passed'], 'Glass contact')
    with tempfile.TemporaryDirectory() as tmp:
        work = prepare(Path(tmp) / 'production')
        # Use the assembled solver and trial camera, not the historical four-view package.
        sys.path.insert(0, str(work))
        verify_physics(work, Path(tmp))
        verify_film()


if __name__ == '__main__':
    verify()
