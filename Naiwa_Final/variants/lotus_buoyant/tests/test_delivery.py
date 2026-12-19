"""Regression tests for the computed-event and delivery checks. No rendering required."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from measurements.immersion_timing import profile,illustration_times
from checks.check_showcase_pixels import motion_estimate,pixel_box
import produce
import prepare_trial
from rendering import showcase_camera
from rendering import trial_camera
from release_manifest import check_readback,check_late_readback,check_repeat
from checks.verify_physics import check_visibility,validate_immersion,liquid_checks

HERE=Path(__file__).resolve().parents[1]


def report(key):
    return json.loads((HERE/'results'/(key+'.json')).read_text(encoding='utf8'))


class ObservationTests(unittest.TestCase):
    def test_new_solve_is_independent_of_the_release(self):
        with self.assertRaisesRegex(ValueError,'new folder'):
            prepare_trial.prepare(HERE)
        with self.assertRaisesRegex(ValueError,'outside'):
            prepare_trial.prepare(HERE/'.work'/'inside')
        inputs={p.relative_to(HERE).as_posix() for p in prepare_trial.files() if p.is_relative_to(HERE)}
        self.assertIn('cache/scan_closed.npz',inputs)
        self.assertTrue({'cache/geometry/tank.json','cache/geometry/skin_sdf.npz',
                         'cache/geometry/skin_surface.npz','fluid/water_deep.py','fluid/entry_water.py',
                         'dynamics/body_deep.py','rendering/render_entry.py','rendering/render_entry_surface.py',
                         'rendering/render_entry_base.py'}.issubset(inputs))
        for path in prepare_trial.files():
            self.assertTrue(path.is_file(),path)
            if path.is_relative_to(HERE.parent):
                self.assertTrue(path.is_relative_to(HERE),path)
        self.assertIn('cache/lotus_elastic_basis.npz',inputs)
        self.assertTrue({'cache/contact.npz','cache/entry_restart.npz','cache/lotus.npz'}.isdisjoint(inputs))
        self.assertFalse(any(p.startswith(('results/','.work/','cache/water/','cache/entry_water/'))
                             or p.endswith('.mp4') for p in inputs))
        self.assertEqual(showcase_camera.camera_pose()[:2],trial_camera.camera_pose()[:2])
        self.assertLess(trial_camera.camera_pose()[2],showcase_camera.camera_pose()[2])
        self.assertNotEqual(trial_camera.camera_id(),showcase_camera.camera_id())

    def test_only_released_input_tables_select_historical_sources(self):
        from film.lotus_frame_inputs import archived_sources
        self.assertFalse(archived_sources(None))
        pub=HERE/'results/showcase_inputs/entry.json'
        self.assertIn('rendering/render_entry.py',archived_sources(pub))
        with tempfile.TemporaryDirectory() as tmp:
            changed=Path(tmp)/pub.parent.name/pub.name
            changed.parent.mkdir()
            changed.write_bytes(pub.read_bytes()+b' ')
            self.assertFalse(archived_sources(changed))

    def test_repeat_evidence_cannot_replace_the_movie_track(self):
        trials=report('rebuild_comparison')
        paired=report('stable_repeat')
        check_repeat(trials,paired)
        trials['stable']['track_sha256']=trials['release']['track_sha256']
        with self.assertRaisesRegex(ValueError,'Wrong simulation'):
            check_repeat(trials,paired)
        paired['runs'][1]['sha256']['cache/contact.npz']='0'*64
        with self.assertRaisesRegex(ValueError,'trials differ'):
            check_repeat(report('rebuild_comparison'),paired)

    def test_late_playback_cannot_skip_a_jolt(self):
        projection=report('showcase_motion')
        rows=[dict(first_frame=p['first_movie_frame'],display_s=p['start_s'],edges=2000,
                   estimate_px=.3,closest_integer_px=[0,0]) for p in projection['current']['measurements']]
        info=dict(late_native_scan_motion=dict(peak=rows[0],at_20_3125_s=rows[15],intervals=rows))
        check_late_readback(info,projection)
        rows[52]['estimate_px']=3.
        info['late_native_scan_motion']['peak']=rows[52]
        with self.assertRaisesRegex(ValueError,'late edge shift'):
            check_late_readback(info,projection)
        rows.pop()
        with self.assertRaisesRegex(ValueError,'Incomplete decoded'):
            check_late_readback(info,projection)

    def test_changed_surface_or_missed_triangle_is_rejected(self):
        data=report('rabbit_liquid_triangles')
        hashes=report('optical_hashes')['water']
        key=data['source_sha256']
        liquid_checks(data,'rabbit',key,hashes)
        bad=dict(hashes,**{'F0168.npz':'wrong'})
        with self.assertRaisesRegex(ValueError,'Incomplete or stale'):
            liquid_checks(data,'rabbit',key,bad)
        data['samples']['168']['depth_m']=.006001
        with self.assertRaisesRegex(ValueError,'depth limit'):
            liquid_checks(data,'rabbit',key,hashes)

    def test_one_late_ear_changes_the_classification(self):
        d=report('local_surface_rabbit1')
        validate_immersion(d,1,d['contact_sha256'])
        first=next(v for v in d['frames'] if v['vertices_exposed']==0)
        first['vertices_exposed']=1
        with self.assertRaisesRegex(ValueError,'Inconsistent water'):
            validate_immersion(d,1,d['contact_sha256'])

    def test_dive_and_illustration_are_distinct_from_gauge(self):
        surface=report('resurfacing')
        digest=surface['track_sha256']
        for event in surface['bunnies'][:4]:
            t=profile(HERE/'results',event,digest)
            phases=illustration_times(HERE/'results',event,digest)
            self.assertGreater(t['visible_return'],t['last_covered'])
            self.assertGreater(t['return_vertices_exposed'],0)
            self.assertLessEqual(t['visible_return'],round(phases['afloat']*24))
            self.assertLess(phases['fully_submerged'],phases['afloat'])
        with self.assertRaisesRegex(ValueError,'Stale water'):
            profile(HERE/'results',surface['bunnies'][0],'0'*64)

    def test_missing_pose_and_cropped_ear(self):
        d=report('showcase_sightlines')
        with np.load(HERE/'cache/contact.npz') as z:active=z['bunny_visible'][:-1]
        def check(log):
            check_visibility(log,d['camera_id'],*d['dimensions'],active)
        check(d)
        trial=copy.deepcopy(d)
        trial['frame_measurements']['1'].pop(4)
        with self.assertRaisesRegex(ValueError,'Missing sightline'):
            check(trial)
        d['frame_measurements']['5'][4]['box_px'][0]=-.5
        with self.assertRaisesRegex(ValueError,'Cropped'):
            check(d)

    def test_dropped_or_repeated_frame(self):
        observations=[dict(index=i,luma=.5,mean_absolute_change=.03) for i in range(468)]
        info=dict(full_pass=True,decoded_here=468,frames=468,sha256='movie',dimensions=[64,64],fps='96/5',
                  observations=observations,identical_neighbors=[],worst_absolute_change=.03,still_indices=[])
        movie=dict(sha256='movie',width=64,height=64,display_fps='96/5')
        check_readback(info,movie)
        observations[390]['mean_absolute_change']=0.
        with self.assertRaisesRegex(ValueError,'duplicated'):
            check_readback(info,movie)
        observations.pop(390)
        with self.assertRaisesRegex(ValueError,'decoding'):
            check_readback(info,movie)

    def test_jitter_detector_responds_to_shifted_pixels(self):
        motion={'box_before_xyxy_px':[60.,60.,145.,150.],'maximum_px':.1}
        x0,y0,x1,y1=pixel_box(motion)
        a=np.random.default_rng(2026).integers(0,256,(y1-y0,x1-x0,3),dtype=np.uint8)
        self.assertTrue(motion_estimate(a,a,motion,search=3)['passed'])
        displaced=np.roll(a,2,axis=1)
        test=motion_estimate(a,displaced,motion,search=3)
        self.assertFalse(test['passed'])
        self.assertEqual(test['integer_match_xy_px'],[2,0])

    def test_reject_partial_optical_copy(self):
        temp=HERE/'.work'
        temp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp) as test, patch.object(produce,'HERE',Path(test)):
            self.assertFalse(produce.optical_cache_available())
            water=Path(test)/'cache/water'
            water.mkdir(parents=True)
            (water/'F0000.npz').touch()
            with self.assertRaisesRegex(ValueError,'Incomplete mesh'):
                produce.optical_cache_available()


if __name__=='__main__':unittest.main()
