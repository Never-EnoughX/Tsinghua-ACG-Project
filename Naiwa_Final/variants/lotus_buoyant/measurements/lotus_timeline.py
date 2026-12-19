"""Express measured events on both the physical clock and fixed-camera playback clock."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import numpy as np
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS, PLAYBACK_SPEED
from measurements.rolloff_events import digest
from measurements.immersion_timing import profile

HERE=Path(__file__).resolve().parents[1]


def build():
    cache=HERE/'cache'
    result_dir=HERE/'results'
    sha=digest(cache/'contact.npz')
    with np.load(cache/'entry_water/body_coupled.npz') as entry,np.load(cache/'contact.npz') as track:
        entry_s=float(entry['time'][-1])
        rabbit_s=float(track['time'][-1])
        pair=track['pair_contact_log']
        mass=track['bunny_mass']
    def report(name,key):
        data=json.loads((result_dir/name).read_text(encoding='utf8'))
        if data[key]!=sha:raise ValueError(f'{name} does not correspond to the current solve')
        return data
    def event_time(value):
        if value is None:return None
        local=float(value);physical=entry_s+local
        return dict(rabbit_physics_s=local,global_physics_s=physical,playback_s=physical/float(PLAYBACK_SPEED),
                    nearest_source_frame_zero_based=min(round(physical*PHYSICAL_FPS),round((entry_s+rabbit_s)*PHYSICAL_FPS)-1))
    contact=report('lotus_contact_events.json','contact_archive_sha256')
    water=report('resurfacing.json','track_sha256')
    rolls=report('rolloff_events.json','contact_sha256')['rolls']
    actors=[]
    for e in contact['events']:
        j=e['id']
        measured=next(r for r in water['bunnies'] if r['bunny']==j)
        actor={'bunny':j}
        for name,key in [('release','release_from_rest_s'),('touch_leaf','first_leaf_contact'),
                         ('leave_leaf','last_leaf_contact'),('touch_belly','first_belly_contact')]:
            actor[name]=event_time(e[key])
        actor['whole_scan_below_neighbouring_gauge_level']=event_time(measured.get('submerged_t_s'))
        actor['gauge_surface_return']=event_time(measured.get('afloat_from_t_s'))
        actor['sustained_surface_return']=None
        if measured['passed']:
            surfaces=profile(result_dir,measured,sha)
            for label,field in [('fully_submerged','first_covered'),('deepest_full_immersion','deepest'),
                                ('first_reemergence','first_exposed'),('sustained_surface_return','visible_return')]:
                actor[label]=event_time(surfaces[field]/PHYSICAL_FPS)
        selected=next((r for r in rolls if r['bunny']==j),None)
        if selected:
            actor['roll_kind']=selected['kind'];actor['partner']=selected['partner']
            actor['roll_onset']=event_time(selected['onset']);actor['open_water_entry']=event_time(selected['water_entry'])
        actors.append(actor)
    hits=[dict(moment=event_time(row[0]),a=int(row[1])+1,b=int(row[2])+1,normal_impulse_Ns=float(row[3]))
          for row in pair if row[3]>max(2.,mass[int(row[1])]*.1)]
    combined=entry_s+rabbit_s
    result=dict(contact_sha256=sha,leaf_sha256=digest(cache/'lotus.npz'),
                physical_sample_hz=PHYSICAL_FPS,display_fps=str(DISPLAY_FPS),playback_speed=str(PLAYBACK_SPEED),
                entry_physics_s=entry_s,rabbit_physics_s=rabbit_s,total_physics_s=combined,
                playback_duration_s=combined/float(PLAYBACK_SPEED),picture_count=round(combined*PHYSICAL_FPS),
                frame_numbering='Zero-based source index; Blender timeline numbers start at one.',
                bunnies=actors,pair_impacts=hits)
    (result_dir/'lotus_timeline.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    result=build()
    print(f"{result['picture_count']} consecutive frames, {result['total_physics_s']} simulated seconds, {result['playback_duration_s']} playback seconds.")
