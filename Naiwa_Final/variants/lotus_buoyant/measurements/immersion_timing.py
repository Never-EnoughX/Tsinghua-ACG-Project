"""Distinguish a gauge crossing, full immersion and visible resurfacing."""
import json

from film.playback_timing import PHYSICAL_FPS


def profile(folder,record,expected_hash):
    bunny=record['bunny']
    source=folder/f'local_surface_rabbit{bunny}.json'
    scan=json.loads(source.read_text(encoding='utf8'))
    if scan['rabbit']!=bunny or scan['contact_sha256']!=expected_hash or not record['passed']:
        raise ValueError(f'Stale water surface evidence for bunny {bunny}')
    rows=scan['frames']
    submerged=[r for r in rows if r['vertices_exposed']==0]
    if not submerged or any(r['maximum_scan_height_above_connected_water_m']>0 for r in submerged):
        raise ValueError(f'Missing a whole-model immersion for bunny {bunny}')
    first=submerged[0]['frame']
    last=submerged[-1]['frame']
    deepest=min(submerged,key=lambda s:s['maximum_scan_height_above_connected_water_m'])
    exposed=[r for r in rows if r['frame']>last and r['vertices_exposed']>0]
    afloat=round(record['afloat_from_t_s']*PHYSICAL_FPS)
    supported=[r for r in exposed if r['frame']>=afloat]
    if not supported:raise ValueError(f'No visible return for bunny {bunny}')
    # The illustration should show a visible part of the scan, even when
    # a single ear tip crossed the interface several samples earlier.
    clearly=[r for r in supported if r['vertices_exposed']>=.1*scan['checked_vertices_per_frame']]
    illustration=clearly[0] if clearly else max(supported,key=lambda s:s['vertices_exposed'])
    return dict(first_covered=first,last_covered=last,deepest=deepest['frame'],
                first_exposed=exposed[0]['frame'],visible_return=supported[0]['frame'],
                return_still=illustration['frame'],return_vertices_exposed=illustration['vertices_exposed'])


def illustration_times(folder,event,digest):
    scan=profile(folder,event,digest)
    return dict(below_nearby_gauges=float(event['submerged_t_s']),
                lowest_center=float(event['lowest_com_t_s']),
                fully_submerged=scan['deepest']/PHYSICAL_FPS,
                afloat=scan['return_still']/PHYSICAL_FPS)
