"""Validate the published H100 film, physical states and Cycles frame records."""
import json
import tempfile
from pathlib import Path
from run import HERE, digest, prepare, published_path
from film.encode_fixed_side import media_clock
from checks.check_pressure_exchange import check as pressure
from checks.check_resurfacing import run as resurfacing
from checks.check_drop_sequence import check as drops

def require(ok, label):
    if not ok:
        raise ValueError(label)

def verify():
    cache=HERE/'cache'
    results=HERE/'results'
    def read(name):
        return json.loads((results/(name+'.json')).read_text(encoding='utf8'))
    for name,h in json.loads((HERE/'files.json').read_text()).items():
        require(digest(published_path(name))==h,name)
    video=read('showcase_playback')
    state=read('lotus_freeze')
    movie=HERE/video['file']
    require(digest(movie)==video['sha256'] and media_clock(movie,468)==video['mp4_clock'],'MP4 or timebase')
    require(video['frames']==video['decoded_frames']==len(video['psnr_db_by_frame'])==468,'Decode count')
    require(digest(cache/'contact.npz')==video['contact_sha256']==state['contact_sha256'],'Motion record')
    require(digest(cache/'lotus.npz')==state['leaf_sha256'],'Leaf')
    require(digest(cache/'pressure_exchange.npz')==state['exchange_sha256'],'Pressure')
    optical=read('optical_hashes')
    for section,folder,count in [('entry','entry_water',144),('rabbit','water',324)]:
        require(digest(cache/folder/'manifest.json')==video[folder+'_manifest_sha256'],folder)
        images=read('showcase_inputs/'+section)
        require(len(images)==count,section)
        for i in range(count):
            row=images[f'frame_{i:04d}.png']
            require(row['frame']==i and row['renderer']=='Cycles' and row['samples']==128 and
                    row['water_sha256']==optical[folder][f'F{i:04d}.npz'],f'{section}/{i}')
    for name in ('leaf_sequence','showcase_framing','bunny_pairs','bunny_glass','whole_frog_contacts',
                 'leaf_triangles','entry_liquid_triangles','rabbit_liquid_triangles','resurfacing','drop_sequence'):
        require(read(name)['passed'],name)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        work=prepare(tmp/'production',published=True)
        pressure(cache/'pressure_exchange.npz',tmp/'pressure.json')
        drops(cache,tmp/'drops.json')
        floating=resurfacing(cache/'contact.npz',cache/'water/water_gauges.npz',
                            work/'cache/scan_closed.npz',[1,2,3,4,5])
        require(floating['passed'],'Five resurfacing checks')
    print('Verified 468 frames, 5 rabbits,',video['display_seconds'],'seconds')

if __name__=='__main__':
    verify()
