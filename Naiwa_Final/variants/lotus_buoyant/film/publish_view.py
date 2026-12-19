"""Record a local or returned Cycles sequence and validate its entire decoded film."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import importlib
import json
import shutil

from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS, PHYSICAL_FPS

HERE=Path(__file__).resolve().parents[1]
RESULTS=HERE/'results'


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def fixed_receipt():
    manifests=RESULTS/'fixed_side_inputs'
    movie=HERE/'Naiwa_Lotus_Buoyant_FixedSide.mp4'
    report=RESULTS/'fixed_side_playback.json'
    proof=read(report)
    stills=RESULTS/'fixed_side_stills'
    files=[movie,report,stills/'times.json',manifests/'entry.json',manifests/'rabbit.json']
    for event in proof['events']:
        photo=stills/event['file']
        if photo.parent!=stills or sha(photo)!=event['png_sha256']:
            raise ValueError('Bad event photograph or path')
        files.append(photo)
    if sha(movie)!=proof['sha256']:
        raise ValueError('Changed movie after encoding')
    receipt=dict(physical_fps=PHYSICAL_FPS,display_fps=str(DISPLAY_FPS),frames=468,
                 contact_sha256=sha(HERE/'cache/contact.npz'),
                 optical_manifest_sha256=sha(HERE/'cache/water/manifest.json'),
                 minimum_decode_psnr_db=min(proof['psnr_db_by_frame']),
                 files_sha256={f.relative_to(HERE).as_posix():sha(f) for f in files})
    (manifests/'return_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


def side_sheets():
    from PIL import Image,ImageDraw,ImageFont
    folder=RESULTS/'fixed_side_stills'
    events=read(folder/'times.json')
    table={(e['bunny'],e['event']):e for e in events}
    for j in (1,2,3,4):
        sheet=Image.new('RGB',(3*640+12,400),'#f6f8f7')
        draw=ImageDraw.Draw(sheet)
        for i,(event,caption) in enumerate([('below_nearby_gauges','Near waterline'),
                                            ('fully_submerged','Fully submerged'),
                                            ('afloat','Floating again')]):
            e=table[j,event]
            photo=folder/e['file']
            if e['png_sha256']!=sha(photo):raise ValueError(f'Changed source {photo}')
            with Image.open(photo) as image:
                image=image.convert('RGB').resize((640,360),Image.Resampling.LANCZOS)
                sheet.paste(image,(i*646,0))
            draw.text((i*646+12,369),f"Rabbit {j}     {caption}     {e['sample_display_s']:.2f} s",
                      fill='#142f36',font=ImageFont.load_default(size=18))
        sheet.save(folder/f'Rabbit_{j:02d}_Water_Sequence.jpg',quality=97,subsampling=0)


def finish(view,work,received,expected_sha):
    manifests=RESULTS/(view+'_inputs')
    if not received:
        manifests.mkdir(exist_ok=True,parents=True)
        for name in ('entry','rabbit'):
            source=work/name/'lotus-render.json'
            shutil.copyfile(source,manifests/(name+'.json'))
        if view=='fixed_side':fixed_receipt()
    if view=='showcase':
        from checks.check_showcase_pixels import run as pixels
        from checks.check_projected_motion import run as projected
        folder=RESULTS/'showcase_stills'
        if not received:
            folder.mkdir(exist_ok=True,parents=True)
            for section,ids in [('entry',[0,34,54]),('rabbit',[35,178,198,199,225,246,247,323])]:
                for i in ids:
                    shutil.copyfile(work/section/f'frame_{i:04d}.png',folder/f'{section.title()}_{i:04d}.png')
        motion=RESULTS/'showcase_motion.json'
        if not motion.exists() or read(motion)['current']['contact_sha256']!=sha(HERE/'cache/contact.npz'):
            projected(HERE,None,motion)
        pixels(folder,manifests/'rabbit.json',RESULTS/'showcase_pixels.json')
    if view=='detail':
        from film.make_detail_stills import make,FRAMES
        paths=[work/'rabbit'/f'frame_{i:04d}.png' for i,_ in FRAMES]
        make(paths,read(manifests/'rabbit.json'),RESULTS/'detail_stills/Detail_Contact.jpg')
    if view=='fixed_side':
        side_sheets()
    checker=importlib.import_module('checks.verify_fixed_movie' if view=='fixed_side' else 'checks.verify_'+view)
    data=checker.verify(HERE,expected_sha)
    print(json.dumps(data,indent=2))
    return data


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('camera',choices=['showcase','detail','overhead','fixed_side'])
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--returned',action='store_true',help='Use the transferred input manifests without rewriting them')
    cli.add_argument('--movie-sha256')
    a=cli.parse_args()
    finish(a.camera,a.work,a.returned,a.movie_sha256)
