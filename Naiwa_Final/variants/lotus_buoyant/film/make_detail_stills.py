"""Crop three verified Cycles frames at exactly one source pixel per displayed pixel."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json

from PIL import Image, ImageDraw, ImageFont
from rendering.detail_camera import PRODUCTION_POSE, camera_id, pose_name
from film.lotus_frame_inputs import sha
from film.playback_timing import DISPLAY_FPS
from rendering.render_detail import CANONICAL, correct_image, inputs

HERE = Path(__file__).resolve().parents[1]
SIZE = (512, 420)
FRAMES = ((35, (612, 300)), (199, (727, 215)), (250, (172, 580)))


def make(paths, rows, destination):
    if pose_name() != PRODUCTION_POSE:
        raise ValueError("Use the detail film's chosen production camera.")
    expected = inputs("rabbit")
    sheet = Image.new("RGB", (3*SIZE[0]+2*4, SIZE[1]+42), (247, 247, 246))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=21)
    records = []
    for j,((index,(left,top)),image_path) in enumerate(zip(FRAMES, paths, strict=True)):
        name = f"frame_{index:04d}.png"
        if not correct_image(image_path,rows.get(name,{}),index,expected):
            raise ValueError(f"{image_path} differs from the production camera or its signed pixels.")
        box = (left,top,left+SIZE[0],top+SIZE[1])
        with Image.open(image_path) as source:
            crop = source.convert("RGB").crop(box)
        x = j*(SIZE[0]+4)
        sheet.paste(crop, (x,0))
        seconds = (144+index)/DISPLAY_FPS
        label = f"00:{float(seconds):05.2f}"
        draw.text((x+SIZE[0]/2,SIZE[1]+20),label,font=font,anchor="mm",fill=(33,42,42))
        records.append(dict(section="rabbit",frame=index,display_seconds=float(seconds),timestamp=label,
                            source_png_sha256=sha(image_path),source_digest=rows[name]["digest"],
                            source_box_ltrb=box,pasted_at_xy=[x,0],
                            uncompressed_crop_rgb_sha256=hashlib.sha256(crop.tobytes()).hexdigest()))
    destination.parent.mkdir(parents=True,exist_ok=True)
    sheet.save(destination,quality=100,subsampling=0,optimize=True)
    receipt=dict(camera_id=camera_id(),crop_scale=1.0,sheet_jpg_sha256=sha(destination),frames=records)
    destination.with_suffix(".json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    return receipt


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images",type=Path,nargs=3,metavar=("FIRST","COLLISION","WATER"))
    cli.add_argument("--manifests",nargs="+",type=Path,default=[CANONICAL/"rabbit/lotus-render.json"])
    args=cli.parse_args()
    rows={}
    for path in args.manifests:
        for name,row in json.loads(path.read_text()).items():
            if name in rows and row!=rows[name]:
                raise ValueError(f"Conflicting source manifests for {name}")
            rows[name]=row
    paths=args.images or [CANONICAL/"rabbit"/f"frame_{i:04d}.png" for i,_ in FRAMES]
    print(json.dumps(make(paths,rows,HERE/"results/detail_stills/Detail_Contact.jpg"),indent=2))
