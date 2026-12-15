"""Measure stationary-background flicker and assemble decoded-frame visual evidence."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE=Path(__file__).resolve().parent
SIDE_PATCHES={
    "static_external_studio":(.91,.23,.965,.36),
    "static_rear_glass_high_above_water":(.73,.28,.79,.34),
    "moving_free_surface_near_west_of_character":(.12,.46,.19,.55),
}


WIDE_PATCHES={
    "static_external_studio":(.85,.24,.95,.37),
    "static_dry_glass":(.285,.225,.33,.248),
    "moving_free_surface_at_left_pane":(.25,.375,.31,.423),
}


def region_luma(image,region):
    w,h=image.size
    cropped=image.crop((int(w*region[0]),int(h*region[1]),int(w*region[2]),int(h*region[3])))
    return np.asarray(cropped,dtype=np.float32)@np.array([.2126,.7152,.0722],np.float32)


def measure():
    info=json.loads((HERE/"entry_render.json").read_text(encoding="utf8"))
    frames=HERE/".render_work"/info["frame_source"]
    results={}
    cut=info["wide_shot_start_frame"]
    for angle,patches,indices in (("side",SIDE_PATCHES,range(72,cut)),("wide",WIDE_PATCHES,range(cut,info["frames"]))):
        results[angle]={}
        for label,box in patches.items():
            means=[];per_pixel=[]
            previous=None
            for i in indices:
                with Image.open(frames/f"frame_{i:04d}.png") as im:
                    a=region_luma(im,box)
                if previous is not None:
                    means.append(float(abs(a.mean()-previous.mean())))
                    per_pixel.append(float(np.abs(a-previous).mean()))
                previous=a
            results[angle][label]=dict(normalized_roi_xyxy=box,paired_frames=len(means),
                greatest_patch_mean_luma_step=max(means),median_patch_mean_luma_step=float(np.median(means)),
                steps_above_12_display_levels=int(np.count_nonzero(np.asarray(means)>12.)),
                mean_abs_pixel_step=float(np.mean(per_pixel)))
    (HERE/"results/render_stability.json").write_text(json.dumps({
        "method":"Two stationary Cycles cameras at fixed exposure. Compare 72–113 and 114–143 separately, excluding the intentional cut. Rec.709-weighted display RGB levels 0-255.",
        "patches":results},indent=2),encoding="utf8")

    decoded=HERE/".render_work/decoded"
    picks=(0,18,28,33,46,64,136,143)
    board=Image.new("RGB",(1308,416),(24,30,32));draw=ImageDraw.Draw(board)
    for k,i in enumerate(picks):
        x=12+(k%4)*324; y=8+(k//4)*204
        with Image.open(decoded/f"frame_{i:04d}.png") as im:
            board.paste(im.resize((318,179),Image.Resampling.LANCZOS),(x,y))
        draw.text((x,y+181),f"{i/24:.2f} s",font=ImageFont.load_default(),fill=(238,241,240))
    board.save(HERE/"results/decoded-frames.jpg",quality=92)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    measure()
