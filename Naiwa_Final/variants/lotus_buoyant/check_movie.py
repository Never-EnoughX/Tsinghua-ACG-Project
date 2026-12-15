"""Read back both movie sections, including each first contact, and compare Cycles frames."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np


HERE=Path(__file__).resolve().parent
ENTRY=HERE.parent/"tank_entry_v3"
sys.path.insert(0,str(HERE))
from assemble_film import entry_frames


def rgb(path):
    im=bpy.data.images.load(str(path),check_existing=False)
    w,h=im.size
    values=np.empty(w*h*4,np.float32)
    im.pixels.foreach_get(values)
    sample=np.clip(values.reshape(h,w,4)[::4,::4,:3],0.,1.)
    bpy.data.images.remove(im)
    return np.where(sample<=.0031308,12.92*sample,1.055*sample**(1/2.4)-.055)


def check():
    m=json.loads((HERE/"film.json").read_text(encoding="utf8"))
    timeline=json.loads((HERE/"results/lotus_timeline.json").read_text(encoding="utf8"))
    events=timeline["bunnies"]
    if len(events)!=5:
        raise ValueError("Expected five distinct bunny contact events")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.view_settings.view_transform="Standard"
    s.view_settings.look="None"
    s.render.dither_intensity=0.
    s.render.resolution_x=m["width"];s.render.resolution_y=m["height"]
    s.render.resolution_percentage=100;s.render.fps=m["fps"]
    s.render.use_sequencer=True
    s.render.image_settings.media_type="IMAGE"
    s.render.image_settings.file_format="PNG"
    clip=s.sequence_editor_create().strips.new_movie("Encoded complete film",str(HERE/m["file"]),channel=1,frame_start=1)
    if clip.frame_duration!=m["frames"] or abs(clip.fps-m["fps"])>.0001:
        raise ValueError("Unexpected encoded frame count or fps")
    end=m["entry_frames"]
    frames={0,28,end-1,end,m["frames"]-1}
    for event in events:
        for key in ("spawn_s","leaf_touch_s","leaf_liftoff_s","belly_touch_s","substantial_immersion_s"):
            t=event[key]
            if t is not None:
                frames.add(min(m["frames"]-1,round(t*m["fps"])))
    for event in timeline["pair_impacts"]:
        frames.add(min(m["frames"]-1,round(event["time_s"]*m["fps"])))
    folder=HERE/".render_work/decoded";folder.mkdir(parents=True,exist_ok=True)
    checks={}
    for idx in sorted(frames):
        s.frame_set(idx+1)
        dest=folder/f"frame_{idx:04d}.png"
        s.render.filepath=str(dest)
        bpy.ops.render.render(write_still=True)
        decoded=rgb(dest)
        if np.std(decoded)<.032:
            raise ValueError(f"Blank decoded frame {idx}")
        source=(HERE/".render_work/film"/f"frame_{idx-end:04d}.png" if idx>=end else
                entry_frames()/f"frame_{idx:04d}.png")
        error=None
        if source.is_file():
            diff=decoded-rgb(source)
            error=float(-10*np.log10(max(1e-12,np.mean(diff**2))))
            if error<26:
                raise ValueError(f"Encoded frame differs materially from its render: {idx}, {error}")
        checks[idx]=None if error is None else round(error,3)
    film_sha=hashlib.sha256((HERE/m["file"]).read_bytes()).hexdigest()
    if film_sha!=m["sha256"]:
        raise ValueError("Encoded film changed during playback verification")
    out=dict(passed=True,encoded=m["file"],sha256=film_sha,frames=m["frames"],fps=m["fps"],decoded_frames=len(checks),
             psnr_db_by_frame=checks,seconds=m["seconds"])
    (HERE/"results/playback.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    check()
