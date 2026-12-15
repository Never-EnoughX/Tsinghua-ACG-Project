"""Validate selected decoded master frames against their Cycles source images."""
import json
from pathlib import Path
import bpy
import numpy as np

root=Path(__file__).resolve().parent
metadata=json.loads((root/"entry_render.json").read_text(encoding="utf8"))
frames=root/".render_work"/metadata["frame_source"]
file=root/metadata["file"]
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.view_settings.view_transform="Standard"
s.view_settings.look="None"
s.render.dither_intensity=0.
s.render.resolution_x=metadata["width"]
s.render.resolution_y=metadata["height"]
s.render.resolution_percentage=100
s.render.fps=metadata["fps"]
s.render.use_sequencer=True
s.render.image_settings.media_type="IMAGE"
s.render.image_settings.file_format="PNG"
s.render.image_settings.color_mode="RGB"
s.render.image_settings.compression=2
clip=s.sequence_editor_create().strips.new_movie("Check",str(file),channel=1,frame_start=1)
if clip.frame_duration!=metadata["frames"] or abs(clip.fps-s.render.fps)>.0001:
    raise ValueError("Encoded timeline differs from calculation")

def pixel_sample(p):
    im=bpy.data.images.load(str(p),check_existing=False)
    v=np.empty(len(im.pixels),np.float32)
    im.pixels.foreach_get(v)
    w,h=im.size
    if (w,h)!=(metadata["width"],metadata["height"]):
        raise ValueError("Unexpected decoded frame dimensions")
    v=np.clip(v.reshape(h,w,4)[::5,::5,:3],0.,1.)
    bpy.data.images.remove(im)
    return np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)

checks={}
decoded=root/".render_work/decoded"
decoded.mkdir(parents=True,exist_ok=True)
for frame in (0,18,28,33,46,64,92,113,114,136,metadata["frames"]-1):
    s.frame_set(frame+1)
    original=frames/f"frame_{frame:04d}.png"
    test=decoded/f"frame_{frame:04d}.png"
    s.render.filepath=str(test)
    bpy.ops.render.render(write_still=True)
    orig_rgb,dec_rgb=pixel_sample(original),pixel_sample(test)
    mse=float(np.mean((orig_rgb-dec_rgb)**2))
    checks[frame]={"psnr_db":round(float(-10*np.log10(max(mse,1e-12))),3),
                   "mean_abs_error_8bit":round(float(np.abs(orig_rgb-dec_rgb).mean()*255),3)}
    if checks[frame]["psnr_db"]<27 or float(dec_rgb.std())<.04:
        raise ValueError(f"Decoded image differs strongly at {frame}: {checks[frame]}")
record={"file":file.name,"frames":clip.frame_duration,"fps":clip.fps,"checks":checks,"passed":True}
(root/(file.stem+"_playback_check.json")).write_text(json.dumps(record,indent=2),encoding="utf8")
print("PLAYBACK VERIFIED",json.dumps(record))
