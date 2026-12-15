"""Verify each liquid cache and camera, then encode the two-shot six-second edit in Blender."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import render_entry as render
from entry_camera import local_skin, project, rotate, verify_framing
from tank_bounds import BOTTOM, BOTTOM_GLASS_THICKNESS, GALLERY_FLOOR, GLASS_THICKNESS, HALF_X, HALF_Y, RIM_HEIGHT


CUT=114
HEIGHT,WIDTH,SAMPLES=720,1280,40
WORK=HERE/".render_work"
CACHE=HERE/"cache/water_low"
VIEWS={"film":"release-low","vessel":"release-low-wide"}


def stamp(angle):
    h=hashlib.sha256()
    for p in (Path(render.__file__),HERE/"entry_camera.py",HERE/"tank_bounds.py",
              render.old_path,Path(render.base.__file__),CACHE/"body_coupled.npz",CACHE/"water_gauges.npz"):
        h.update(p.read_bytes())
    h.update(str((WIDTH,SAMPLES,angle,False)).encode())
    return h


def add_source(src,dest):
    new=dest.with_suffix(".incoming")
    if new.exists():
        new.unlink()
    try:
        os.link(src,new)
    except OSError:
        shutil.copyfile(src,new)
    new.replace(dest)


def verify_camera(data):
    p=data["position"]; q=data["quaternion"]; t=data["time"]
    side=verify_framing(t[:CUT],p[:CUT],q[:CUT],p[0,2],render.initial_wet_time(data))
    vertices=local_skin()
    # Same calibrated camera as the independently rendered wide vessel proof.
    eye=np.array([11.30,2.45,1.60]); target=np.array([0.,-.24,-1.045]); lens=37.
    h=GLASS_THICKNESS
    corners=np.array([(x,y,z) for x in (-HALF_X-h,HALF_X+h) for y in (-HALF_Y-h,HALF_Y+h)
                      for z in (GALLERY_FLOOR,RIM_HEIGHT)])
    uv=project(corners,eye,target,lens)
    wide=[project(vertices@rotate(rot).T+at,eye,target,lens) for rot,at in zip(q[CUT:],p[CUT:])]
    lo=np.min([w.min(axis=0) for w in wide],axis=0); hi=np.max([w.max(axis=0) for w in wide],axis=0)
    if (min(side["projected_image_uv_min"])<.01 or max(side["projected_image_uv_max"])>.99
            or side["min_actor_sightline_below_glass_top_after_entry"]<.08
            or uv.min()<.015 or uv.max()>.985 or lo.min()<.015 or hi.max()>.985):
        raise ValueError("The final shot sequence clips a required subject or tank corner")
    return {"side":side,"wide":{"full_tank_and_feet_image_uv_min":uv.min(0).tolist(),
            "full_tank_and_feet_image_uv_max":uv.max(0).tolist(),"actor_image_uv_min":lo.tolist(),
            "actor_image_uv_max":hi.tolist()},"wide_shot_start_seconds":CUT/24}


def run():
    m=json.loads((CACHE/"manifest.json").read_text(encoding="utf8"))
    with np.load(CACHE/"body_coupled.npz",allow_pickle=False) as body:
        record=verify_camera(body)
    (HERE/"camera_check.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    folder=WORK/"presented"; folder.mkdir(parents=True,exist_ok=True)
    stamps={a:json.loads((WORK/l/"render-inputs.json").read_text(encoding="utf8")) for a,l in VIEWS.items()}
    common={a:stamp(a) for a in VIEWS}
    frames=[]; selected={}
    for i,row in enumerate(m["frames"][:-1]):
        angle="film" if i<CUT else "vessel"
        check=common[angle].copy(); check.update((CACHE/row["file"]).read_bytes())
        digest=check.hexdigest()
        if stamps[angle].get(str(i))!=digest:
            raise RuntimeError(f"Refresh {angle} frame {i} from the final water mesh")
        source=WORK/VIEWS[angle]/f"frame_{i:04d}.png"
        with source.open("rb") as png:
            png.seek(-12,2)
            if png.read()!=bytes.fromhex("0000000049454e44ae426082"):
                raise ValueError(f"Incomplete render at frame {i}")
        dest=folder/source.name
        add_source(source,dest)
        frames.append(dest)
        selected[str(i)]={"optical_view":angle,"water_file":row["file"],"render_inputs_sha256":digest}
    (HERE/"results/presented_frames.json").write_text(json.dumps(selected,indent=2),encoding="utf8")
    output=HERE/"tank_entry_v3.mp4"
    render.base.assemble(frames,output,WIDTH)
    info=dict(file=output.name,frames=len(frames),fps=24,width=WIDTH,height=HEIGHT,seconds=len(frames)/24,
              frame_source=folder.name,samples=SAMPLES,wide_shot_start_frame=CUT,
              camera_edit="Side view through F113; full vessel and floor F114–F143 at continuous simulation time.",
              renderer="Blender Cycles, NVIDIA OptiX RTX 4060 Laptop",
              optics="Four joined clear panes and glass bottom, one interface per contact, water volume absorption",
              glass_rims={k:RIM_HEIGHT for k in ("west","east","south","north")},
              glass_side_thickness=GLASS_THICKNESS,glass_bottom_thickness=BOTTOM_GLASS_THICKNESS,
              transparent_glass_floor_top=BOTTOM,external_studio_floor=GALLERY_FLOOR,size_bytes=output.stat().st_size,
              water_manifest_sha256=hashlib.sha256((CACHE/"manifest.json").read_bytes()).hexdigest())
    (HERE/"entry_render.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print("ENCODED AND INDEXED",info,flush=True)


if __name__=="__main__":
    run()
