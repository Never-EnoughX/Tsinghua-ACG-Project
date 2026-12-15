"""Integrate fine surface ripples excited by measured re-entry events.

The linear dispersive sheet runs in a local patch of the pond. A drop
injects a compact radial pulse of vertical velocity with zero net volume.
The resulting height is stored at 16 bits for the water material.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import taichi as ti

from taichi_water import runtime_info


@ti.kernel
def _step(h: ti.types.ndarray(ti.f64, 2), v: ti.types.ndarray(ti.f64, 2),
          lap: ti.types.ndarray(ti.f64, 2), damping: ti.types.ndarray(ti.f64, 2),
          dt: ti.f64, dx: ti.f64, speed2: ti.f64, dispersion: ti.f64):
    for j,i in h:
        if 1 <= j < h.shape[0]-1 and 1 <= i < h.shape[1]-1:
            lap[j,i] = (h[j-1,i]+h[j+1,i]+h[j,i+1]+h[j,i-1]-4*h[j,i]) / (dx*dx)
    for j,i in h:
        if 1 <= j < h.shape[0]-1 and 1 <= i < h.shape[1]-1:
            bilap = (lap[j-1,i]+lap[j+1,i]+lap[j,i+1]+lap[j,i-1]-4*lap[j,i]) / (dx*dx)
            v[j,i] = damping[j,i]*(v[j,i]+dt*(speed2*lap[j,i]-dispersion*bilap))
    for j,i in h:
        h[j,i] += dt*v[j,i]


def write_height_png(path, image):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    height, width = image.shape
    compressor = zlib.compressobj(6)
    data = bytearray()
    for row in image:
        data.extend(compressor.compress(b"\0" + row.astype(">u2").tobytes()))
    data.extend(compressor.flush())
    header = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", bytes(data)) + chunk(b"IEND", b""))


def solve(time, events, grid=241, half=2.4):
    axis = np.linspace(-half,half,grid)
    dx = axis[1]-axis[0]
    dt_frame = float(np.median(np.diff(time)))
    steps = max(1, int(np.ceil(dt_frame/.0105)))
    dt = dt_frame/steps
    runtime_info()
    mesh_shape=(grid,grid)
    h=ti.ndarray(ti.f64,shape=mesh_shape)
    v=ti.ndarray(ti.f64,shape=mesh_shape)
    lap=ti.ndarray(ti.f64,shape=mesh_shape)
    damping=ti.ndarray(ti.f64,shape=mesh_shape)
    for field in (h,v,lap):
        field.fill(0.)
    x,y = np.meshgrid(axis,axis)
    edge = np.maximum(abs(x),abs(y))/half
    damping.from_numpy(np.exp(-dt*(1.95+25.*np.clip((edge-.76)/.24,0.,1.)**2)))
    saved = np.zeros((len(time),grid,grid), dtype=np.float32)
    used, injected_volume_error, largest_source = 0, 0., 0.
    energy_budget = applied_energy = 0.
    effective_depth = .075
    byframe = {}
    for f,px,py,radius,speed in events:
        if (0<=int(f)<len(time) and max(abs(px),abs(py)) < half*.91 and radius>0. and speed>0.):
            byframe.setdefault(int(f),[]).append((px,py,radius,speed))
    for f in range(1,len(time)):
        pulse_field = np.zeros(mesh_shape)
        available = 0.
        for px,py,radius,speed in byframe.get(f,()):
            sigma = max(1.35*dx,radius)
            ix,iy = np.rint((np.array([px,py])+half)/dx).astype(int)
            extent = int(np.ceil(3.6*sigma/dx))
            rr,cc = slice(max(1,iy-extent),min(grid-1,iy+extent+1)),slice(max(1,ix-extent),min(grid-1,ix+extent+1))
            rho = ((x[rr,cc]-px)**2 + (y[rr,cc]-py)**2) / (2*sigma**2)
            envelope = np.exp(-rho)
            pulse = (rho - np.sum(rho*envelope)/envelope.sum()) * envelope
            # Scale the impulse by the entering volume and its vertical speed.
            amount = min(speed,4.) * min((radius/sigma)**3,1.) * .22
            patch = amount*pulse
            pulse_field[rr,cc] += patch
            available += .5*(4*np.pi/3)*radius**3*speed**2
            injected_volume_error = max(injected_volume_error,abs(patch.sum())*dx*dx)
            largest_source = max(largest_source,float(np.abs(patch).max()))
            used += 1
        if available:
            # Correlated markers from one sheet must not each create a full
            # splash wave. Bound the combined increment by the kinetic energy
            # carried by the returning water assigned to this fine-wave band.
            budget = .035*available
            a = .5*effective_depth*dx*dx*np.sum(pulse_field*pulse_field)
            prior=v.to_numpy()
            b = effective_depth*dx*dx*np.sum(prior*pulse_field)
            gain = 1.
            if a>0. and a+b>budget:
                gain = 2*budget / (np.sqrt(b*b+4*a*budget)+b)
            v.from_numpy(prior+gain*pulse_field)
            applied_energy += max(0.,a*gain*gain+b*gain)
            energy_budget += budget
        for _ in range(steps):
            _step(h,v,lap,damping,dt,dx,.48**2,1.4e-5)
        saved[f] = h.to_numpy()
    if not np.isfinite(saved).all():
        raise ValueError("Nonfinite ripple field")
    return saved, {"grid":grid,"half":half,"dx":float(dx),"substep_s":dt,
                   "used_drop_events":used,"max_zero_mean_source_error":float(injected_volume_error),
                   "deposited_wave_energy":float(applied_energy),"available_wave_energy":float(energy_budget),
                   "peak_source_speed":largest_source,"peak_abs_height":float(np.max(np.abs(saved)))}


def bake(cache, output, event_file=None):
    output.mkdir(exist_ok=True,parents=True)
    with np.load(cache,allow_pickle=False) as src:
        time = src["time"]
    source = event_file or output/"impact_water"/"drop_impacts.npz"
    with source.open("rb") as stream:
        event_hash = hashlib.file_digest(stream,"sha256").hexdigest()
    with np.load(source,allow_pickle=False) as src:
        events = np.asarray(src["events"],dtype=float)
    if events.ndim!=2 or events.shape[1]!=5 or not np.isfinite(events).all():
        raise ValueError("Invalid near-field re-entry event table")
    runtime = runtime_info()
    fields, meta = solve(time, events)
    if len(events) and (not meta["used_drop_events"] or not meta["peak_abs_height"]):
        raise ValueError("The measured re-entry events produced no local wave")
    scale = max(meta["peak_abs_height"],1.e-7)
    # Give inactive frames the same flat tile. A one-pixel margin isolates
    # each image under bilinear sampling after the atlas is packed in Blender.
    ids=[0]; lookup=[]; tile=meta["grid"]+2
    for f in range(len(time)):
        if np.max(np.abs(fields[f])) < scale/60000:
            lookup.append(0)
        else:
            lookup.append(len(ids)); ids.append(f)
    cols = int(np.ceil(np.sqrt(len(ids))))
    rows = int(np.ceil(len(ids)/cols))
    atlas = np.full((rows*tile,cols*tile),32768,dtype=np.uint16)
    for k,f in enumerate(ids[1:], start=1):
        j,i=divmod(k,cols)
        values=np.rint(32768+32767*np.clip(fields[f,::-1]/scale,-1.,1.)).astype(np.uint16)
        atlas[j*tile+1:(j+1)*tile-1,i*tile+1:(i+1)*tile-1]=values
    write_height_png(output/"ripple_tiles.png",atlas)
    with cache.open("rb") as stream:
        fingerprint=hashlib.file_digest(stream,"sha256").hexdigest()
    meta.update(runtime=runtime,cache_sha256=fingerprint,tiles=lookup,columns=cols,rows=rows,
                tile_size=tile,scale=scale,source="impact_water/drop_impacts.npz",event_sha256=event_hash)
    (output/"ripple_index.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(f"{meta['used_drop_events']} re-entries, {len(ids)} distinct tiles, peak height {scale:.6g}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path(__file__).resolve().parent/"results/scene.npz")
    parser.add_argument("--events",type=Path,help="Use a separately staged near-field re-entry table")
    args=parser.parse_args()
    bake(args.cache,args.cache.parent,args.events)
