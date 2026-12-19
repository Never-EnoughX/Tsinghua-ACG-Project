"""Reconstruct the continued liquid, cut the true deformed character, and track spray."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import shutil
import time

import numpy as np

from fluid.replay_entry_water import HERE, atomic_npz
from fluid.belly_fluid import BellyMap
from geometry.wall_surface import reconstruct
from geometry.wet_skin import Skin
from geometry.finite_spray import condition
from dynamics.body_deep import matrix
from fluid.tank_bounds import HALF_X,HALF_Y,BOTTOM,RIM_HEIGHT
from checks.check_overflow import validate


def initialize(contact):
    global deformation,bunnies,scan_archive
    with np.load(HERE/"cache/geometry/skin_sdf.npz") as field:
        deformation=BellyMap(contact,dict(field))
    with np.load(contact) as state:
        bunnies={k:state[k] for k in ("bunny_radius","bunny_pos","bunny_quat","bunny_visible")} if "bunny_com" in state else None
    if bunnies:
        with np.load(HERE/"cache/bunny_fluid_skin.npz") as field:scan_archive=dict(field)


def skin_for(record):
    return Skin(deformation.geometry(record["index"]),np.array(record["position"]),matrix(record["quat"]))


def rabbit_skins(i):
    items=[]
    if bunnies:
        for j in np.flatnonzero(bunnies["bunny_visible"][i]):
            r=bunnies["bunny_radius"][j]
            p=bunnies["bunny_pos"][i,j]
            if np.any(abs(p[:2])>[HALF_X+.43,HALF_Y+.43]):continue
            items.append(Skin({k:a*r for k,a in scan_archive.items()},p,matrix(bunnies["bunny_quat"][i,j])))
    return items


class WetSolids:
    def __init__(self,skins):
        self.skins=skins

    def fill_solid(self,grid,origin,step):
        for skin in self.skins:
            lo=np.maximum(0,np.floor((skin.lo-origin)/step-3).astype(int))
            hi=np.minimum(grid.shape,np.ceil((skin.hi-origin)/step+3).astype(int)+1)
            if np.any(hi<=lo):continue
            roi=tuple(slice(a,b) for a,b in zip(lo,hi))
            if np.max(grid[roi])>.35:
                grid=skin.fill_solid(grid,origin,step)
        return grid

    def sample(self,points):
        distance=self.skins[0].sample(points)
        for skin in self.skins[1:]:distance=np.minimum(distance,skin.sample(points))
        return distance


def extract(args):
    raw,record,meta=args
    name=record["density"].replace("D","F",1)
    skin=WetSolids([skin_for(record),*rabbit_skins(record["index"])])
    with np.load(raw/".density"/record["density"]) as density:
        v,fa,d,r=reconstruct(density["density"],meta,skin)
    keep=skin.sample(d)>r
    atomic_npz(raw/name,True,vertices=v,faces=fa,drops=d[keep],radii=r[keep])
    return dict(index=record["index"],time=record["time"],file=name,max_z=float(v[:,2].max()),
                vertices=len(v),triangles=len(fa),droplets=int(keep.sum()))


def cut(args):
    directory,dest,row,rec,overflow=args
    with np.load(directory/row["file"]) as payload:
        data=dict(payload)
    skin=skin_for(rec)
    v,faces,rim=skin.clip(data["vertices"],data["faces"])
    # A broad triangle crossing a curved toe can have exterior vertices
    # yet pass inside the solid. Subdivide those chords and cut once more.
    near=np.flatnonzero(np.all((v[faces[:,0]]>skin.lo-.06)&(v[faces[:,0]]<skin.hi+.06),axis=1))
    bad=np.zeros(len(faces),bool)
    if len(near):
        tri=faces[near]
        mids=(v[tri]+v[np.roll(tri,1,axis=1)])*.5
        bad[near]=(skin.sample(mids.reshape(-1,3)).reshape(-1,3)<-.0007).any(axis=1)
    if bad.any():
        tri=faces[bad]
        midpts=(v[tri]+v[np.roll(tri,1,axis=1)])*.5
        midid=len(v)+np.arange(len(tri)*3).reshape(-1,3)
        v=np.concatenate((v,midpts.reshape(-1,3)))
        pieces=[faces[~bad],midid]
        for k in range(3):
            pieces.append(np.column_stack((tri[:,k],midid[:,(k+1)%3],midid[:,k])))
        v,faces,rim=skin.clip(v,np.vstack(pieces))
    nonzero=np.linalg.norm(np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]]),axis=1)>1e-12
    used,remap=np.unique(faces[nonzero],return_inverse=True)
    v=v[used].astype(np.float32)
    v[:,:2]=np.clip(v[:,:2],[-HALF_X,-HALF_Y],[HALF_X,HALF_Y])
    below=v[:,2]<np.float32(BOTTOM)
    floor_adjustment=float(BOTTOM-v[below,2].min()) if np.any(below) else 0.
    v[below,2]=np.float32(BOTTOM)
    faces=remap.reshape(-1,3).astype(np.int32)
    data["vertices"]=v; data["faces"]=faces
    d,r,aspect,axis=(data[k] for k in ("drops","radii","drop_aspect","drop_axis"))
    major=r*aspect**(2/3); minor=r*aspect**(-1/3)
    bbox=np.sqrt(minor[:,None]**2+(major**2-minor**2)[:,None]*axis**2)
    wall=(abs(d[:,:2])+bbox[:,:2]>=[HALF_X,HALF_Y])&(d[:,2,None]-bbox[:,2,None]<=RIM_HEIGHT)
    union=WetSolids([skin,*rabbit_skins(rec["index"])])
    keep=(union.sample(d)>major+.0015)&~np.any(wall,axis=1)&(d[:,2]-bbox[:,2]>BOTTOM)
    for k in ("drops","radii","drop_aspect","drop_axis","drop_id"):
        data[k]=data[k][keep]
    evt=overflow["events"]
    dt=rec["time"]-evt[:,0]
    pos=evt[:,1:4]+evt[:,4:7]*dt[:,None]
    pos[:,2]-=.5*9.81*dt*dt
    radius=float(overflow["marker_radius"])
    outside=(dt>=0)&(pos[:,2]>float(overflow["gallery_floor"])+radius)
    n=int(outside.sum())
    data["drop_external"]=np.r_[np.zeros(len(data["drops"]),bool),np.ones(n,bool)]
    if n:
        data["drops"]=np.vstack((data["drops"],pos[outside])).astype("f4")
        data["radii"]=np.r_[data["radii"],np.full(n,radius,"f4")]
        data["drop_axis"]=np.vstack((data["drop_axis"],np.tile([0.,0.,1.],(n,1)))).astype("f4")
        data["drop_aspect"]=np.r_[data["drop_aspect"],np.ones(n,"f4")]
        data["drop_id"]=np.r_[data["drop_id"],(10_000_000+overflow["ids"][outside]).astype("i4")]
    atomic_npz(dest/row["file"],True,**data)
    return {**row,"vertices":len(v),"triangles":len(faces),"droplets":len(data["drops"]),
            "minimum_skin_signed_distance":float(skin.sample(v).min()),
            "bottom_contact_adjusted_vertices":int(below.sum()),"bottom_contact_max_preclip_depth":floor_adjustment}


def wait_json(file):
    for _ in range(1800):
        try:
            return json.loads(file.read_text(encoding="utf8"))
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(1.)
    raise TimeoutError(str(file))


def mesh(raw,dest,contact,workers,only_extract=False,checkpoint_frame=None,frozen=None,prefix_track=None,prefix_proof=None,
         prefix_through=None):
    dest.mkdir(parents=True,exist_ok=True)
    if prefix_through is not None and (not frozen or prefix_through < 0):
        raise ValueError('Choose a nonnegative prefix end and a verified frozen water directory')
    index=raw/".density"
    digest=hashlib.sha256(contact.read_bytes()).hexdigest()
    if checkpoint_frame is None:meta=wait_json(index/"run.json")
    else:
        # Reconstruct only an immutable, actual live-state prefix. Grid and
        # voxel coordinates are identical to the original entry definition.
        if not only_extract:raise ValueError('Staged reconstruction exports raw surfaces only')
        checkpoint=wait_json(raw/f'.restart_F{checkpoint_frame:04d}'/'ready.json')
        if checkpoint['steps']!=checkpoint_frame*8 or Path(checkpoint['raw']).resolve()!=raw.resolve():
            raise ValueError('Wrong online geometry checkpoint')
        meta=json.loads((HERE/'cache/geometry/tank.json').read_text(encoding='utf8'))
        meta.update(frames=checkpoint_frame+1,contact_sha256=digest)
    if meta.get("contact_sha256")!=digest:
        raise RuntimeError("The FLIP run and optical surface reconstruction use different contact archives")
    n=meta["frames"]
    if prefix_through is not None and prefix_through+1>=n:
        raise ValueError('The optical prefix needs a matching right neighbor in the current run')
    jobs=[]; records=[];prior=[]
    mark=raw/'.mesh_prefix.json'
    from fluid.bunny_water import physical_prefix
    if mark.is_file():
        stamp=wait_json(mark);prior=stamp["rows"]
        if len(prior)>n or physical_prefix(contact,len(prior)-1)!=stamp["boundary_digest"]:
            print('Reconstructing shared frames from current raw density because staged boundary data changed',flush=True)
            prior=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(contact,)) as pool:
        for i in range(n):
            record=wait_json(index/f"state_{i:04d}.json")
            if i>=len(prior):jobs.append(pool.submit(extract,(raw,record,meta)))
            records.append(record)
        rows=prior+[job.result() for job in jobs]
        temp=mark.with_suffix('.initial')
        temp.write_text(json.dumps(dict(boundary_digest=physical_prefix(contact,n-1),rows=rows)),encoding='utf8')
        temp.replace(mark)
        if only_extract:
            print(f"Saved {len(rows)} verified preliminary optical surfaces in {raw}",flush=True)
            return
        # solver.json is written after the last FLIP step and contains the
        # complete finite-boundary budget.
        meta=wait_json(raw/"solver.json")
        meta.update(frames=rows,frame_count=len(rows))
        (raw/"manifest.json").write_text(json.dumps(meta),encoding="utf8")
        conditioned=raw/".conditioned"
        condition(raw,conditioned,first=(prefix_through+1 if prefix_through is not None else 0))
        print("3D surface conditioning finished",flush=True)
        meta=wait_json(conditioned/"manifest.json")
        with np.load(raw/"overflow.npz") as archive:
            overflow=dict(archive)
        inherited=[]
        if frozen:
            if not prefix_track or not prefix_proof:raise ValueError('Frozen surfaces require their solid motion and exact optical audit')
            proof=wait_json(prefix_proof);manifest=frozen/'manifest.json'
            if proof['driving_contact_sha256']!=hashlib.sha256(prefix_track.read_bytes()).hexdigest() or proof['water_manifest_sha256']!=hashlib.sha256(manifest.read_bytes()).hexdigest():
                raise ValueError('Frozen prefix audit does not match its source files')
            inherited=wait_json(manifest)['frames']
            partial=prefix_through is not None
            if partial and prefix_through+1>=len(inherited):
                raise ValueError('The optical prefix needs a matching right neighbor in the frozen run')
            if not partial and len(inherited)<n:
                # The previous terminal sample used a repeated right neighbor
                # in temporal surface conditioning. Recompute it with the
                # genuine next liquid state when extending a shot.
                inherited=inherited[:-1]
            if partial:
                # Surface conditioning samples the *following* density too.
                # Only freeze through one frame before the exact restart.
                if len(prior)<prefix_through+2 or physical_prefix(contact,prefix_through+1)!=physical_prefix(prefix_track,prefix_through+1):
                    raise ValueError('Missing matching right neighbor at the optical seam')
                inherited=inherited[:prefix_through+1]
            end=len(inherited)-1
            if len(prior)<len(inherited) or physical_prefix(contact,end)!=physical_prefix(prefix_track,end):
                raise ValueError('Frozen contact or reconstructed marker prefix differs')
            for row in inherited:shutil.copyfile(frozen/row['file'],dest/row['file'])
            meta['frozen_optical_prefix']=dict(through=end,source_manifest_sha256=proof['water_manifest_sha256'],
                source_contact_sha256=proof['driving_contact_sha256'],examined=0 if partial else proof['tested'],
                partial_source_audit=partial,
                modified=[item for item in proof['modified'] if item['frame']<=end],
                trimmed=[item for item in proof['reconstructed_surface_trimmed_to_rabbit_contact'] if item['frame']<=end])
        jobs=[pool.submit(cut,(conditioned,dest,row,r,overflow)) for row,r in list(zip(meta["frames"],records))[len(inherited):]]
        meta["frames"]=inherited+[job.result() for job in jobs]
    for name in ("body_coupled.npz","water_gauges.npz","wall_velocity.npz","overflow.npz","plant_exchange.npz"):
        shutil.copyfile(raw/name,dest/name)
    if (raw/"rabbit_pressure.npz").exists():
        shutil.copyfile(raw/"rabbit_pressure.npz",dest/"rabbit_pressure.npz")
    meta["surface_method"]="Three-dimensional marker-density reconstruction with continuous solid-ghost extension and mesh cut against the actually deformed belly and full character."
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2), encoding="utf8")
    validate(dest,trim=True)
    # Official seam: the Blender movie for global frames 0..143 ended one
    # interval earlier; this exact source mesh is its archived next sample.
    opening=HERE/"cache/entry_water/F0144.npz"
    shutil.copyfile(opening,dest/"F0000.npz")
    with np.load(dest/"water_gauges.npz") as saved:
        gauge=dict(saved)
    with np.load(HERE/"cache/entry_water/water_gauges.npz") as saved:
        gauge["height"][0]=saved["height"][-1]
    atomic_npz(dest/"water_gauges.npz",True,**gauge)
    with np.load(opening) as saved:
        info=dict(vertices=len(saved["vertices"]),triangles=len(saved["faces"]),droplets=len(saved["drops"]),
                  max_z=float(saved["vertices"][:,2].max()))
    meta=wait_json(dest/"manifest.json")
    meta["frames"][0].update(info)
    meta["seam"]="F0000 is the identical new free-slip entry F0144, including the four wet/dry pane surfaces."
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(f"Saved {len(records)} water states in {dest}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=HERE/".work/spin_raw")
    p.add_argument("--output",type=Path,default=HERE/"cache/water")
    p.add_argument("--track",type=Path,default=HERE/"cache/contact.npz")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--extract-only",action="store_true")
    p.add_argument("--checkpoint-frame",type=int)
    p.add_argument("--frozen-prefix",type=Path);p.add_argument("--prefix-track",type=Path);p.add_argument("--prefix-proof",type=Path)
    p.add_argument("--prefix-through",type=int,help="Inclusive last unchanged optical sample (one before restart or earlier)")
    a=p.parse_args()
    mesh(a.raw,a.output,a.track,a.workers,a.extract_only,a.checkpoint_frame,a.frozen_prefix,a.prefix_track,a.prefix_proof,a.prefix_through)
