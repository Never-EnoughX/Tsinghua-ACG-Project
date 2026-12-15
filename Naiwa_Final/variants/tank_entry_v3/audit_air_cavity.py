from pathlib import Path
import numpy as np,sys,time,itertools,json
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from water_surface import Skin,load_geometry,matrix
from mesh_entry_water import dilate

def examine(frame):
    w=root/'cache/water_low';raw=root/'cache/raw_low/.density';r=json.loads((raw/'frames.json').read_text())[frame];m=json.loads((raw/'run.json').read_text());gx=m['mesh_spacing']; origin=np.array(m['mesh_origin'])
    skin=Skin(load_geometry(),r['position'],matrix(r['quat']));d=np.load(raw/r['density'])['density'];gas=d.astype(float)/255<.38
    index_lo=np.maximum(0,np.floor((skin.lo-origin)/gx).astype(int));index_hi=np.minimum(gas.shape,np.ceil((skin.hi-origin)/gx).astype(int))
    for i in range(index_lo[0], index_hi[0],10):
     ids=np.stack(np.meshgrid(np.arange(i,min(index_hi[0],i+10)),np.arange(index_lo[1],index_hi[1]),np.arange(index_lo[2],index_hi[2]),indexing='ij'),axis=-1).reshape(-1,3)
     dphi=skin.sample(ids*gx+origin);gas[tuple(ids[dphi<.002].T)]=False
    # Limit computation to real splash zone with upper air well above the source.
    gas=gas[:,:,:min(gas.shape[2],int((1.75-origin[2])/gx))]
    outside=np.zeros_like(gas);outside[:,:,-1]=gas[:,:,-1]
    for _ in range(sum(gas.shape)):
     adj=dilate(outside)&gas
     if np.array_equal(adj,outside):break
     outside=adj
    vdata=np.load(w/r['density'].replace('D','F'));v=vdata['vertices'];fa=vdata['faces'];ctr=v[fa].mean(axis=1)
    signed=skin.sample(ctr);sel=(ctr[:,2]<-.05)&(signed>=0)&(signed<.22);area=.5*np.linalg.norm(np.cross(v[fa[:,1]]-v[fa[:,0]],v[fa[:,2]]-v[fa[:,0]]),axis=1)
    def near_volume(mask,points,radius):
     center=np.rint((points-origin)/gx).astype(int)
     result=np.zeros(len(points),bool)
     for a,b,c in itertools.product(range(-radius,radius+1),repeat=3):
      if a*a+b*b+c*c>radius*radius:continue
      idx=np.clip(center+[a,b,c],0,np.array(mask.shape)-1);result|=mask[tuple(idx.T)]
     return result
    idx=np.flatnonzero(sel);o=near_volume(outside,ctr[idx],2);g=near_volume(gas,ctr[idx],2)
    record=dict(frame=frame, time=r['time'], submersed_near_skin_interface_area=float(area[idx].sum()), exterior_connected_air_area=float(area[idx[o]].sum()), enclosed_low_density_area=float(area[idx[g&~o]].sum()), unsupported_area=float(area[idx[~g]].sum()), aspects={})
    
    mesh=np.load(root/'cache/geometry/skin_surface.npz');xp=mesh['points']@skin.R.T+skin.position;_,nn=skin.sample(xp,True);area_skin=mesh['area'];pose=np.load(w/'body_coupled.npz');ff=r['index'];plan=pose['incident_plane'][ff];wet_level=plan[0]+xp[:,:2]@plan[1:]
    from wet_skin import interp
    for title,sel in [('leading',nn[:,2]<-.35),('trailing',nn[:,2]>.35),('flank',abs(nn[:,2])<=.35)]:
     sel=sel&(xp[:,2]<wet_level);p_sel=xp[sel];normal=nn[sel];weight=area_skin[sel]
     if len(weight)==0:continue
     note=[]
     for dist in (.045,.075,.12,.20):
      pt=p_sel+dist*normal; density=interp(d,(pt-origin)/gx)/255;g=near_volume(outside,pt,0);other=density<.38
      note.append([float(np.dot(weight,density>.46)/weight.sum()),float(np.dot(weight,g&other)/weight.sum()),float(np.dot(weight,~g&other)/weight.sum())])
     record['aspects'][title]=dict(area=float(weight.sum()), density_probe_offsets=[.045,.075,.12,.20], fractions_liquid_open_gas_closed_gas=note)
    return record

if __name__=='__main__':
    out=root/'results';out.mkdir(exist_ok=True)
    frames=[24,28,32,36,41]; data=[examine(f) for f in frames]
    record=dict(method='Physical skin masks the gas volume. Atmospheric air starts at top of density grid, using six-connected cells with marker density below .38; surface support radius is .06. Leading, trailing and flank denote downward normals, upward normals and the remaining normals of the real mesh, measured relative to initial downward impact. Wet area uses trilinear FLIP density above .46; transition cells fall between material cutoffs.',frames=data)
    (out/'air_cavity.json').write_text(json.dumps(record,indent=2),encoding='utf8');print('Audited',frames,flush=True)
