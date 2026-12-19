"""Refine reconstructed contact against the actual deformed OBJ in Blender."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import time

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parents[1]
from checks.audit_render_boundaries import inside_actual,rotation
from geometry.correct_face_contact import outside_nearby
from geometry.wet_skin import Skin


def load_topology():
    vertices=[];faces=[];belly=[];part=''
    with (HERE.parents[1]/'assets/naiwa/Naiwa.obj').open(encoding='utf8') as stream:
        for line in stream:
            if line.startswith('o '):
                part=line[2:].strip()
            elif line.startswith('v '):
                if part=='Belly':belly.append(len(vertices))
                x,y,z=map(float,line.split()[1:4])
                vertices.append((x,y-1.585,z))
            elif line.startswith('f '):
                faces.append(tuple(int(p.split('/')[0])-1 for p in line.split()[1:]))
    return np.asarray(vertices),np.asarray(belly),faces


def cut_scan(v,faces,skin):
    strongest=0.
    for pass_index in range(13):
        if pass_index:
            tri=v[faces]
            twice_area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
            faces=faces[twice_area>1.e-13]
        roi=np.flatnonzero(np.all((v>=skin.lo-.035)&(v<=skin.hi+.035),axis=1))
        if not len(roi):return v,faces,strongest,0.
        near=np.zeros(len(v),bool);near[roi]=True
        selected=np.flatnonzero(np.any(near[faces],axis=1))
        if not len(selected):return v,faces,strongest,0.
        face=faces[selected];tri=v[face]
        mids=(tri+np.roll(tri,1,axis=1))*.5
        mid_distance=skin.sample(mids.reshape(-1,3)).reshape(-1,3)
        cent_distance=skin.sample(tri.mean(axis=1))
        d=skin.sample(v[face].reshape(-1,3)).reshape(-1,3)
        deepest=max(0.,float(-min(d.min(),mid_distance.min(),cent_distance.min())))
        if pass_index==0:strongest=deepest
        if deepest<=.0004:return v,faces,strongest,deepest
        if pass_index==12:
            if deepest>.002:
                distance=np.column_stack((d,mid_distance,cent_distance));idx=int(np.unravel_index(np.argmin(distance),distance.shape)[0])
                raise ValueError(f'Unresolved wet rabbit boundary depth {deepest:.6f}, triangle={tri[idx].tolist()}, distances={distance[idx].tolist()}')
            return v,faces,strongest,deepest
        # Subdivide exactly where the entire triangle crosses a curved scan
        # feature although its three vertices are all outside.
        edge_length=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1)
        crossing=(d.max(axis=1)>-.001)&(edge_length>.0004)&((mid_distance.min(axis=1)<-.0004)|(cent_distance<-.0004))
        if np.any(crossing):
            ids=selected[crossing];f=faces[ids]
            midid=len(v)+np.arange(3*len(f)).reshape(-1,3)
            center_id=len(v)+3*len(f)+np.arange(len(f))
            v=np.vstack((v,mids[crossing].reshape(-1,3),tri[crossing].mean(axis=1)))
            uncut=np.ones(len(faces),bool);uncut[ids]=False
            sub=[faces[uncut]]
            for k in range(3):
                sub.append(np.column_stack((f[:,k],midid[:,(k+1)%3],midid[:,k])))
                sub.append(np.column_stack((midid[:,k],midid[:,(k+1)%3],center_id)))
            faces=np.vstack(sub)
        v,faces,_=skin.clip(v,faces,tolerance=.00035)


class VerifiedScan(Skin):
    def __init__(self,archive,position,R,radius,tree):
        super().__init__(archive,position,R)
        self.radius=radius
        self.tree=tree

    def sample(self,xyz):
        distances=super().sample(xyz)
        close=np.flatnonzero(abs(distances)<.006)
        local=((np.asarray(xyz)[close]-self.position)@self.R)/self.radius
        for index,p in zip(close,local):
            point=Vector(p)
            hit,normal,_,d=self.tree.find_nearest(point)
            dot=(point-hit).dot(normal)
            inside=dot<0.
            # A nearest feature shared by several triangles can return either
            # incident face normal. Use closed-surface winding when that normal
            # is nearly tangential or disagrees with the volumetric sign.
            if abs(dot)<.90*d or (distances[index]<0)!=inside:
                inside=inside_actual(self.tree,point)
            distances[index]=d*self.radius*(-1 if inside else 1)
        return distances


def trim_bunny_skin(data,archive,tree,radii,positions,quats,visible):
    v,faces=data['vertices'],data['faces']
    touches=0;deepest=0.;residual=0.
    for j in np.flatnonzero(visible):
        r=radii[j]
        field={k:a*r for k,a in archive.items()}
        skin=VerifiedScan(field,positions[j],rotation(quats[j]),r,tree)
        v,faces,original,after=cut_scan(v,faces,skin)
        if original>.0004:touches+=1
        deepest=max(deepest,original)
        residual=max(residual,after)
    if touches:
        used,inv=np.unique(faces,return_inverse=True)
        data['vertices']=v[used].astype(np.float32)
        data['faces']=inv.reshape(-1,3).astype(np.int32)
    return touches,deepest,residual


def main(cache,track,ready,result,raw,resume=False):
    from rendering.wall_optics import geometry,measured_spray
    meta=json.loads((cache/'manifest.json').read_text(encoding='utf8'))
    track_hash=hashlib.sha256(track.read_bytes()).hexdigest()
    if meta['contact_sha256']!=track_hash:
        raise ValueError('The water manifest belongs to another motion archive')
    with np.load(track) as file:
        pos,q,belly,delta=(file[k] for k in ['position','quaternion','belly_rest','belly_delta'])
        bp,bq,vis,radii=(file[k] for k in ['bunny_pos','bunny_quat','bunny_visible','bunny_radius'])
    with np.load(HERE/'cache/bunny_fluid_skin.npz') as src:
        scan_field=dict(src)
    with np.load(HERE/'cache/scan_closed.npz') as src:
        scan_tree=BVHTree.FromPolygons(src['vertices'].tolist(),src['faces'].tolist(),all_triangles=True)
    vertices,ids,faces=load_topology()
    if len(ids)!=len(belly) or np.max(abs(vertices[ids]-belly))>2e-5:
        raise ValueError('Exact upstream OBJ belly vertex order differs from the simulated surface')
    inherited=meta.get('frozen_optical_prefix',{})
    changes=list(inherited.get('modified',[]));bunny_wet=list(inherited.get('trimmed',[]));examined=inherited.get('examined',0)
    ready.parent.mkdir(parents=True,exist_ok=True)
    def release(i):
        temp=ready.with_suffix('.incoming')
        temp.write_text(json.dumps(dict(through=i,contact_sha256=track_hash)),encoding='utf8')
        for attempt in range(100):
            try:
                temp.replace(ready)
                return
            except PermissionError:
                if attempt==99:raise
                time.sleep(.04)
    completed=inherited.get('through',0)
    if resume:
        stamp=json.loads(ready.read_text())
        if stamp['contact_sha256']!=track_hash:raise ValueError('Another physical trajectory owns the released prefix')
        completed=max(completed,stamp['through'])
        for i in range(inherited.get('through',0)+1,completed+1):
            row=meta['frames'][i]
            with np.load(cache/row['file']) as verified:
                if 'wall_top_index' not in verified:raise ValueError('An optical prefix frame was not actually released')
                row.update(vertices=len(verified['vertices']),triangles=len(verified['faces']),droplets=len(verified['drops']))
    release(completed)
    lower=vertices.min(axis=0)-.015; upper=vertices.max(axis=0)+.015
    with np.load(HERE/'cache/geometry/skin_sdf.npz') as z:
        base=Skin(dict(z),np.zeros(3),np.eye(3))
    for i,row in enumerate(meta['frames']):
        if i<=completed:continue
        R=rotation(q[i])
        vertices[ids]=belly+delta[i]
        tree=BVHTree.FromPolygons(vertices.tolist(),faces)
        bent=vertices[ids]; active=abs(delta[i,:,2])>.001
        bend_lo=bent.min(axis=0)[:2];bend_hi=bent.max(axis=0)[:2]
        path=cache/row['file']
        with np.load(path) as archive:
            v,tri=archive['vertices'],archive['faces']
            xyz=(v-pos[i])@R
            roi=np.flatnonzero(np.all((xyz>=lower)&(xyz<=upper),axis=1))
            sdf=base.sample(xyz[roi])
            # Include all water near contact, and the full active ventral
            # patch where the undeformed distance is too conservative.
            mask=abs(sdf)<.018
            if active.any():
                pts=xyz[roi]
                mask|=(np.all((pts[:,:2]>=bend_lo-.02)&(pts[:,:2]<=bend_hi+.02),axis=1)
                       &(pts[:,2]>bent[active,2].min()-.025))
            roi=roi[mask]
            candidates=xyz[roi]
            fixed=[]
            for j,p in zip(roi,candidates):
                point=Vector(p)
                hit,n,_,dist=tree.find_nearest(point)
                if dist<=.006 or (point-hit).dot(n)>=0 or not inside_actual(tree,point):
                    continue
                target=outside_nearby(tree,point,hit,n)
                fixed.append((int(j),float(dist),np.asarray(target)@R.T+pos[i]))
            examined+=len(roi)
            data=dict(archive)
        if fixed:
            data['vertices'][[x[0] for x in fixed]]=[x[2] for x in fixed]
            changes.append(dict(frame=i,vertices=len(fixed),max_original_depth=max(x[1] for x in fixed)))
        trim=0
        if vis[i].any():
            trim,inner,remaining=trim_bunny_skin(data,scan_field,scan_tree,radii,bp[i],bq[i],vis[i])
            if trim:bunny_wet.append(dict(frame=i,wet_scans=trim,maximum_depth_before_cut=inner,
                                          maximum_vertex_edge_center_depth_after_cut=remaining))
        rec=json.loads((raw/'.density'/f'state_{i:04d}.json').read_text())
        measured_spray(data,raw/'.density'/rec['density'],raw/rec['density'].replace('D','F',1),meta)
        data.update(geometry(data))
        row.update(vertices=len(data['vertices']),triangles=len(data['faces']),droplets=len(data['drops']))
        temp=path.with_suffix('.moving-contact')
        with temp.open('wb') as stream:np.savez_compressed(stream,**data)
        temp.replace(path)
        if i%4==0 or i==len(meta['frames'])-1:
            release(i)
        if i%36==0:print('Exact moving-skin audit',i,flush=True)
    stats=dict(method='Exact transformed OBJ including all deforming belly vertices; near-surface reconstructed vertices corrected only for oriented-ray confirmed depth greater than .006. Frame zero is the original tested entry asset.',
               tested=examined,frames=len(meta['frames'])-1,modified=changes,tolerance=.006,
               reconstructed_surface_trimmed_to_rabbit_contact=bunny_wet,
               preserved_already_audited_through=completed,
               counters_note='Recorded correction counts include the inherited optical audit and this run. On restart they exclude previously committed intermediate frames, whose geometry is kept byte-identical.')
    manifest=cache/'manifest.json'
    if inherited.get('partial_source_audit'):
        stats['counters_note']='Point count covers newly examined frames only. Frame-specific correction lists include the unchanged prefix.'
    meta['peak_detached_small_drops']=max(row['droplets'] for row in meta['frames'])
    meta['visible_spray']='Only current-frame detached particle groups, with their measured centers, covariance axes and equivalent radii.'
    temp=manifest.with_suffix('.refined')
    temp.write_text(json.dumps(meta,indent=2),encoding='utf8')
    temp.replace(manifest)
    if hashlib.sha256(track.read_bytes()).hexdigest()!=track_hash:
        raise ValueError('The motion archive changed during the contact audit')
    stats['driving_contact_sha256']=track_hash
    stats['water_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    result.parent.mkdir(parents=True,exist_ok=True)
    result.write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(f'Examined {examined} near-body points. Adjusted {len(changes)} frog and {len(bunny_wet)} rabbit contact frames.',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache',type=Path,default=HERE/'cache/water')
    cli.add_argument('--track',type=Path,default=HERE/'cache/contact.npz')
    cli.add_argument('--release-path',type=Path,default=HERE/'.work/water_release.json')
    cli.add_argument('--result',type=Path,default=HERE/'results/exact_water_contact.json')
    cli.add_argument('--raw',type=Path,required=True)
    cli.add_argument('--resume-released',action='store_true')
    a=cli.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    main(a.cache,a.track,a.release_path,a.result,a.raw,a.resume_released)
