"""Reintegrate all 384 Hz mechanical substeps with recorded liquid boundary data.

Diagnostic only. There is no path from this output back to the renderer.
Reproduction is accepted only after comparison with the recorded rigid
trajectory, elastic deformation, positions, impulses, and blade samples.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import subprocess

import numpy as np
from dynamics.online_bunnies import OnlineBunnies
from dynamics.support_search import library

HERE=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def inputs(cache,water):
    return {'contact':cache/'contact.npz','blade':cache/'lotus.npz','forces':cache/'pressure_exchange.npz',
            'body':water/'body_coupled.npz','plant':water/'plant_exchange.npz'}


def replay(cache,water,folder):
    library(build=True)
    folder.mkdir(parents=True,exist_ok=True)
    sources=inputs(cache,water)
    checksums={k:sha(v) for k,v in sources.items()}
    with np.load(sources['plant']) as plant:
        # The blade is dry in this section. Summed forces alone would not
        # suffice to recover a wetted blade's nodal elastic response.
        if any(np.any(plant[key]) for key in ['hits','fluid_impulse','body_impulse','sum_nodal_impulse_magnitudes']):
            raise ValueError('A wet blade requires recording the full nodal impulses')
    with np.load(sources['forces']) as exchange:
        if str(exchange['contact_sha256'])!=checksums['contact']:
            raise ValueError('Different source track for pressure impulses')
        # J(t) and T(t) are used by the subsequent pair of rigid substeps.
        J=np.concatenate((np.zeros((1,5,3)), exchange['measured_impulse']))
        T=np.concatenate((np.zeros((1,5,3)), exchange['measured_angular_impulse']))
    with np.load(sources['body']) as body:
        plane=body['incident_plane']
    with np.load(sources['contact']) as file:
        source={k:file[k] for k in ('time','position','quaternion','belly_delta','bunny_visible','bunny_radius',
                'rabbit_sub_time','rabbit_sub_pos','rabbit_sub_com','rabbit_sub_quat','rabbit_sub_velocity',
                'rabbit_sub_omega','substep_normal_impulse','skin_lift')}
    count=len(source['rabbit_sub_time'])
    if (count!=5185 or count!=2*len(J)+1 or J.shape!=T.shape or
            plane.shape!=(325,3) or not np.allclose(source['rabbit_sub_time'],np.arange(count)/384,atol=1e-8,rtol=0)):
        raise ValueError('Unexpected physical clocks or loading sequence')
    state=OnlineBunnies()
    pos=np.empty((count,3));quat=np.empty((count,4));visible=np.empty((count,5),bool)
    dz=np.empty((count,len(state.skin.vertices)),np.float32)
    blade=np.empty((count,len(state.leaf.rest),3),np.float32)
    lifts=np.empty((count,5));next_step=0
    def record(sim,t):
        nonlocal next_step
        if abs(t-next_step/384)>1.e-8:raise ValueError('Mechanical substep out of order')
        i=next_step
        pos[i],quat[i]=sim.body.pose()
        visible[i]=[toy.active for toy in sim.toys]
        skin=sim.skin
        dz[i]=skin.verts_basis@skin.q
        dz[i]+=np.einsum('ij,ij->i',skin.d.ravel()[skin.mesh_indices],skin.mesh_weights).astype('f')
        leaf=sim.leaf
        blade[i]=leaf.shape()@leaf.R.T+leaf.hub
        lifts[i]=sim.step_lifts
        next_step+=1
    record(state,0.)
    for i in range(len(J)):
        state.advance(plane[i//8],J[i],T[i],observe=record)
        if (i+1)%192==0:
            err=np.abs(state.model.micro_samples['com'][-1]-source['rabbit_sub_com'][2*i+2]).max()
            print(f'Reintegrated {(i+1)/192:g} s, peak COM component difference at sample {err:.3g} m',flush=True)
            if not err<=1e-6:raise ValueError('Trajectory drifted, refusing an interpolated or unrelated replay')
    if next_step!=count:raise ValueError('Missing rigid sample')
    comparisons={}
    def compare(name,a,b,tolerance):
        if a.shape!=b.shape:raise ValueError(f'Different shapes in {name}')
        d=float(np.max(abs(a.astype(float)-b.astype(float))))
        comparisons[name]=d
        if not d<=tolerance:raise ValueError(f'{name} differs from recorded data by {d}')
    for key in ('com','pos','quat','velocity','omega'):
        compare('rabbit_sub_'+key,np.asarray(state.model.micro_samples[key]),source['rabbit_sub_'+key],1.e-6)
    compare('body_position',pos[::16],source['position'],1.e-7)
    compare('body_quat',quat[::16],source['quaternion'],1.e-7)
    compare('visible',visible[::16],source['bunny_visible'],0.)
    compare('belly',dz[::16],source['belly_delta'][:,:,2],1.e-6)
    compare('normal_impulse',np.asarray([row[2] for row in state.detail],dtype='f'),source['substep_normal_impulse'],1.e-5)
    compare('skin_lift',lifts[::16],source['skin_lift'],1.e-6)
    with np.load(sources['blade']) as plant:
        compare('leaf',blade[::16],plant['vertices'],1.e-6)
        if not np.array_equal(plant['faces'],state.leaf.faces):
            raise ValueError('Leaf topology changed')
    if checksums!={k:sha(v) for k,v in sources.items()}:
        raise ValueError('Source cache changed during replay')
    dest=folder/'substeps.npz'
    with dest.with_suffix('.part').open('wb') as out:
        np.savez(out,time=source['rabbit_sub_time'],position=pos,quaternion=quat,bunny_visible=visible,
                 bunny_quat=source['rabbit_sub_quat'],bunny_pos=source['rabbit_sub_pos'],bunny_radius=source['bunny_radius'],
                 belly_delta_z=dz,vertices=blade,faces=state.leaf.faces)
    dest.with_suffix('.part').replace(dest)
    return dict(source_sha256=checksums,states=count,sample_rate_hz=384,substep_sha256=sha(dest),
                max_absolute_errors=comparisons,maximum_split_lift_m=lifts.max(0).tolist(),
                summed_split_lift_m=lifts.sum(0).tolist(),positive_lift_steps=(lifts>0).sum(0).tolist(),
                scope='All mechanical samples. FLIP pressures and local incident planes are read as recorded. No time interpolation.')


def audit(cache,water,folder,blender,result,stored=None,receipt=None):
    folder.mkdir(parents=True,exist_ok=True)
    if stored is None:
        data=replay(cache,water,folder)
        track=folder/'substeps.npz'
    else:
        # This path checks exact, previously generated meshes. Never substitute
        # a cross-platform reintegration that wandered off the source trajectory.
        if result.resolve()==receipt.resolve():
            raise ValueError('A stored-state inspection must not overwrite its original replay report')
        track=stored.resolve()
        verified=json.loads(receipt.read_text(encoding='utf8'))
        signatures={k:sha(v) for k,v in inputs(cache,water).items()}
        if (verified.get('passed') is not True or verified.get('source_sha256')!=signatures
                or verified.get('states')!=5185 or verified.get('sample_rate_hz')!=384
                or verified.get('substep_sha256')!=sha(track)):
            raise ValueError('The stored substeps do not correspond to this verified production solve')
        data=dict(source_sha256=signatures,substep_sha256=verified['substep_sha256'],states=5185,
                  sample_rate_hz=384,original_replay_report_sha256=sha(receipt),
                  scope='Geometry inspection of the archived substeps, without reintegration')
    for key,script,options in [('body','checks/check_body_crossings.py',[]),('blade','checks/check_leaf_triangles.py',['--leaf',track])]:
        out=folder/(key+'.json')
        command=[blender,'-b','--factory-startup','--python-exit-code','1','-t','4','-P',str(HERE/script),
                 '--','--source',track,'--output',out,*options]
        rc=subprocess.run(command,cwd=HERE).returncode
        if rc:raise RuntimeError(f'{script} failed (exit {rc}). See {out}')
        item=json.loads(out.read_text(encoding='utf8'))
        if item['source_sha256']!=data['substep_sha256']:
            raise RuntimeError('Geometry audit failed or used a different replay')
        data[key]=item
    data['passed']=bool(data['body']['passed'] and data['blade']['passed'])
    result.parent.mkdir(exist_ok=True,parents=True)
    result.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    if not data['passed']:raise ValueError(f'Intersections in 384 Hz mechanical data. See {result}')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--blender',default=os.environ.get('LOTUS_BLENDER','blender'))
    cli.add_argument('--cache',type=Path,default=HERE/'cache')
    cli.add_argument('--water',type=Path,default=HERE/'cache/water')
    cli.add_argument('--folder',type=Path,default=HERE/'.work/substep_review')
    cli.add_argument('--result',type=Path,default=HERE/'results/mechanical_substeps.json')
    cli.add_argument('--stored',type=Path,help='Recheck frozen substeps from the original platform instead of rerunning it')
    cli.add_argument('--receipt',type=Path,default=HERE/'results/mechanical_substeps.json')
    a=cli.parse_args()
    audit(a.cache.resolve(),a.water.resolve(),a.folder.resolve(),a.blender,a.result.resolve(),a.stored,a.receipt)
