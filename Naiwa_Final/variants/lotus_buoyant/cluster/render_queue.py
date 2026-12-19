"""Distribute Cycles frames across Linux workers with a shared POSIX filesystem.

Start with 'prepare', run one or more 'worker' processes, then 'assemble'.
The queue is disposable. A completed bundle is never trusted for encoding until
its optical inputs, Cycles settings, PNG dimensions and content hash pass again.
"""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
import subprocess
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
VIEWS = {'showcase':'Showcase','detail':'Detail','fixed_side':'FixedSide','overhead':'Overhead'}
SECTIONS = {'entry':144,'rabbit':324}
SIZES = dict(showcase=2,detail=4,fixed_side=8,overhead=8)
PRIORITY = {'entry': (34,0,54,95,143), 'rabbit': (246,199,225,34,182,64,320)}
from film.lotus_frame_inputs import sha


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)


def png(i):
    return f'frame_{i:04d}.png'


@contextmanager
def try_claim(path):
    # All participants must use a shared filesystem supporting POSIX locks.
    # A scheduler cancellation releases the descriptor, so a replacement
    # worker can reuse verified pictures of an interrupted batch.
    import fcntl
    path.mkdir(exist_ok=True,parents=True)
    with (path/'claim.lock').open('a') as handle:
        try:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def model(view):
    return importlib.import_module('rendering.render_'+view)


def fingerprint(table):
    signature = hashlib.sha256(table.cpu_common)
    for i in sorted(table):
        signature.update(json.dumps([i,*table[i]],separators=(',',':')).encode())
    return signature.hexdigest()


def jobs(plan):
    for name in plan['views']:
        blocks=[]
        size=plan['bundle'][name]
        for section,count in SECTIONS.items():
            for lo in range(0,count,size):
                ids=list(range(lo,min(lo+size,count)))
                ranks=[rank for rank,k in enumerate(PRIORITY[section]) if k in ids]
                blocks.append((min(ranks,default=20),section,ids))
        for _,section,ids in sorted(blocks):
            yield name,section,ids,f'{name}/{section}-{ids[0]:04d}'


def prepare(queue,views):
    if len(views)!=len(set(views)):
        raise ValueError('Choose each view once')
    plan=dict(views=views,bundle={name:SIZES[name] for name in views},signature={})
    for name in views:
        for sec,n in SECTIONS.items():
            tab=model(name).inputs(sec)
            if set(tab)!=set(range(n)):
                raise ValueError(f'Unexpected source count in {name}/{sec}')
            plan['signature'][name+'/'+sec]=fingerprint(tab)
    path=queue/'plan.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Choose a new workspace for a changed optical release')
    write(path,plan)
    print('Prepared',len(list(jobs(plan))),'bundles',len(views)*sum(SECTIONS.values()),'images')


def inputs(plan,name,sec):
    tab=model(name).inputs(sec)
    if fingerprint(tab)!=plan['signature'][name+'/'+sec]:
        raise ValueError(f'Input release changed during processing of {name}/{sec}')
    return tab


def valid(m,folder,todo,table):
    path=folder/'lotus-render.json'
    rows=read(path) if path.exists() else {}
    return {i:rows[png(i)] for i in todo if m.correct_image(folder/png(i),rows.get(png(i),{}),i,table)}


def work_env(view,folder):
    return dict(os.environ,**{'NAIWA_'+view.upper()+'_WORK':str(folder)})


def run_blender(args,script,env,options=()):
    cmd=[args.blender,'-b','--factory-startup','-t',str(args.threads),'--python-exit-code','1','-P',str(ROOT/script)]
    if options:
        cmd.extend(['--',*map(str,options)])
    return subprocess.run(cmd,env=env,cwd=ROOT).returncode


def worker(args,plan):
    tables={}
    completed=0
    for name,sec,ids,task in jobs(plan):
        if name not in args.views:
            continue
        folder=args.queue/task
        if (folder/'ready.json').exists():
            continue
        if time.time()+args.reserve>=int(os.environ.get('SLURM_JOB_END_TIME','9999999999')):
            break
        with try_claim(folder) as got:
            if not got or (folder/'ready.json').exists():
                continue
            if (name,sec) not in tables:
                tables[name,sec]=inputs(plan,name,sec)
            table=tables[name,sec]
            m=model(name)
            target=folder/sec
            target.mkdir(exist_ok=True)
            write(folder/'job.json',dict(worker=os.environ.get('SLURM_JOB_ID','local'),
                                         host=os.uname().nodename,frames=ids,time=time.time()))
            for attempt in range(3):
                rows=valid(m,target,ids,table)
                todo=[i for i in ids if i not in rows]
                if not todo:
                    break
                if attempt==2:
                    raise RuntimeError(f'Cannot complete {task}: {todo}')
                print('Drawing',task,todo,flush=True)
                rc=run_blender(args,f'rendering/render_{name}.py',work_env(name,folder),
                               ['--section',sec,'--frames',*todo])
                if rc:
                    print('Blender exited',rc,'for',task,flush=True)
                    if attempt:
                        raise RuntimeError(f'Blender failed twice on {task}, last exit code {rc}')
            write(folder/'ready.json',dict(frames=ids,sha256={i:r['png_sha256'] for i,r in rows.items()}))
            completed+=1
            print('Ready',task,flush=True)
        if args.limit and completed>=args.limit:
            break
    print('Released worker after',completed,'bundles',flush=True)


def report(queue,plan):
    for name in plan['views']:
        n=0
        for view,sec,ids,task in jobs(plan):
            if view!=name:
                continue
            path=queue/task
            if (path/'ready.json').exists():
                n+=len(ids)
            elif (path/sec/'lotus-render.json').exists():
                n+=len(set(read(path/sec/'lotus-render.json'))&{png(i) for i in ids})
        print(name,n,'/',sum(SECTIONS.values()),'recorded. Assembly rechecks every picture.')


def assemble(args,plan,view):
    if view not in plan['views']:
        raise ValueError('View absent from queue')
    folder=args.queue/'assembled'/view
    m=model(view)
    for sec,count in SECTIONS.items():
        tab=inputs(plan,view,sec)
        out=folder/sec
        out.mkdir(exist_ok=True,parents=True)
        combined={}
        for name,section,ids,task in jobs(plan):
            if view!=name or section!=sec:
                continue
            unit=args.queue/task
            ready=read(unit/'ready.json')
            rows=valid(m,unit/sec,ids,tab)
            if set(rows)!=set(ids) or ready['frames']!=ids:
                raise ValueError(f'Incomplete bundle {task}')
            for i,r in rows.items():
                label=png(i)
                if label in combined or r['png_sha256']!=ready['sha256'][str(i)]:
                    raise ValueError(f'Duplicate or changed picture in {task}')
                dest=out/label
                src=unit/sec/label
                if dest.exists():
                    if sha(dest)!=r['png_sha256']:
                        raise ValueError(f'Previous merge in {dest} has different content')
                else:
                    os.link(src,dest)
                combined[label]=r
        if len(combined)!=count:
            raise ValueError(f'Expected {count} pictures in {view}/{sec}')
        write(out/'lotus-render.json',dict(sorted(combined.items())))
    env=work_env(view,folder)
    if run_blender(args,'film/encode_'+view+'.py',env):
        raise RuntimeError(f'Encoding failed: {view}')
    verified=ROOT/'results'/(view+'_inputs')
    verified.mkdir(parents=True,exist_ok=True)
    for sec in SECTIONS:
        src=folder/sec/'lotus-render.json'
        write(verified/(sec+'.json'),read(src))
        if sha(verified/(sec+'.json'))!=sha(src):
            raise ValueError('The returned input log was modified')
    movie=ROOT/f'Naiwa_Lotus_Buoyant_{VIEWS[view]}.mp4'
    proof=read(ROOT/'results'/f'{view}_playback.json')
    if sha(movie)!=proof['sha256'] or proof['decoded_frames']!=468:
        raise ValueError('Playback validation failed')
    if view=='fixed_side':
        from film.publish_view import fixed_receipt
        fixed_receipt()
    print('Verified',movie,proof['sha256'],min(proof['psnr_db_by_frame']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','worker','status','assemble'])
    p.add_argument('--views',nargs='+',choices=VIEWS,default=None)
    p.add_argument('--queue',type=Path,required=True)
    p.add_argument('--blender',default=os.environ.get('BLENDER','blender'))
    p.add_argument('--threads',type=int,default=int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--reserve',type=int,default=1200)
    a=p.parse_args()
    a.queue=a.queue.resolve()
    if a.command=='prepare':
        prepare(a.queue,a.views or ['showcase'])
    else:
        plan=read(a.queue/'plan.json')
        a.views=a.views or plan['views']
        if a.command=='worker':
            worker(a,plan)
        elif a.command=='assemble':
            for view in a.views:
                assemble(a,plan,view)
        else:
            report(a.queue,plan)
