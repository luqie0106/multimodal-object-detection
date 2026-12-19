"""Single frozen L control CLI; no process kill, auto-retry or queue unpause.

Source comes in an explicitly authorized immutable permit, not a selected
newest glob. Build with prepare_bundle, then seal-start/seal-resume, then
explicitly enqueue that same sealed attempt through the original worker.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import owner_epoch_hold as P

ROOT=Path('/home/luqie/projects/mmd')
RUN=Path(__file__).resolve().parent.parent
Q=ROOT/'runs/ops/training-queue'
E6=ROOT/'runs/research/astra-codino-swinl-source-preserved-20261218a/checkpoint-inode-10498050.ckpt'
E6SHA='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'

def read(p):return json.loads(p.read_bytes())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def put(p,d):
    g=p.with_suffix('.pending')
    with g.open('x') as f:
        json.dump(d,f,allow_nan=False,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(g,p);g.unlink()
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def exact_running(queue,run_id):
    a=[x for x in queue['tasks'] if x['status']=='running']
    assert len(a)==1 and a[0]['spec']['id']==run_id
    r=a[0];f=queue['release_fence']
    assert f['id']==run_id and f['gpu'] is True and f['token']==r['run_token']
    assert P.HEX32.fullmatch(r['run_token'])
    return r

def progress_floor(room,source_step):
    v=source_step
    for end in (10,20,24):
        for i in (0,1):
            f=room/f'epoch-{end:02d}'/f'fit-attempt-{i}'/'progress.jsonl'
            if not f.is_file():continue
            with f.open('rb') as s:
                s.seek(max(0,os.fstat(s.fileno()).st_size-65536))
                data=s.read()
            for line in reversed(data.splitlines(keepends=True)):
                if line.endswith(b'\n'):
                    try:j=json.loads(line)
                    except ValueError:continue
                    v=max(v,j['update']);break
    return v

def request_next_epoch(directory,target,approval,queue_path):
    assert P.OWNER.fullmatch(approval)
    proof=directory/'release.json';release=read(proof)
    assert release['epoch_control']==P.SCOPE and directory.name==release['id']
    h=read(directory/'handoff-permit.json')
    r=exact_running(read(queue_path),release['id'])
    assert P.is_continuation_id(release['id'])
    assert (directory/'run-claim.json').is_file() and not (directory/'complete.json').exists()
    current=progress_floor(directory,h['absolute_updates'])
    assert type(target) is int and h['epoch']<target<=24 and target*700>current,'target boundary passed or not remaining'
    command=dict(scope=P.SCOPE,owner_authorization=approval,task_id=release['id'],
       recipe_sha256=digest(proof),run_token=r['run_token'],request_nonce=uuid4().hex,target_epoch=target)
    path=directory/'owner-epoch-hold.json'
    put(path,command)
    return command|{'request_sha256':digest(path),'observed_update_at_install':current,
                     'race_notice':'trainer exact boundary must still acknowledge; no substitute epoch'}

def running_initial(a,room,expected,token,putter):
    if a.get('initial_hold') is None:return
    r=a['initial_hold'];s=a['id'];file=room/'owner-epoch-hold.json'
    command=dict(scope=P.SCOPE,owner_authorization=r['owner_authorization'],task_id=s,
                 recipe_sha256=expected,run_token=token,request_nonce=r['request_nonce'],target_epoch=r['target_epoch'])
    h=read(room/'handoff-permit.json')
    assert P.OWNER.fullmatch(r['owner_authorization']) and P.HEX32.fullmatch(r['request_nonce'])
    assert type(r['target_epoch']) is int and h['epoch']<r['target_epoch']<=24
    putter(file,command)

def validate_bundle(directory,h,resume):
    src=read(directory/'release.INCOMPLETE.json')
    assert directory.name==src['id']==h['new_id'] and P.is_continuation_id(src['id'])
    assert P.OWNER.fullmatch(h['owner_activation'])
    assert all(digest(directory/'code'/f)==x for f,x in src['files'].items())
    assert src['owner_activation']=='NOT_AUTHORIZED_TO_START' and src['handoff_permit_sha256'] is None
    legal={'L_OWNER_AUTHORIZED_RESUME_FROM_SEALED_EPOCH_NO_TYPED_RETRY',
           'L_OWNER_AUTHORIZED_RESUME_FROM_RELEASED_R1_E7'} if resume else {
       'L_OWNER_APPROVED_RESUME_COLD_HANDOFF','L_OWNER_AUTHORIZED_EXACT_E6_NEW_CONTINUATION'}
    assert h['scope'] in legal
    assert h['old_id']!=h['new_id'] and 6<=h['epoch']<24 and h['absolute_updates']==h['epoch']*700
    return src

def seal(directory,authorization_file,*,resume):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    h=read(authorization_file)
    src=validate_bundle(directory,h,resume)
    q=read(Q/'state.json')
    assert not any(x['status']=='running' for x in q['tasks']) and not q.get('release_fence')
    assert not q['pause_policy']['system'], 'unreconciled queue/system resources'
    assert not any(x['spec']['id']==src['id'] for x in q['tasks'])
    put(directory/'handoff-permit.json',h)
    a=src|{'owner_activation':h['owner_activation'],'handoff_permit_sha256':digest(directory/'handoff-permit.json'),
           'initial_hold':h.get('initial_hold')}
    put(directory/'release.json',a);r=digest(directory/'release.json')
    subprocess.run([sys.executable,'-Bu',str(directory/'code/dispatch.py'),'preflight',r],
                   cwd=ROOT,check=True,timeout=150)
    spec=dict(id=src['id'],authorized=True,cwd=str(ROOT),directory=str(directory/'fifo'),gpu=True,
              authorization=h['owner_activation'],after=[h['old_id']],
              continuation_contract=dict(ordinal=src['ordinal'],scope='single-native-FIFO-cold-run'),
              terminal_receipt=str(directory/'complete.json'),
              complete_outcomes=['TRAIN_COMPLETE_EVALUATIONS_SETTLED_SEPARATE'],
              stages=[dict(name='swinl_native_approved_epoch_continuation',
                   argv=[sys.executable,'-Bu',str(directory/'code/dispatch.py'),'run',r])])
    put(directory/'fifo-spec.json',spec)
    return dict(outcome='SEALED_APPROVED_NATIVE_QUEUE_SPEC_NOT_ENQUEUED',id=src['id'],
                release_sha256=r,fifo_spec_sha256=digest(directory/'fifo-spec.json'))

def enqueue(directory,grant):
    assert P.OWNER.fullmatch(grant)
    h=read(directory/'handoff-permit.json')
    a=read(directory/'release.json');f=directory/'fifo-spec.json';s=read(f)
    assert h['owner_activation']==a['owner_activation']==s['authorization']==grant
    assert h['new_id']==a['id']==s['id']==directory.name
    assert digest(directory/'handoff-permit.json')==a['handoff_permit_sha256']
    assert s['stages'][0]['argv'][-1]==digest(directory/'release.json')
    assert not (directory/'run-claim.json').exists() and not (directory/'complete.json').exists()
    before=read(Q/'state.json')
    assert not before['pause_policy']['system'],'unreconciled queue/system resources'
    subprocess.run([str(Q/'q'),'add',str(f)],check=True,timeout=10)
    now=read(Q/'state.json');r,=[x for x in now['tasks'] if x['spec']['id']==s['id']]
    assert r['spec']==s
    return dict(id=s['id'],actual_queue_status=r['status'],global_pause_retained=now['paused'],
                no_implicit_queue_unpause=True)

def verify_e6():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path[:0]=[str(RUN/'code/base')]
    import torch
    import continue_entry as c,formal as f
    from verify_e6_source import pinned_read
    torch.set_num_threads(1)
    d,h,s=pinned_read(E6,E6SHA)
    expected=c.legacy_validate(d,f.config(),c.proposed())
    assert not torch.cuda.is_initialized()
    assert expected['epoch_completed']==6 and expected['update_completed']==4200 and h==E6SHA
    return dict(actual_e6=h,bytes=E6.stat().st_size,inode=E6.stat().st_ino,
         optimizer_slots=len(d['optimizer']['state']),saved_lr=d['optimizer']['param_groups'][0]['lr'],
         python_cpu_cuda_rng_bytes=True,numpy_legacy_present='numpy_rng' in d,
         verified_absolute_next_lr=c.phase_lr(4200,c.proposed()),cuda_initialized=False)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    sub=a.add_subparsers(dest='command',required=True)
    for name in ('seal-start','seal-resume'):
        sub.add_parser(name).add_argument('authorization_file',type=Path)
    cmd=sub.add_parser('request-next-epoch');cmd.add_argument('target',type=int);cmd.add_argument('approval')
    sub.add_parser('enqueue').add_argument('approval')
    sub.add_parser('verify-source')
    z=a.parse_args();os.umask(0o077)
    if z.command in ('seal-start','seal-resume'):
        result=seal(RUN,z.authorization_file,resume=z.command=='seal-resume')
    elif z.command=='request-next-epoch':result=request_next_epoch(RUN,z.target,z.approval,Q/'state.json')
    elif z.command=='enqueue':result=enqueue(RUN,z.approval)
    else:result=verify_e6()
    print(json.dumps(result,allow_nan=False,indent=2))
