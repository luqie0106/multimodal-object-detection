"""Immutable owner request and authenticated checkpoint boundary disposition.

This module never writes a GPU queue, starts a job, grants new compute, or
turns owner interruption into an OOM. Its filesystem writer writes only a
small command or attempt output receipt through the already-pinned helpers.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from dataclasses import asdict

SCOPE='mmd-owner-epoch-hold-v1'
OUTCOME='STOPPED_AFTER_OWNER_EPOCH_BOUNDARY'
WORKER='mmd-worker-owner-epoch-hold-v1'
CLAIM_FIELDS={'scope','owner_authorization','task_id','recipe_sha256','run_token',
              'request_nonce','target_epoch'}
HEX64=re.compile(r'[a-f0-9]{64}\Z')
HEX32=re.compile(r'[a-f0-9]{32}\Z')
OWNER=re.compile(r'Sentinel_[a-f0-9]{32}\Z')

class RejectedRequest(ValueError):pass

class CompletedHold(Exception):
    def __init__(self,receipt):
        self.receipt=receipt
        super().__init__(f"Owner intentionally stopped after checkpoint epoch {receipt['epoch']}")

def need(ok,why):
    if not ok:raise RejectedRequest(why)

def fields(s):
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def strict_pairs(pairs):
    d={}
    for k,v in pairs:
        need(k not in d,'duplicate JSON field')
        d[k]=v
    return d

def reject_constant(x):raise RejectedRequest('non-finite JSON constant '+x)

def read_request(path):
    try:fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    except FileNotFoundError:return None
    with os.fdopen(fd,'rb') as f:
        a=os.fstat(f.fileno())
        need(stat.S_ISREG(a.st_mode) and a.st_uid==os.geteuid() and a.st_mode & 0o077==0
             and 1<=a.st_size<=4096,'owner command path/permissions/size')
        b=f.read(4097)
        need(len(b)==a.st_size and fields(a)==fields(os.fstat(f.fileno()))==fields(path.stat(follow_symlinks=False)),
             'owner command file changed during read')
    j=json.loads(b,object_pairs_hook=strict_pairs,parse_constant=reject_constant)
    need(isinstance(j,dict) and set(j)==CLAIM_FIELDS,'owner command schema')
    return j,hashlib.sha256(b).hexdigest()

def decision(path,*,task_id,recipe_sha256,run_token,source_epoch,completed_epoch,limit=24):
    v=read_request(path)
    if v is None:return None
    r,digest=v
    need(r['scope']==SCOPE and r['task_id']==task_id and r['recipe_sha256']==recipe_sha256
         and r['run_token']==run_token,'foreign task, recipe or execution token')
    for k,pattern in (('owner_authorization',OWNER),('recipe_sha256',HEX64),
                      ('run_token',HEX32),('request_nonce',HEX32)):
        need(isinstance(r[k],str) and pattern.fullmatch(r[k]),'invalid '+k)
    e=r['target_epoch']
    need(type(e) is int and source_epoch<e<=limit,'target not in remaining epoch range')
    need(e>=completed_epoch,'target boundary already passed; no substitute stop')
    return (r,digest) if e==completed_epoch else None

def seal_worker_hold(*,command,marker,fit_path,epoch,claim,identity,invocation,inspect,rec):
    """Called from the training loop *before* constructing another epoch."""
    req,rs=command
    seal=rec.read(marker)
    src=marker.parent/seal['payload']
    native=fit_path/f'epoch-{epoch:02d}-compact.ckpt'
    if not native.exists():
        os.link(src,native)
        rec.fsync_parent(fit_path)
    need(os.path.samefile(src,native),'owner stop compact is not same sealed inode')
    opened=rec.pinned_bytes(native,inspect,identity)
    cursor={'update':epoch*700,'next_epoch':epoch+1,'next_microbatch':0}
    need(opened['witness']==seal['witness'] and opened['witness']['cursor']==cursor
         and opened['sha256']==seal['sha256'] and opened['bytes']==seal['bytes'],
         'selected protected compact failed native readback')
    return dict(schema=WORKER,run=asdict(identity),attempt=claim['attempt'],
       nonce=claim['nonce'],invocation=invocation,outcome=OUTCOME,epoch=epoch,
       absolute_update=cursor['update'],next_epoch=cursor['next_epoch'],request_sha256=rs,
       request=req,compact_sha256=opened['sha256'],checkpoint=str(native),
       checkpoint_bytes=opened['bytes'],witness=opened['witness'],next_eval_authorized=False,
       no_next_update=True,no_auto_resume=True)

def bind_child_hold(x,*,claim,identity,invocation):
    return (isinstance(x,dict) and x.get('schema')==WORKER and x.get('outcome')==OUTCOME
        and x.get('run')==asdict(identity) and x.get('nonce')==claim['nonce']
        and x.get('attempt')==claim['attempt'] and x.get('invocation')==invocation
        and type(x.get('epoch')) is int and 7<=x['epoch']<=24
        and x.get('absolute_update')==x['epoch']*700<=identity.updates
        and x.get('next_epoch')==x['epoch']+1 and x.get('no_next_update') is True
        and x.get('no_auto_resume') is True and x.get('next_eval_authorized') is False
        and isinstance(x.get('compact_sha256'),str) and HEX64.fullmatch(x['compact_sha256']) is not None)

def require_existing_source(hold,pin):
    """A fresh signed task-scoped permit binds the exact earlier durable hold."""
    need(hold['outcome']==OUTCOME and pin['owner_activation']!=hold['request']['owner_authorization'],
         'a hold is not authorization to start another attempt')
    need(hold['no_next_update'] is hold['no_auto_resume'] is True and
         pin['epoch']==hold['epoch'] and pin['absolute_updates']==hold['absolute_update']==
         700*pin['epoch'] and pin['compact_sha256']==hold['compact_sha256'] and
         pin['compact_checkpoint']==hold['checkpoint'],'wrong cold resume compact/cursor')

FAMILY=re.compile(r'astra-codino-l-e24-continue-20261218a-(?:order-r1|decoupled-r(?:[2-9]|[1-9][0-9]+))\Z')

def is_continuation_id(v):
    return isinstance(v,str) and FAMILY.fullmatch(v) is not None and not v.endswith('-order-r1')

def owned_compact(path,work_root):
    # Pinned canonical resolved paths; no large tree scan and no arbitrary file.
    if not path.is_absolute():return False
    try:sub=path.relative_to(work_root).parts
    except ValueError:return False
    return (len(sub)==4 and FAMILY.fullmatch(sub[0]) is not None and
            re.fullmatch(r'epoch-(?:10|20|24)',sub[1]) is not None and
            re.fullmatch(r'fit-attempt-[01]',sub[2]) is not None and
            re.fullmatch(r'epoch-(?:0[7-9]|1[0-9]|2[0-4])-compact[.]ckpt',sub[3]) is not None)

def recoverable_epoch(*,base,epoch,source,source_sha,checkpoint_directory,inspect,rec,identity):
    """After real release, promote only the latest durable marker from this fit.

    Ignore interrupted private temporary files. If a genuinely committed
    latest marker fails reread, stop for reconciliation; never silently step
    over a damaged authenticated result. Fall back to the initial source only
    when no newer complete marker exists.
    """
    marks=[]
    rolling=Path(checkpoint_directory)
    for p in rolling.glob('update-*.seal.json'):
        m=re.fullmatch(r'update-([0-9]{12})[.]seal[.]json',p.name)
        need(m is not None,'unrecognized complete marker')
        u=int(m[1]);need(u%700==0 and base<=u<=identity.updates,'marker outside admitted epoch')
        marks.append((u,p))
    if marks:
        u,mark=max(marks)
        s=rec.read(mark)
        need(s['payload']==f'update-{u:012d}.ckpt','committed marker/non-epoch payload mismatch')
        origin=rolling/s['payload']
        step=u//700
        hold_path=epoch/f'epoch-{step:02d}-compact.ckpt'
        if not hold_path.exists():
            os.link(origin,hold_path)
            rec.fsync_parent(hold_path.parent)
        need(os.path.samefile(hold_path,origin),'conflicting immutable recovery link')
        opened=rec.pinned_bytes(hold_path,inspect,identity)
        need(opened['witness']==s['witness'] and opened['sha256']==s['sha256'] and
             opened['witness']['cursor']=={'update':u,'next_epoch':step+1,'next_microbatch':0},
             'independent recovery read differs from sealed preceding epoch')
        origin=hold_path
    else:
        u=base;step=u//700;origin=Path(source)
        opened=rec.pinned_bytes(origin,inspect,identity)
        need(opened['witness']['cursor']=={'update':u,'next_epoch':step+1,'next_microbatch':0}
             and opened['sha256']==source_sha,'initial approved continuation was not the latest original complete epoch')
    return dict(disposition='VERIFIED_LAST_COMPLETE_NOT_RESTARTED',epoch=step,absolute_update=u,
        checkpoint=str(origin),compact_sha256=opened['sha256'],checkpoint_bytes=opened['bytes'],
        witness=opened['witness'],no_next_update_claim=False,no_auto_resume=True)

def prior_debit(closed,scope):
    normal={k:closed[k] for k in ('charged_wall_s','charged_train_and_publisher_gpu_lock_s','charged_cpu_s')}
    if scope=='L_OWNER_AUTHORIZED_RESUME_FROM_RELEASED_R1_E7':
        need(closed['outcome']=='EXTENSION_STOP' and closed['verified_gpu_release'] is True,
             'old explicit sidecar stop requires real safe native outer terminal')
        # R1's inner phase accounting exits early on an externally requested
        # stop. Debit the entire measured native GPU lease as training; retain
        # conservative outer CPU charge. Never carry the ~0.3 s submeter.
        normal['charged_train_and_publisher_gpu_lock_s']=max(normal['charged_train_and_publisher_gpu_lock_s'],
                                                           normal['charged_wall_s'])
    return normal

def reached_before_typed_retry(path,*,task_id,recipe_sha256,run_token,source_epoch,selected_epoch):
    """Never enter the next unsealed step when a valid owner request has
    already reached its durable goal at the automatic typed-retry boundary."""
    try:
        d=read_request(path)
        if d is None:return False
        e=d[0].get('target_epoch')
        if type(e) is not int or e>selected_epoch:return False
        return decision(path,task_id=task_id,recipe_sha256=recipe_sha256,run_token=run_token,
                        source_epoch=source_epoch,completed_epoch=e) is not None
    except (ValueError,OSError):
        return False
