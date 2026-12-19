"""Bind declared actual terminal receipts to this attempt; never auto-promote wrapper exit."""
import hashlib
import json
import os
from pathlib import Path

GOOD={'COMPLETE','COMPLETED','SUCCESS','PASS','GO','ACCEPTED','PACKAGE_READY','READY',
      'SEALED_C4_TWO','SEALED_DEIM_TWO','DOUBLE_GPU_RESTORE_VERIFIED_NO_FORMAL_TRAINING'}
BAD={'ENGINEERING_STOP','ENGINEERING_FAILURE','FAILED','TIMEOUT','ERROR','RESOURCE_STOP','EXTENSION_PRECONDITION_STOP',
     'NOT_RUN_SHARED_RESOURCE_GUARD','RESOURCE_REFUSED'}
NEG={'SCIENTIFIC_STOP','RESEARCH_STOP','NO_GO','NEGATIVE','STOP'}
KEYS=('outcome','state','result','scientific_verdict','verdict','status')
CODES=('exit_code','exit','returncode','experiment_exit_code','child_exit')
TERMINAL={'done','failed','interrupted','cancelled','skipped','blocked'}

def normalize(x):return str(x).strip().upper().replace('-','_').replace(' ','_')
def assess(receipt,transport=0,expected=()):
    if transport:
        return 'ENGINEERING_FAILURE'
    if not isinstance(receipt,dict):
        return 'EXECUTION_DONE_UNVERIFIED'
    vals={normalize(receipt[k]) for k in KEYS if isinstance(receipt.get(k),str)}
    if any(isinstance(receipt.get(k),int) and receipt[k]!=0 for k in CODES) or vals & BAD:
        return 'ENGINEERING_FAILURE'
    if vals & NEG:
        return 'SCIENTIFIC_STOP'
    if vals & (GOOD | {normalize(x) for x in expected}):
        return 'COMPLETED'
    return 'EXECUTION_DONE_UNVERIFIED'

def terminal_path(spec):
    v=spec.get('terminal_receipt')
    if not v:return None
    p=Path(v)
    return p if p.is_absolute() else Path(spec['directory']).parent/p

def stamp(p):
    if not p:return None
    try:
        s=p.stat()
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    except FileNotFoundError:return None

def fresh(spec,start_ns,prior):
    p=terminal_path(spec)
    if p is None:return None,{'kind':'not_declared'}
    s=stamp(p)
    if s is None:return None,{'kind':'missing','path':str(p)}
    if tuple(prior or ())==s or min(s[-2:])<start_ns:
        return None,{'kind':'stale_or_reused','path':str(p)}
    # Terminal metadata must be small. A large asset, unreadable file or
    # concurrent replacement is not an authoritative terminal result.
    if s[2]>8<<20:return None,{'kind':'unverifiable','path':str(p)}
    try:
        b=p.read_bytes()
        if stamp(p)!=s:raise ValueError('unstable receipt')
        r=json.loads(b)
        if not isinstance(r,dict):raise ValueError('invalid schema')
        return r,{'kind':'fresh','path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'stamp':list(s)}
    except (OSError,ValueError):
        return None,{'kind':'unverifiable','path':str(p)}

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def unmet(task,previous):
    """after is only sequencing. requires_artifacts requires signed output and identity."""
    spec=task['spec']; bank={p['spec']['id']:p for p in previous}
    errors=[]
    for n in spec.get('after',()):
        if n not in bank or bank[n]['status'] not in TERMINAL:
            errors.append({'parent':n,'reason':'not_an_earlier_terminal'})
    for z in spec.get('requires_artifacts',()):
        n=z['task_id'];t=bank.get(n,{})
        m=t.get('formal_terminal',{})
        p=Path(z['path'])
        ok=z.get('accepted_result','COMPLETED')
        # Historical rows do not become verified asset successes by having
        # an old terminal file or a plausible matching wrapper exit.
        if t.get('status')!='done' or t.get('task_outcome')!=ok or m.get('kind')!='fresh':
            errors.append({'parent':n,'path':str(p),'reason':'no_fresh_accepted_parent_terminal'})
            continue
        try:
            receipt=Path(m['path'])
            stamp0=stamp(p);r0=stamp(receipt)
            if (not stamp0 or not p.is_file() or str(p.resolve(strict=True))!=str(p) or
                not r0 or sha_file(receipt)!=m['sha256'] or stamp(receipt)!=r0 or
                sha_file(p)!=z['sha256'] or stamp(p)!=stamp0):
                raise ValueError('pin mismatch')
        except (OSError,ValueError):
            errors.append({'parent':n,'path':str(p),'reason':'artifact_or_receipt_changed_or_missing'})
    return errors
