"""Reference atomic I/O and read-only check of an actual training-entry witness.

Not imported by any live trainer. This module never starts training or a queue.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

KEYS=('raw_model','optimizer','scheduler','scaler','ema','rng','sampler','identity')
WITNESS='mmd-epoch-checkpoint-admission-v1'


def sync_directory(directory):
    fd=os.open(directory,os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
    try:os.fsync(fd)
    finally:os.close(fd)


def atomic_latest(directory, epoch, milestone, serialize, verify):
    """Serialize into same FS. Keep previous last unless this save is complete.

    serialize(file) must write the real full training-state payload.
    verify(tmp_path) must check the genuine trainer's format and boundaries.
    Caller holds its already-existing exclusive writer authorization/lease.
    Only a canonical ckpt and an optional immutable epoch ckpt are visible.
    """
    directory=Path(directory)
    if not isinstance(epoch,int) or epoch<=0:raise ValueError('invalid epoch boundary')
    dst=directory/'latest.ckpt'
    fixed=directory/f'epoch-{epoch:03d}.ckpt'
    fd,raw=tempfile.mkstemp(prefix='.latest-',suffix='.partial',dir=directory)
    p=Path(raw)
    try:
        with os.fdopen(fd,'wb') as handle:
            serialize(handle)
            handle.flush();os.fsync(handle.fileno())
        verify(p)
        if milestone:
            # link, not replace: episode files are immutable. A crash between
            # this and replace can leave an extra valid epoch, not a torn last.
            os.link(p,fixed)
            sync_directory(directory)
        os.replace(p,dst)
        sync_directory(directory)
        return dst
    finally:
        p.unlink(missing_ok=True)


def sha(path):
    x=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):x.update(b)
    return x.hexdigest()


def check_manifest(root, witness, planned_id):
    """Validate a real receipt, not a synthetic test or an inference checkpoint."""
    root=Path(root).resolve()
    if witness['schema']!=WITNESS or witness['task_id']!=planned_id or witness['synthetic']:
        raise ValueError('real admission witness of exact planned task required')
    if witness['kind']!='detector_training':
        raise ValueError('only for real detector epoch train/resume')
    def pinned(record):
        p=(root/record['path']).resolve()
        if not p.is_relative_to(root) or sha(p)!=record['sha256']:
            raise ValueError('bound local file mismatch: '+str(p))
    pinned(witness['queue_spec'])
    for binding in witness['sources']:
        pinned(binding)
    for binding in witness['configuration']:
        pinned(binding)
    if not witness['sources'] or not witness['configuration']:
        raise ValueError('actual entry or configuration unbound')
    s=witness['save']
    if (s['cadence']!='completed_epoch' or not s['same_filesystem_atomic'] or not s['file_fsync']
        or not s['directory_fsync'] or not s['last_preserved_on_fault'] or not s['milestone_no_overwrite']):
        raise ValueError('writer lacks rolling atomic durability')
    if sorted(set(s['marked_epochs']))!=s['marked_epochs'] or not s['marked_epochs']:
        raise ValueError('important archive schedule not bound')
    if set(s['fingerprint'])!=set(KEYS):
        raise ValueError('checkpoint state incomplete')
    for k,v in s['fingerprint'].items():
        if v=='disabled':
            if k not in ('scaler','ema') or witness['effective_feature_mode'][k]!='disabled':
                raise ValueError('missing active state '+k)
        elif not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):
            raise ValueError('no content witness for '+k)
    src=s['checkpoint_manifest']
    pinned(src)
    z=witness['cold_restore']
    if not z['separate_process'] or z['pid']==s['pid'] or not z['same_trainer_entry']:
        raise ValueError('no independently reloaded real program')
    if z['checkpoint_sha256']!=src['sha256'] or z['fingerprint']!=s['fingerprint'] or z['restored_counters']!=s['counters']:
        raise ValueError('state identity or counters changed')
    c=s['counters']
    for k in ('epoch','optimizer_updates','scheduler_cursor','next_epoch','next_microbatch'):
        if type(c.get(k)) is not int or c[k]<0:
            raise ValueError('missing/invalid real counter '+k)
    if c['next_epoch']!=c['epoch']+1 or c['next_microbatch']!=0 or not s['accumulation_boundary_resolved']:
        raise ValueError('resume not at a supported epoch boundary')
    lr0,lr1=s['expected_next_lr_by_group'],z['observed_first_lr_by_group']
    if set(lr0)!=set(lr1) or not lr0 or any(not math.isfinite(lr0[k]) or not math.isfinite(lr1[k]) or
       not math.isclose(lr0[k],lr1[k],rel_tol=1e-8,abs_tol=1e-13) for k in lr0):
        raise ValueError('wrong next real update learning rate')
    if z['successful_probe_optimizer_delta']!=1:
        raise ValueError('no demonstrated successful next optimization step')
    if not z['inference_export_separate'] or not z['source_parent_unchanged']:
        raise ValueError('inference/training or source identity not isolated')
    return dict(outcome='STRUCTURAL_ADMISSION_WITNESS_VERIFIED',task_id=planned_id,
                sources=len(witness['sources']),marked_epochs=s['marked_epochs'],
                last_verified_optimizer_updates=c['optimizer_updates'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--witness',required=True,type=Path)
    cli.add_argument('--task-id',required=True)
    a=cli.parse_args()
    print(json.dumps(check_manifest(a.root,json.loads(a.witness.read_text()),a.task_id),sort_keys=True))
