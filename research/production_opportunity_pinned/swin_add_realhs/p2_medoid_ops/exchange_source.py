"""Queue-owner only atomic Medoid source exchange; default is dry-run."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=Path.home()/'projects/mmd'
Q=ROOT/'runs/ops/training-queue'
OLD=ROOT/'runs/production/p2-medoid-lb-realhs-20261218a-after-json-recovery'
NEW=ROOT/'runs/production/p2-medoid-lb-realhs-20261218a-after-json-recovery-release-candidate'
STOP=Q/'l-e10-boundary-stop-20261219a-v3/terminal.json'
WATCHER='790d71306c192599d95f22cc389fd4360ab18e10743d2a221cb28a5d1cbecca8'
ID=OLD.name
SPEC='59f1136e9e80f6aadcfc1ca9d148595e1585764e047e95de2495b3ebdbd3ee73'
OLD_READY='788a2690a88893d9ddcb8c156b346a01783cace3c8a428b3e6645ac0fede5916'
NEW_READY='f5662be17bdc668b72c9f06bb73fbc2995e3a5fec96fa81b28c8f726f80a7c19'
OLD_REV='83c07d509425b0a564e053e946c10b4e3f6b04a5'
NEW_REV='b1a51c27478c0e21a0dc15b58e66a55f0732d24e'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect(d,ready_sha,rev):
    if d.is_symlink() or not d.is_dir():
        raise ValueError('invalid source directory')
    before=d.stat()
    ready=d/'ready.json'
    if ready.is_symlink() or sha(ready)!=ready_sha:
        raise ValueError('wrong ready identity')
    spec=json.loads(ready.read_bytes())
    if spec['source']!=rev or set(p.name for p in d.iterdir()) != {*spec['files'],'ready.json'}:
        raise ValueError('wrong source revision or content set')
    for n,h in spec['files'].items():
        f=d/n
        if n!=Path(n).name or not f.is_file() or f.is_symlink() or sha(f)!=h:
            raise ValueError('wrong source checksum or path')
    return before


def exchange(a,b):
    c=ctypes.CDLL(None,use_errno=True)
    fn=c.renameat2
    fn.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    fn.restype=ctypes.c_int
    if fn(-100,os.fsencode(a),-100,os.fsencode(b),2)!=0:
        e=ctypes.get_errno();raise OSError(e,os.strerror(e))


def durable_parent(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def guard(q,spec,*,attempt,claimed):
    ts=q['tasks']; rows=[r for r in ts if r['spec']['id']==ID]
    if len(rows)!=1 or ts[173] is not rows[0] or rows[0]['spec']!=spec:
        raise ValueError('not original #174 with exact original static spec')
    r=rows[0]
    blockers=[]
    if not q['paused'] or not q['pause_policy']['manual']:
        blockers.append('queue is not genuinely owner-paused')
    if q.get('release_fence') or any(t['status']=='running' for t in ts):
        blockers.append('active/draining queue lease')
    if (r['status']!='queued' or r.get('pid') or r.get('run_token')
        or r.get('attempt_start_ns') or r.get('stage',0)!=0 or attempt or claimed):
        blockers.append('Medoid already claimed/invoked or not exact queued first stage')
    return blockers


def work(do,stop_sha):
    with (Q/'control.lock').open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=OLD/'fifo-spec.json'
        if sha(p)!=SPEC:raise ValueError('wrong original spec hash')
        q=json.loads((Q/'state.json').read_bytes()); spec=json.loads(p.read_bytes())
        a,b=OLD/'source',NEW/'source'
        before_a=inspect(a,OLD_READY,OLD_REV);before_b=inspect(b,NEW_READY,NEW_REV)
        if before_a.st_dev!=before_b.st_dev or a.samefile(b):
            raise ValueError('both staging trees must be distinct and on the same filesystem')
        attempt=any((OLD/k).exists() for k in ('invoked','attempt','runclaim','service.json','complete.json'))
        logs=OLD/'fifo'
        claimed=logs.is_symlink() or (logs.exists() and (not logs.is_dir() or any(logs.iterdir())))
        waits=guard(q,spec,attempt=attempt,claimed=claimed)
        snap=dict(id=ID,slot=174,no_write=not do,blocked=waits,source_inode=before_a.st_ino,
                  staged_inode=before_b.st_ino,old_ready=OLD_READY,new_ready=NEW_READY,spec=SPEC)
        if not do:
            print(json.dumps(dict(outcome='DRY_RUN_NO_WRITE',**snap),indent=2));return
        if waits:raise ValueError(waits)
        if not stop_sha or sha(STOP)!=stop_sha or sha(STOP.with_name('e10_boundary_watch_v3.py'))!=WATCHER:
            raise ValueError('operator must supply pinned current watcher proof of the genuine E10 boundary')
        proof=json.loads(STOP.read_bytes())
        v=proof['verification']
        if (proof['outcome']!='E10_VERIFIED_ORIGINAL_PAUSE_REQUESTED_PENDING_ACTUAL_DRAIN'
            or proof['manual_paused_readback'] is not True or proof['no_e11_start_seen'] is not True
            or (v['epoch'],v['absolute_updates'])!=(10,7000) or not v['sha256'] or v['bytes']<=0):
            raise ValueError('not independently verified exact E10 pause')
        # Only now, while holding the original queue control lock without
        # changing its state file. Preserve the whole old source at NEW/source.
        exchange(a,b)
        try:
            durable_parent(a.parent)
            durable_parent(b.parent)
            after_a=inspect(a,NEW_READY,NEW_REV);after_b=inspect(b,OLD_READY,OLD_REV)
            if after_a.st_ino!=before_b.st_ino or after_b.st_ino!=before_a.st_ino or sha(p)!=SPEC:
                raise ValueError('post-exchange identity check')
        except BaseException:
            exchange(a,b)
            durable_parent(a.parent);durable_parent(b.parent)
            inspect(a,OLD_READY,OLD_REV);inspect(b,NEW_READY,NEW_REV)
            raise
        print(json.dumps(dict(outcome='EXACT_SOURCE_EXCHANGED_OLD_PRESERVED_QUEUE_UNCHANGED',
                              e10_terminal_sha=stop_sha,**snap),indent=2))


def test():
    with TemporaryDirectory() as tmp:
        base=Path(tmp);a=base/'a';b=base/'b';a.mkdir();b.mkdir()
        (a/'x').write_text('old');(b/'y').write_text('new')
        exchange(a,b)
        if (a/'y').read_text()!='new' or (b/'x').read_text()!='old':
            raise ValueError('exchange did not preserve both sides')
        exchange(a,b)
        assert (a/'x').read_text()=='old' and (b/'y').read_text()=='new'
    spec={'id':ID}
    q=dict(paused=True,pause_policy={'manual':True},
           tasks=[{'spec':{'id':str(i)},'status':'done'} for i in range(173)]+[{'spec':spec,'status':'queued','stage':0}])
    assert not guard(q,spec,attempt=False,claimed=False)
    assert guard(q,spec,attempt=True,claimed=False)
    assert guard(q,spec,attempt=False,claimed=True)
    assert guard({**q,'paused':False},spec,attempt=False,claimed=False)
    assert guard({**q,'release_fence':dict(id='running')},spec,attempt=False,claimed=False)
    print('PASS: exact atomic Linux directory exchange and rollback fixture; every claimed/unpaused case refused')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    which=parser.add_mutually_exclusive_group()
    which.add_argument('--fixture',action='store_true')
    which.add_argument('--apply',action='store_true')
    parser.add_argument('--e10-terminal-sha')
    arg=parser.parse_args()
    if arg.fixture:test()
    else:work(arg.apply,arg.e10_terminal_sha)
