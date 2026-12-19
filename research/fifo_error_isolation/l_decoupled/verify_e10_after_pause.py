"""CPU-only, read-only validation of the real E10 compact after proven drain."""
import argparse,fcntl,os,stat,sys,time
from pathlib import Path

import e10_boundary_watch_v3 as W
from verify_full_milestone import durable_new

def held_and_drained(q):
    assert q['paused'] is q['pause_policy']['manual'] is True
    assert q['pause_policy']['system'] is None, 'a safety pause is not independent drain proof'
    assert not q.get('release_fence') and W.actual_runner(q) is None
    old,=[r for r in q['tasks'] if r['spec']['id']==W.OLD]
    assert old['status'] in {'failed','done','interrupted','queued'} and old.get('pid') is None
    proof=old['release_proof']
    assert proof['safe'] is True and not proof['gpu']['compute_apps']
    return {'status':old['status'],'task_outcome':old.get('task_outcome'),'actual_queue_release':True}

def verify(require_drain,*,root=W.ROOT,watch=W.D):
    t=watch/'terminal.json';v=watch/'verified-e10.json'
    exact_watcher_input=dict(terminal_sha256=W.file_hash(t)[0],proof_sha256=W.file_hash(v)[0])
    terminal=W.read(t);m=W.read(v)
    assert terminal['outcome']=='E10_VERIFIED_ORIGINAL_PAUSE_REQUESTED_PENDING_ACTUAL_DRAIN'
    assert terminal['manual_paused_readback'] is terminal['no_e11_start_seen'] is True
    assert terminal['verification']==m and (m['epoch'],m['absolute_updates'])==(10,7000)
    work=root/'runs/research'/W.OLD
    W.check_active(work)
    native=work/'epoch-10';fit=(native/'train').resolve(strict=True)
    assert fit in tuple(native/f'fit-attempt-{a}' for a in (0,1))
    p=fit/'epoch-10-compact.ckpt';assert Path(m['checkpoint'])==p
    sid=p.stat(follow_symlinks=False)
    assert stat.S_ISREG(sid.st_mode) and (sid.st_ino,sid.st_size)==(m['inode'],m['bytes'])
    method=work/'code';rfile=work/'release.json';r=W.read(rfile)
    assert W.file_hash(rfile)[0]==W.RELEASE
    assert all(W.file_hash(method/k)[0]==v for k,v in r['files'].items())
    slot=int(fit.name.rsplit('-',1)[1]);claim=W.read(native/f'attempt-{slot}.claim.json')
    c=W.read(fit/'complete-authenticated.json')
    step=W.read(fit/'segment-terminal.json')
    rr=W.read(native/f'attempt-{slot}.result.json')
    assert rr['kind']=='COMPLETE' and claim['unit']==m['fit_unit'] and c['invocation']==m['formal_worker_invocation']
    assert W.verify_train(step,c,claim,rr['actual'])==m['sha256']
    marker=native/'recovery-rolling/update-000000007000.seal.json'
    previous=W.file_hash(marker)[0];s=W.read(marker)
    raw,sha,size=W.validate_seal(s)
    assert (sha,size)==(m['sha256'],m['bytes']) and os.path.samefile(p,marker.parent/raw)
    assert W.read(work/'run-claim.json')['e6_sha256']==W.E6
    require_drain(claim['unit'],c['invocation'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,str(method))
    import torch
    torch.set_num_threads(1)
    import worker,recovery
    assert Path(worker.__file__).parent==Path(recovery.__file__).parent==method
    assert not torch.cuda.is_initialized()
    ctx={'identity':claim['run'],'parent_e6_sha256':W.E6}
    opened=recovery.pinned_bytes(p,lambda f:worker.inspect_checkpoint(f,ctx,torch),recovery.Identity(**claim['run']))
    assert opened['witness']==s['witness']
    assert opened['sha256']==sha and opened['bytes']==size
    assert opened['witness']['cursor']=={'update':7000,'next_epoch':11,'next_microbatch':0}
    assert W.stamp(p.stat(follow_symlinks=False))==W.stamp(sid)
    assert W.file_hash(marker)[0]==previous and W.file_hash(t)[0]==exact_watcher_input['terminal_sha256']
    assert not torch.cuda.is_initialized()
    proof=require_drain(claim['unit'],c['invocation'])
    W.check_active(work)
    return dict(outcome='E10_INDEPENDENT_CPU_TORCH_REOPEN_AFTER_MANUAL_PAUSE',checkpoint=str(p),
      inode=sid.st_ino,checkpoint_source_untouched=True,actual_mmap='CPU weights_only=True; no CUDA context',
      field_scope='native worker: clock, 356 AdamW states, LR, data cursor, RNG, exact digest/parent',
      checkpoint_validation=opened,watcher_inputs=exact_watcher_input,actual_safe_drain=proof)

def real_drain(unit,invocation):
    q=held_and_drained(W.read(W.Q/'state.json'))
    live=W.process_terminated(unit,invocation)
    d=W.release_ok()
    # Check lock availability without retaining it during mmap/inspections.
    with os.fdopen(os.open(W.GPU,os.O_RDONLY | os.O_NOFOLLOW),'rb') as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(f,fcntl.LOCK_UN)
    return q|dict(fit_unit_live=live,idle_driver_mib=d,canonical_exclusive_gpu_lease_absent=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('receipt',type=Path)
    z=a.parse_args()
    assert z.receipt.parent==Path(__file__).resolve().parent and not z.receipt.exists()
    avail=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    assert avail>=3*1024*1024,'no simultaneous CPU verification memory headroom'
    start=time.monotonic()
    result=verify(real_drain)
    durable_new(z.receipt,result|{'elapsed_s':time.monotonic()-start})
