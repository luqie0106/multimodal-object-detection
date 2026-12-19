"""Separate CPU Torch validation only after actual owner E7 pause and release."""
import os,sys,time
from pathlib import Path
import e10_boundary_watch_v3 as W
import e7_boundary_watch as G
from verify_e10_after_pause import held_and_drained
from verify_full_milestone import durable_new

def drain():
    import fcntl
    proof=held_and_drained(W.read(W.Q/'state.json'))
    cl=W.read(W.E/'attempt-0.claim.json')
    service=W.process_terminated(cl['unit'],'e72ebb87c02f4f8cb6600c1ddfe5c4d5')
    with os.fdopen(os.open(W.GPU,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB);fcntl.flock(f,fcntl.LOCK_UN)
    return proof|{'fitter':service,'driver_idle_mib':W.release_ok()}

def verify():
    from dataclasses import asdict
    x=W.read(G.DIR/'terminal.json')
    m=W.read(G.DIR/'verified-e7.json')
    assert x['outcome']=='E7_COMPACT_VERIFIED_NATIVE_PAUSE_REQUESTED_PENDING_DRAIN' and x['verification']==m
    assert m['approval']=='Sentinel_bdab2ecef9708191bbb35d6c3a712ad2'
    assert (m['epoch'],m['step'],m['next_epoch'])==(7,4900,8)
    p=G.DIR/'preserved-e7-compact.ckpt';assert Path(m['checkpoint'])==p
    a=p.stat(follow_symlinks=False)
    assert (a.st_ino,a.st_size)==(m['inode'],m['bytes'])
    W.check_active(W.R)
    idle=drain()
    cl=W.read(W.E/'attempt-0.claim.json')
    pin=W.read(W.R/'release.json')
    method=W.R/'code'
    assert W.file_hash(W.R/'release.json')[0]==W.RELEASE
    assert all(W.file_hash(method/k)[0]==v for k,v in pin['files'].items())
    s=W.read(G.MARK)
    raw,sha,n=G.verify_e7(s)
    assert W.file_hash(G.MARK)[0]==m['source_marker_sha256']
    assert (sha,n)==(m['sha256'],m['bytes']) and os.path.samefile(p,G.MARK.parent/raw)
    avail=next(int(q.split()[1]) for q in Path('/proc/meminfo').read_text().splitlines() if q.startswith('MemAvailable:'))
    assert avail>=3*1024*1024 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.path.insert(0,str(method))
    import recovery,worker,torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    identity=recovery.Identity(**cl['run'])
    ctx={'identity':asdict(identity),'parent_e6_sha256':W.E6}
    z=recovery.pinned_bytes(p,lambda f:worker.inspect_checkpoint(f,ctx,torch),identity)
    assert z['sha256']==sha and z['bytes']==n and z['witness']==s['witness']
    assert z['witness']['cursor']=={'update':4900,'next_epoch':8,'next_microbatch':0}
    assert not torch.cuda.is_initialized()
    assert W.stamp(p.stat(follow_symlinks=False))==W.stamp(a)
    actual_latest=G.recorded_step()
    assert actual_latest>=4900 and not (W.E/'recovery-rolling/update-000000005600.seal.json').exists()
    return dict(outcome='E7_OWNER_STOP_AND_INDEPENDENT_CPU_TORCH_REOPEN_VERIFIED',worker=idle,
           final_drained=drain(),checkpoint=str(p),sha256=sha,bytes=n,inode=a.st_ino,
           source_e6_sha256=W.E6,old_run_release_sha256=W.RELEASE,expected_fitter_invocation='e72ebb87c02f4f8cb6600c1ddfe5c4d5',
           native_open_no_cuda=True,optimizer_slots_verified=356,
           checkpoint_validation=z,last_durable_progress_update=actual_latest,
           unsealed_E8_completed_updates_seen_in_log=actual_latest-4900,
           between_step_and_log_one_more_update_cannot_be_excluded=True,
           found_complete_E8_checkpoint=False,no_auto_resume=True)

if __name__=='__main__':
    started=time.monotonic()
    try:
        result=verify()
        durable_new(G.DIR/'e7-independent-cpu-readback.json',result|{'elapsed_s':time.monotonic()-started})
    except Exception as exc:
        durable_new(G.DIR/'e7-independent-cpu-readback-stop.json',dict(outcome='INDEPENDENT_REOPEN_NOT_VERIFIED',reason=repr(exc),never_auto_resumes=True))
        raise
