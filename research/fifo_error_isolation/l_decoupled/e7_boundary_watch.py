"""Dormant alternative for explicit owner-authorized loss of a few E8 updates.

Do not arm alongside E10. The installed R1 remains unmodified. Original
rolling checkpoint has already passed its writer's CPU mmap seal. The owner
must separately authorize replacing the existing E10 policy.
"""
import argparse,os,select,subprocess,time
from pathlib import Path
import e10_boundary_watch_v3 as W
import owner_epoch_hold as H

DIR=W.Q/'l-e7-boundary-stop-20261219a'
MARK=W.E/'recovery-rolling/update-000000004900.seal.json'

def verify_e7(s):
    assert s['schema']=='mmd-safe-recovery-checkpoint-v1'
    assert s['payload']=='update-000000004900.ckpt'
    w=s['witness']
    assert w['identity']==dict(run=W.OLD+'-e10',recipe_sha256=W.RELEASE,updates=7000)
    assert w['cursor']==dict(update=4900,next_epoch=8,next_microbatch=0)
    assert w['pending_accumulation']==0 and H.HEX64.fullmatch(s['sha256']) and s['bytes']>0
    assert all(H.HEX64.fullmatch(w['state_sha256'][k]) for k in ('model','optimizer','scheduler','sampler','rng'))
    return s['payload'],s['sha256'],s['bytes']

def recorded_step():
    f=W.E/'fit-attempt-0/progress.jsonl'
    with f.open('rb') as s:
        s.seek(max(0,os.fstat(s.fileno()).st_size-65536))
        data=s.read()
    for line in reversed(data.splitlines(keepends=True)):
        if line.endswith(b'\n'):
            import json
            try:j=json.loads(line)
            except ValueError:continue
            return j['update']
    raise RuntimeError('no monitor progress evidence')

def keep(approve,drop_cap):
    m=W.file_hash(MARK)[0];s=W.read(MARK)
    n,d,b=verify_e7(s);a=MARK.parent/n;x=DIR/'preserved-e7-compact.ckpt'
    os.link(a,x)   # outside the active trainer, no copying, overwrite or chmod
    z=os.open(DIR,os.O_DIRECTORY)
    try:os.fsync(z)
    finally:os.close(z)
    h,k=W.file_hash(x)
    assert (h,k[2])==(d,b) and W.file_hash(MARK)[0]==m and os.path.samefile(x,a)
    e=dict(step=4900,epoch=7,next_epoch=8,witness=s['witness'],inode=k[1],checkpoint=str(x),bytes=b,
       sha256=h,source_marker=str(MARK),source_marker_sha256=m,approval=approve,
       allowed_max_discarded_unsealed_updates=drop_cap,actual_stop_pending=True)
    W.put(DIR/'verified-e7.json',e)
    return m,k,e

def arm_reopen(permit):
    reader=DIR/'verify_e7_after_pause.py'
    assert W.file_hash(reader)[0]==permit['independent_reader_sha256']
    unit='mmd-astra-l-e7-cpu-reopen-20261219a'
    py=W.ROOT/'.r45-envs/ltdetr/bin/python'
    cmd=['systemd-run','--user','--unit='+unit,'--on-active=30s','--timer-property=AccuracySec=1s',
       '--working-directory='+str(W.ROOT),'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1',
       '--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
       '-p','RuntimeMaxSec=90','-p','MemoryMax=2G','-p','MemorySwapMax=0','-p','CPUQuota=100%',
       '-p','CPUAffinity=6','-p','Nice=19','-p','IOSchedulingClass=idle','-p','UMask=0077',
       '-p','Restart=no','-p','KillMode=control-group','-p',f'StandardOutput=append:{DIR}/reopen.service.log',
       '-p',f'StandardError=append:{DIR}/reopen.service.log','--',str(py),'-Bu',str(reader)]
    raw=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=5)
    W.put(DIR/'independent-reopen-timer.json',dict(unit=unit+'.timer',status='REQUESTED_AFTER_30S_NOT_YET_VERIFIED',
            no_gpu=True,requires_actual_manual_pause_empty_queue_and_released_lock_before_loading=True,
            native_launcher=raw.stdout+raw.stderr))

def run(a):
    assert W.file_hash(W.R/'release.json')[0]==W.RELEASE
    p=DIR/'permit.json';assert W.file_hash(p)[0]==a.permit_sha256
    q=W.read(p)
    assert q['scope']=='OWNER_EXPLICIT_E7_REPLACES_E10_UNSEALED_E8_LOSS_APPROVED'
    assert q['owner_authorization']=='Sentinel_bdab2ecef9708191bbb35d6c3a712ad2' and H.OWNER.fullmatch(q['owner_authorization'])
    assert (q['target'],q['epoch'],q['update'],q['dispatcher_pid'])==(W.OLD,7,4900,a.pid)
    assert q['recipe_sha256']==W.RELEASE and q['absolute_deadline']==a.deadline
    assert q['cpu_quota_percent']==25 and 0<q['maximum_discarded_unsealed_updates']<=20
    assert not (W.D/'terminal.json').exists() and not (DIR/'terminal.json').exists()
    end_losing=4900+q['maximum_discarded_unsealed_updates']
    fd=W.dispatcher_handle(a.pid,a.start_ticks,a.boot_id,W.R/'code/dispatch.py')
    im=W.event_fd([W.E,W.E/'recovery-rolling'])
    wpath=W.Q/'state.json'
    try:
        first=W.actual_runner(W.read(wpath));assert first and first['pid']==a.pid and first['spec']['id']==W.OLD
        assert recorded_step()<=end_losing-2
        W.put(DIR/'armed.json',dict(outcome='ACTUALLY_ARMED_E7_NO_E10_ACTIVITY',pid=os.getpid(),
                    target_pid=a.pid,checkpoint=4900,signed_replacement=q['owner_authorization']))
        while time.time()<a.deadline:
            W.require_owner(fd);W.check_active(W.R)
            if MARK.is_file():
                m,k,r=keep(q['owner_authorization'],q['maximum_discarded_unsealed_updates'])
                def allowed():
                    W.require_owner(fd);W.check_active(W.R)
                    assert recorded_step()<=end_losing-2, 'unsealed E8 allowance may be exceeded; no further control'
                    assert W.file_hash(MARK)[0]==m and W.stamp(Path(r['checkpoint']).stat(follow_symlinks=False))==k
                control=W.controls(wpath,W.OLD,allowed,lambda k:W.txn_call(str(W.Q/'q'),k))
                output=W.read(wpath)
                assert output['paused'] and output['pause_policy']['manual']
                W.put(DIR/'terminal.json',dict(outcome='E7_COMPACT_VERIFIED_NATIVE_PAUSE_REQUESTED_PENDING_DRAIN',controls=control,
                     verification=r,observed_update_at_request=recorded_step(),no_auto_resume=True))
                try:arm_reopen(q)
                except Exception as err:
                    W.put(DIR/'reopen-schedule-stop.json',dict(error=repr(err),no_automatic_retry=True))
                return 0
            assert recorded_step()<=end_losing-2
            W.wait_activity(im,fd,1)
        raise TimeoutError('authorized E7-only window expired')
    except Exception as e:
        W.put(DIR/'terminal.json',dict(outcome='E7_STOP_WITH_NO_FURTHER_ACTION',reason=repr(e),no_auto_resume=True))
        return 77
    finally:
        os.close(fd);os.close(im)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--permit-sha256',required=True);a.add_argument('--pid',type=int,required=True)
    a.add_argument('--deadline',type=float,required=True);a.add_argument('--start-ticks',type=int,required=True)
    a.add_argument('--boot-id',required=True)
    raise SystemExit(run(a.parse_args()))
