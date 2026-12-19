"""One guarded, frozen formal B block; no launch until independently staged permit."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from b50_guard import ROOT, INITIAL, GPU_LOCK, check, read, sha
from b50_continue import tick
from b_epoch_hold import STOP, EpochControl, released_hold, released_window
from b_day_window import WINDOW_STOP,remaining_wall
from b50_e20_authority import BASE, BLOCK, LOCK, BOOT_SAFETY, AUTH, resolve_release, queue_lock_age
from b50_continue import disk_bytes
MAXDISK=(2<<30)+int(.35*(1<<30))+(4<<20)
from dispatch_b_gpu_double_smoke import commands, MEM_GUARD

G=1<<30
PY=ROOT/'.r45-envs/ltdetr/bin/python'
SIDE=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
D=Path(__file__).resolve().parent


def fscope(epoch,stage,block):
    if epoch!=20 or stage not in ('fit','forward') or block.resolve()!=BLOCK:
        raise ValueError('wrong separately authorized E20-only run')
    spec=resolve_release()
    f=check(block/'fit.permit.json',spec['fit_permit_sha256'])
    fit=read(f)
    if not 0<fit['segment_gpu_seconds']<=7500 or fit['target_epoch']!=20 or fit['owner_approval']!=spec['owner']:
        raise ValueError('wrong approved absolute continuation')
    if stage=='fit':
        rr=read(block/'prior-readback-release.json')
        proof=read(check(block/'prior-readback.json',rr['reader_receipt_sha256']))
        if (rr['outcome'] not in ('E10_ACTUAL_INDEPENDENT_PRIOR_PASS','SEALED_ROLLING_PRIOR_PASS') or proof['resume_sha256']!=fit['prior_checkpoint_sha256']
            or proof['fit_permit_sha256']!=spec['fit_permit_sha256']):
            raise ValueError('no independently checked actual E10')
        cap=int(min(fit['segment_gpu_seconds']-queue_lock_age()-BOOT_SAFETY,remaining_wall(fit)-8))
        if cap<90:raise ValueError('insufficient lock after actual prior admission')
        return f,cap,9*G,fit['remaining_train_cpu_core_s']-170,fit['remaining_train_wall_s']
    prev=read(block/'fit-release.json')
    rd=read(block/'milestone-readback-release.json')
    proof=read(check(block/'independent-e20-readback.json',rd['reader_receipt_sha256']))
    if (prev['outcome']!='B50_EXACT_BLOCK_AND_SAFE_RELEASE' or not prev['gpu_released']
        or rd['outcome']!='E20_INDEPENDENT_REAL_CPU_MODEL_AND_STATE_PASS'
        or proof['fit_release_sha256']!=sha(block/'fit-release.json')
        or proof['manifest_sha256']!=prev['milestone_sha256']
        or proof['source_pin']!=spec['independent_reader_sha256'] or queue_lock_age()>=fit['segment_gpu_seconds']):
        raise ValueError('missing exact E20 independently loaded model/optimizer witness or lock budget')
    d=block/'fit/epoch-20'
    rec=read(check(d/'manifest.json',prev['milestone_sha256']))
    if rec['completed_epoch']!=20 or rec['updates']!=14000:raise ValueError('milestone identity')
    q=read(check(block/'export.template.json',spec['export_template_sha256']))
    q.update(checkpoint_pair_sha256=prev['milestone_sha256'],independent_reader_sha256=rd['reader_receipt_sha256'])
    p=block/'h.permit.json';tick(p,q)
    return p,int(min(600,remaining_wall(fit)-8)),8*G,1200,1800


def run(epoch,stage,block):
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    if not os.path.samefile(f'/proc/self/fd/{fd}',GPU_LOCK):raise ValueError('native FIFO owned GPU lease required')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t=time.monotonic();c=time.process_time()
    if epoch==20 and stage=='forward' and block.resolve()==BLOCK:
        contract=resolve_release()
        fp=check(block/'fit.permit.json',contract['fit_permit_sha256'])
        if released_hold(block,read(fp)) is not None or released_window(block,read(fp)) is not None:return 0
    p,cap,host,cpu_cap,wall_cap=fscope(epoch,stage,block)
    if stage=='forward':tick(block/'h-forward-start.json',dict(start_unix=time.time(),hard_total_lease_s=720))
    d=(t+min(cap,wall_cap)-12)
    unit='mmd-b-e20-'+read(block/'fit.permit.json')['run_token'][:12]+'-'+stage+'.service'
    unitinfo,receipt,call,gpu,populated,_=commands()
    mod=importlib.util.spec_from_file_location('b50_native_runtime_guard',MEM_GUARD)
    g=importlib.util.module_from_spec(mod);mod.loader.exec_module(g)
    a=[]; memory=None; groups=set(); before=None; after=None; child=None; ac=None; code=None; inv=None; er=None
    try:
        with g.one_recovery_lease():
            before=gpu()
            if before['apps'] or unitinfo(unit).get('ActiveState','inactive') not in ('inactive','failed'):
                raise ValueError('preceding GPU not fully released or existing service')
            memory=g.await_low_pressure(receipt=a.append,check=lambda:None,timeout=15,memory_limit=host,
                                         minimum_memory=5*G,swap_limit=0,requested_swap=0)
            args=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+unit.removesuffix('.service')]
            for v in ('CPUQuota=100%','MemoryAccounting=yes','Nice=10','IOWeight=25','KillMode=control-group',
                'OOMPolicy=kill','Restart=no','SendSIGKILL=yes','UMask=0077','TasksMax=40','TimeoutStopSec=4',
                'RuntimeMaxSec='+str(int(d-time.monotonic())),'WorkingDirectory='+str(ROOT),*g.property_args(memory)):
                args+=['-p',v]
            env=dict(MMD_TRANSFER_DISPATCH_PID=str(os.getpid()),MMD_TRANSFER_DISPATCH_FD=str(fd),
                     MMD_TRANSFER_DEADLINE=str(d),CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(INITIAL/'tx-pure'),
                     HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
            args += ['--setenv='+k+'='+v for k,v in env.items()]
            if stage=='fit':args += [str(PY),'-Bu',str(D/'b50_continue.py'),'fit-approved-block',str(p),sha(p),str(block/'fit')]
            else:args += [str(PY),'-Bu',str(D/'b50_milestone_export.py'),'forward',str(p),sha(p),str(block/'eval')]
            child=subprocess.Popen(args)
            guard=g.RuntimeGuard(a.append,interval=8)
            while True:
                left=d-time.monotonic()
                if left<=0:raise TimeoutError('remaining signed B50 stage cap')
                z=unitinfo(unit)
                if z.get('ControlGroup'):groups.add(z['ControlGroup'])
                if z.get('InvocationID'):inv=z['InvocationID']
                try:code=child.wait(timeout=min(8,left));break
                except subprocess.TimeoutExpired:guard.check()
    except BaseException as e:er=repr(e)
    finally:
        try:
            if child and (child.poll() is None or populated(groups)):
                call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',unit,ok=False)
                try:child.wait(timeout=4)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            if before is not None:
                tcap=min(t+cap,time.monotonic()+11)
                while time.monotonic()<tcap:
                    if not populated(groups) and unitinfo(unit).get('ActiveState') in ('inactive','failed'):
                        z=gpu()
                        if not z['apps'] and z['uuid']==before['uuid'] and z['used_mib']<=before['used_mib']+160:
                            after=z;break
                    time.sleep(.5)
        except Exception as e:er=er or repr(e)
    if child:
        try:
            ac=receipt(unit)
            if inv and ac['invocation']!=inv:raise ValueError('another invocation accounting')
        except Exception as e:er=er or repr(e)
    cpu=None if ac is None else ac['cpu_seconds']+(time.process_time()-c)
    wall=time.monotonic()-t
    fail= (er is not None or code!=0 or not after or ac is None or ac['swap_peak'] or ac['mem_peak']>host
          or cpu>cpu_cap or wall>=cap or wall>=wall_cap or disk_bytes(block)>MAXDISK)
    pair=None; forward=None; stopped=None
    if not fail:
        try:
            if stage=='fit':
                ctl=EpochControl(block/'epoch-control',read(p))
                if ctl.receipt.is_file():
                    z=read(ctl.receipt); state=ctl._state()
                    if (z['outcome'] not in (STOP,WINDOW_STOP) or state['phase']!=z['outcome'] or state['completed_epoch']!=z['epoch']
                        or state['active_epoch'] is not None or not z['no_next_update'] or z['H600_read']
                        or z['absolute_update']!=z['epoch']*700 or not read(p)['prior_epoch']<z['epoch']<=20
                        or z['checkpoint']!=str(block/'fit/latest.ckpt') or not Path(z['checkpoint']).is_file()):
                        raise ValueError('invalid reported intentional epoch boundary')
                    stopped=z
                if stopped is None or stopped['epoch']==epoch:
                    mp=block/'fit'/f'epoch-{epoch:02d}'/'manifest.json';m=read(mp)
                    for name,n,H in [('resume-full.ckpt','ckpt_bytes','ckpt_sha256'),('native.pth','pth_bytes','pth_sha256')]:
                        p1=mp.with_name(name)
                        if p1.stat().st_size!=m[n] or len(m[H])!=64:raise ValueError('invalid checkpoint pair')
                    if m['updates']!=700*epoch or m['completed_epoch']!=epoch:raise ValueError('wrong completed dose')
                    pair=sha(mp)
                    if stopped and pair!=stopped['e20_pair']:raise ValueError('held E20 immutable endpoint pair differs')
            else:
                if disk_bytes(block/'eval')>int(.35*G):raise ValueError('approved H600 disk boundary')
                forward=read(block/'eval'/'forward.json')
                if forward['outcome']!='LOCKED_H600_NATIVE_AND_RAW300_SEALED':raise ValueError('milestone output missing')
        except Exception as e:er=repr(e);fail=True
    label=(stopped['outcome'] if stopped else 'B50_EXACT_BLOCK_AND_SAFE_RELEASE' if stage=='fit' else 'B50_EXACT_H600_FORWARD_AND_SAFE_RELEASE')
    actual_epoch=stopped['epoch'] if not fail and stopped else epoch
    actual_current=None
    if stage=='fit' and ac and after:
        # Engine failures stay failures; only identify the last eligible exact inode.
        try:
            ctl=EpochControl(block/'epoch-control',read(p))
            cp=block/'fit/latest.ckpt'
            st=cp.lstat()
            for file in sorted((ctl.dir/'verified').glob('epoch-[0-9][0-9].json'),reverse=True):
                v=read(file)
                if (v.get('outcome')=='INDEPENDENT_EPOCH_CPU_LOAD_VERIFIED' and v.get('fit_invocation')==ac['invocation']
                    and v.get('stamp')==[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]):
                    actual_current=dict(epoch=v['epoch'],update=v['absolute_update'],sha256=v['checkpoint_sha256'],
                                     reader_sha256=sha(file),file=str(cp),fit_permit_sha256=sha(p))
                    break
        except (OSError,ValueError,KeyError):pass
    if stopped and (actual_current is None or actual_current['epoch']!=actual_epoch):
        fail=True;er='intentional stop lacked exact independent released checkpoint evidence'

    rr=dict(outcome=('ENGINEERING_OR_RESOURCE_STOP' if fail else label),epoch=actual_epoch,updates=700*actual_epoch if not fail else None,
        exit_code=code,error=er,gpu_released=after is not None,invocation=ac,gpu_after=after,
        actual_gpu_lock_s=wall,actual_cpu_core_s=cpu,actual_wall_s=wall,host=memory,
        actual_train_slice_lease_s=queue_lock_age() if stage=='fit' else None,
        conservative_training_cpu_debit_s=(cpu+50 if cpu is not None and stage=='fit' else None),
        milestone_sha256=pair,forward=forward,H600_read=stage=='forward',test1000_read=False,
        last_eligible_verified_rolling=actual_current,
        intentional_stop_sha256=sha(block/'epoch-control'/'intentional-stop.json') if stopped and not fail else None)
    tick(block/(stage+'-release.json'),rr)
    return int(fail)


if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('requires signed already prepared phase')
    raise SystemExit(run(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3])))
