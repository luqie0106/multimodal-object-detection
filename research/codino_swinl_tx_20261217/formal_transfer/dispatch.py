"""Original FIFO child: capped durable L train/export, then CPU-only sidecar."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from score import image_manifest, read, stats_cgroup, write
import formal as F

ROOT=Path('/home/luqie/projects/mmd')
RUN=ROOT/'runs/research/astra-codino-swinl-train1400-20261218a'
CODE=RUN/'code'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
AUTH='Sentinel_410363bb54f8819181842a1457caf227'
GIB=1<<30
CPU=450*60
WALL=280*60
DISK=5*(1<<29)
TRAIN=240*60
EXPORT=12*60
NAME='mmd-'+RUN.name
CPU_TAIL=18*60
os.chdir(ROOT)


def auth(stage,seconds,**extra):
    p=RUN/(stage+'-authorization.json')
    write(p,dict(scope='codino_swin_l_train1400_formal_transfer',stage=stage,
                 plan_sha256=F.digest(CODE/'plan.json'),
                 code_sha256=F.digest(CODE/'formal.py'),
                 preflight_manifest_sha256=F.digest(CODE/'asset-pins.json'),
                 owner_authorization=AUTH,gpu_seconds=seconds,**extra))
    return p


def disk():
    return sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file() and not p.is_symlink())


def main():
    from importlib import import_module
    release=read(RUN/'release.json')
    assert release['owner_authorization']==AUTH and release['B_fifo_number']==144
    assert release['B_id']=='astra-codetr-swinb-last-stage-20261218a'
    assert set(release['files'])=={'formal.py','plan.json','asset-pins.json','dispatch.py','score.py'}
    for n,sha in release['files'].items():
        assert F.digest(CODE/n)==sha
    assert F.digest(RUN/'asset-preflight.txt')==release['cpu_preflight_receipt_sha256']
    assert (RUN/'asset-preflight.txt').read_text().startswith('PASS: 13 file(s), 948892317 bytes, ')
    q=read(ROOT/'runs/ops/training-queue/state.json')
    tgt=q['tasks'][143]
    assert tgt['spec']['id']==release['B_id'] and tgt['status'] in ('done','skipped','cancelled')
    if tgt['status']=='done':
        b=read(Path(tgt['spec']['directory']).parent/'complete.json')
        assert b["safe_for_next"] is True
    sys.path.insert(0,str(ROOT/F.CACHE))
    a=import_module('isolate_a')
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samefile(a.LOCK, f'/proc/self/fd/{fd}')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(MMD_CODINO_DISPATCH_PID=str(os.getpid()),MMD_CODINO_DISPATCH_FD=str(fd),
        MMD_CODINO_DISPATCH_TICKS=a.startticks(os.getpid()),CUDA_VISIBLE_DEVICES='0',
        NO_ALBUMENTATIONS_UPDATE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    os.environ.update(env);a.lease()
    wall0=time.monotonic();unix0=time.time()
    cpu=0.;phases={};memory=[]
    safe=False; out='ENGINEERING_STOP'; error=None
    # Read-only local sample, then inherit guard for original shared memory policy.
    pre=a.gpu_snapshot()
    assert not pre['compute_apps']
    def one(stage, limit, args, start):
        nonlocal cpu,safe
        safe=False
        unit=NAME+'-'+stage+'.service'
        e=dict(env,MMD_CODINO_GPU_T0=str(start))
        plan=a.startup_plan(a.lease,memory.append)
        secs=max(1,int(start+limit-time.monotonic()-12))
        props={'CPUQuota':'200%','Nice':'10','IOWeight':'25','RuntimeMaxSec':str(secs),
               'TimeoutStopSec':'4','KillMode':'control-group','OOMPolicy':'kill',
               'Restart':'no','UMask':'0077','WorkingDirectory':str(ROOT)}
        cmd=['systemd-run','--user','--wait','--pipe','--unit='+unit.removesuffix('.service'),
             '--service-type=exec']
        for k,v in props.items():cmd+=['-p',k+'='+v]
        for v in a.shared.property_args(plan):cmd+=['-p',v]
        for k,v in e.items():cmd+=['--setenv='+k+'='+v]
        ar=[str(PY),'-Bu',str(CODE/'formal.py'),stage,'--root',str(ROOT),'--out',str(RUN/stage),
            '--approval',str(args[0]),'--gpu-seconds',str(limit),*map(str,args[1:])]
        guard=a.RuntimeMemory(memory.append)
        p=subprocess.Popen(cmd+ar)
        maxstat={};groups=set();issue=None
        curmem=plan['memory_max']
        last=time.monotonic()
        try:
            while p.poll() is None:
                st=a.unitstat(unit)
                cg=st.get('ControlGroup')
                if cg:
                    groups.add(cg)
                    gp=Path('/sys/fs/cgroup')/cg.lstrip('/')
                    try:
                        m=stats_cgroup(gp)
                        current=int((gp/'memory.current').read_text())
                    except FileNotFoundError:
                        m=None
                    if m:
                        for k,v in m.items():maxstat[k]=max(maxstat.get(k,0),v)
                sample=guard.check()
                if cg and m and sample and time.monotonic()-last>=30:
                    last=time.monotonic()
                    target=a.large_after(curmem,current,*sample)
                    if target>curmem:
                        high=a.bounded_high(max(a.MIN_RAM,target-GIB),target)
                        r=a.call('systemctl','--user','set-property','--runtime',unit,
                                'MemoryHigh='+str(high),'MemoryMax='+str(target),ok=False)
                        if r.returncode==0:curmem=target
                if (time.monotonic()>=start+limit-7 or time.monotonic()-wall0>=WALL-20
                        or cpu+maxstat.get('cpu_s',0)>=CPU-CPU_TAIL or disk()>=DISK-128*(1<<20)):
                    raise TimeoutError('formal phase exceeded approved time/CPU/disk headroom')
                time.sleep(.9)
        except Exception as exc:
            issue=repr(exc)
        finally:
            st=a.unitstat(unit)
            if not a.drained(st,groups):
                a.call('systemctl','--user','stop','--no-block',unit,ok=False)
                a.call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',unit,ok=False)
            if p.poll() is None:
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=2)
            until=min(start+limit,time.monotonic()+7)
            found=None
            while time.monotonic()<until:
                st=a.unitstat(unit)
                if a.drained(st,groups):
                    cur=a.gpu_snapshot()
                    if a.healthy_again(pre,cur):
                        found=cur;break
                time.sleep(.25)
            safe=found is not None
            cpu+=maxstat.get('cpu_s',0)
            phases[stage]=dict(exit_code=p.returncode,error=issue,unit=unit,state=st,
                 elapsed_lock_s=time.monotonic()-start,resources=maxstat,host_ram_max=curmem,
                 swap_max=plan['swap_max'],post_gpu=found)
            if not a.drained(st,groups):a.retain_until_empty(lambda:a.unitstat(unit),groups)
        if not safe or issue or p.returncode!=0:
            raise RuntimeError(f'{stage} not completed safely')
    try:
        with a.shared.one_recovery_lease():
            one('train',TRAIN,[auth('train',TRAIN)],wall0)
            train=read(RUN/'train/train-result.json')
            assert train['status']=='TRAIN_COMPLETE_NO_SCORE' and train['updates']==4200
            endpoint=RUN/'train/endpoint.ckpt'
            sha=F.digest(endpoint)
            assert sha==train['endpoint_sha256']
            # Only after the sealed endpoint. Extract image metadata while
            # the H600 evaluator remains the sole interpreter of truth labels.
            start=time.monotonic()
            images=RUN/'h600-images-only.json'
            write(images,image_manifest())
            ea=auth('export',EXPORT,evaluation_domain='H600',
                    checkpoint_sha256=sha,evaluation_images_sha256=F.digest(images))
            one('export',EXPORT,[ea,'--images',images,'--checkpoint',endpoint],start)
            assert read(RUN/'export/export-result.json')['images']==600
            out='GPU_COMPLETE'
    except Exception as e:
        error=repr(e)
    ac=dict(outcome=out,safe_gpu_handoff=safe,independent_task_may_continue=safe,
        owner_authorization=AUTH,stages=phases,error=error,started_unix=unix0,
        gpu_work_s=time.monotonic()-wall0,charged_cpu_s=cpu,disk_bytes=disk(),
        h600_allowed_eval_only=True,test1000_read=False,training_backbone='immutable')
    write(RUN/'gpu-complete.json',ac)
    if out!='GPU_COMPLETE':
        write(RUN/'complete.json',ac)
        return 0 if safe else 1
    max_wall=max(1,int(min(CPU_TAIL,CPU-cpu,WALL-(time.monotonic()-wall0))))
    # Persist the CPU-only tail via standard user systemd and return to the
    # original dispatcher; the inherited worker descriptor itself is untouched.
    ccmd=['systemd-run','--user','--no-block','--unit='+NAME+'-score',
          '--service-type=exec','-p',f'RuntimeMaxSec={max_wall}','-p','CPUQuota=100%',
          '-p','MemoryMax=5G','-p','MemorySwapMax=0','-p','Nice=19','-p','IOWeight=10',
          '-p','KillMode=control-group','-p','OOMPolicy=kill','-p','UMask=0077',
          '-p','WorkingDirectory='+str(ROOT),'--setenv=CUDA_VISIBLE_DEVICES=',
          '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
          '--setenv=MKL_NUM_THREADS=1','--setenv=NUMEXPR_NUM_THREADS=1',
          'taskset','-c','6',str(PY),'-Bu',str(CODE/'score.py'),str(RUN)]
    tail=subprocess.run(ccmd,check=False,timeout=3).returncode
    write(RUN/'cpu-tail-launch.json',dict(returncode=tail,unit=NAME+'-score.service'))
    if tail:
        ac.update(outcome='GPU_COMPLETE_CPU_LAUNCH_FAILED')
        write(RUN/'complete.json',ac)
    return 0


if __name__=='__main__':
    sys.exit(main())
