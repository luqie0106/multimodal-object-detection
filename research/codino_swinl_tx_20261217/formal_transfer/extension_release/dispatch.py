"""One exact owner-approved task in existing FIFO, no direct GPU launch path."""
import importlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
import formal as F
import continue_entry as CT
from score import read,image_manifest,stats_cgroup
import recovery as REC
import linux_readback as SYS

ROOT=Path('/home/luqie/projects/mmd')
RUN=D.parent
PY=ROOT/'.r45-envs/ltdetr/bin/python'
OLD=ROOT/'runs/research/astra-codino-swinl-train1400-20261218a'
SAFE=ROOT/'runs/research/astra-codino-swinl-source-preserved-20261218a'
E6=SAFE/'checkpoint-inode-10498050.ckpt'
E6SHA='7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09'
AUTH='Sentinel_faae7e33562c81919f29956a51318a60'
ID='astra-codino-l-e24-continue-20261218a'
QUEUE=ROOT/'runs/ops/training-queue/state.json'
PRED=((166,'astra-codetr-b50-e20-20261218a'),(167,'p2-medoid-lb-realhs-20261218a'))
BUDGET={'train_s':40500,'export_each_s':720,'total_gpu_s':42660,'cpu_s':50400,
        'wall_s':46800,'ram_bytes':10<<30,'swap_bytes':1<<30,'disk_bytes':14<<30}
ENV=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
      NUMEXPR_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1')

def review_approved(pred,me,ready):
    assert tuple((n,pred[n-166]['spec']['id']) for n in (166,167))==PRED
    if ready:
        assert me['status']=='running' and me['spec']['id']==ID
        assert all(a['status']=='done' and a['exit_code']==0 for a in pred)
    else:
        assert not me
        assert pred[0]['status'] in ('running','done')
        assert pred[1]['status'] in ('queued','running','done')

def identity_check(release,expected):
    assert F.digest(release)==expected
    a=read(release)
    assert a['auth']==AUTH and a['id']==ID and a['resources']==BUDGET
    assert a['e6_sha256']==E6SHA and a['ownership']=='private-owner-formal-no-production'
    assert a['scope']=='swinl-e6-e24-frozen-segmented'
    for relative,value in a['files'].items():assert F.digest(D/relative)==value
    assert a['files']['base/plan.json']=='beb6043f8d6a461ce2b3aac299feb30aa6dd99eb8e167cc82da43c30ea6d566e'
    assert a['files']['base/asset-pins.json']=='cc7e13ebd9168630d4f25e7af3e9e94968633e07a98265eab2fdaca434720fe4'
    assert a['preflight_sha256']==F.digest(OLD/'asset-preflight.txt')
    assert a['old_release_sha256']==F.digest(OLD/'release.json')
    assert a['restore_receipt_sha256']==F.digest(SAFE/'e6-verification.json')
    z=read(SAFE/'e6-verification.json');old=E6.stat()
    assert z['sha256']==E6SHA and z['checkpoint_status']=='PASS_ACTUAL_E6_CPU_MMAP'
    assert z['size']==old.st_size==475921413 and z['inode']==old.st_ino==10498050
    assert os.path.samefile(E6,OLD/'train/last_complete_epoch.ckpt')
    assert a['cost_basis']=='#145 six epochs and exact one-update #165 restore'
    assert F.digest(ROOT/'runs/research/astra-codino-l-e7-one-update-20261218a/complete.json')==a['one_update_receipt_sha256']
    return a

def check_order(active):
    q=read(QUEUE); slots=q['tasks'][165:167]
    assert not q['paused']
    me=[(i+1,x) for i,x in enumerate(q['tasks']) if x['spec']['id']==ID]
    if active:
        ((n,ours),)=me
        assert n>167
        review_approved(slots,ours,True)
        med=read(ROOT/'runs/production/p2-medoid-lb-realhs-20261218a/complete.json')
        assert med['outcome']=='COMPLETE' and med['exit_code']==0
        return ours
    review_approved(slots,me,False)
    return {str(i):x['status'] for i,x in enumerate(slots,166)}

def preflight(expected):
    a=identity_check(RUN/'release.json',expected)
    assert os.statvfs(RUN).f_bavail*os.statvfs(RUN).f_frsize>=(BUDGET['disk_bytes']+2*(1<<30))
    q=check_order(False)
    return dict(outcome='CPU_ONLY_QUEUE_INSERT_ALLOWED',after=q,id=ID,seal=expected,
                protected_e6_inode=E6.stat().st_ino,gpu_initialized=False,caps=a['resources'])

def claim_cpu():
    return sum(sum(resource.getrusage(w)[i] for i in (0,1))
               for w in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))

def disk_used():
    # Hardlinks do not represent additional disk allocations. Everyone still
    # reserves the conservative 14 GiB of same-device free storage.
    seen=set(); total=0
    for path in RUN.rglob('*'):
        if not path.is_file() or path.is_symlink():continue
        try:s=path.stat()
        except FileNotFoundError:continue # atomic rolling checkpoint publish/prune
        k=(s.st_dev,s.st_ino)
        if k not in seen:seen.add(k);total+=max(s.st_size,s.st_blocks*512)
    return total

def safeget(path):
    try:return read(path)
    except FileNotFoundError:return None

def actual_stats(cg):
    s=stats_cgroup(cg)
    s['oom_kills']=SYS.fields(cg/'memory.events')['oom_kill']
    return s

def _systemd(stage,props,env,argv,log):
    cmd=['systemd-run','--user','--no-block','--unit='+stage.removesuffix('.service'),
         '--service-type=exec','--working-directory='+str(ROOT)]
    for x in [*props,'StandardOutput=append:'+str(log),'StandardError=inherit']:
        cmd+=['-p',x]
    for k,v in env.items():cmd+=['--setenv='+k+'='+str(v)]
    return subprocess.run([*cmd,*map(str,argv)],check=True,capture_output=True,text=True,timeout=5)

def secs(n):return int(max(0,n))

def do_run(expected):
    claim_start=claim_cpu()
    a=identity_check(RUN/'release.json',expected); me=check_order(True)
    t0=time.monotonic(); elapsed_prior=max(0.,time.time()-me['started'])
    wall0=time.time()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    sys.path.insert(0,str(ROOT/F.CACHE))
    try: old=importlib.import_module('isolate_a')
    finally:sys.path.remove(str(ROOT/F.CACHE))
    REC.inherited_lock(fd,old.LOCK)
    env=dict(ENV,MMD_CODINO_DISPATCH_PID=str(os.getpid()),MMD_CODINO_DISPATCH_FD=str(fd),
        MMD_CODINO_DISPATCH_TICKS=old.startticks(os.getpid()),CUDA_VISIBLE_DEVICES='0')
    os.environ.update(env);old.lease()
    idle=old.gpu_snapshot();assert not idle['compute_apps']
    control=RUN/'run-claim.json'
    REC.publish(control,dict(scope=a['scope'],t0=wall0,queue_start_unix=me['started'],
                            release_sha256=expected,e6_sha256=E6SHA))
    train_s=elapsed_prior; cg_cpu=0.; stages=[]; milestones={}
    stopfile=Path(os.environ['MMD_PAUSE_FILE'])
    def gpu_time():return elapsed_prior+time.monotonic()-t0
    def cpu_time():return cg_cpu+max(0.,claim_cpu()-claim_start)
    def remaining_wall():return BUDGET['wall_s']-gpu_time()
    def trace(v):
        with (RUN/'host-guard.jsonl').open('a') as s:s.write(json.dumps(v)+'\n')
    def safety():
        assert not stopfile.exists(),'owner requested stop; do not restart'
        old.lease()
        assert gpu_time()< BUDGET['total_gpu_s']-12 and remaining_wall()>30
        assert cpu_time()<BUDGET['cpu_s']-120 and disk_used()<BUDGET['disk_bytes']-128*(1<<20)
    def host(min_mb):
        from math import floor
        safety()
        p=old.shared.await_low_pressure(check=safety,receipt=trace,timeout=36,memory_limit=10<<30,
                 swap_limit=1<<30,requested_swap=1<<30,minimum_memory=min_mb*(1<<20))
        p['memory_high']=old.bounded_high(p['memory_high'],p['memory_max'])
        return p
    def healthy():
        from linux_readback import Headroom,bounded_health
        h=Headroom(idle['uuid'],idle['gpu_used_MiB']+160,3*1024*1024,1.0,1.0)
        return bounded_health(h,lambda:host(8192),lock=old.lease,stop_requested=stopfile.exists)

    def phase(unit,s,build,check,cuda=True,mode='train'):
        nonlocal cg_cpu,train_s
        safety()
        begun=time.monotonic()
        plan=host(8192 if mode=='train' else 5120)
        s=secs(min(s, BUDGET['total_gpu_s']-gpu_time()-20, remaining_wall()-30,
                   (BUDGET['cpu_s']-cpu_time()-120)/2 if mode!='train' else float('inf')))
        assert s>50,'insufficient stage budget'
        environment=dict(env,CUDA_VISIBLE_DEVICES='0' if cuda else '',
                        MMD_CODINO_GPU_T0=str(begun))
        argv=build(s)
        m=plan['memory_max']; cgs=set()
        args=['RuntimeMaxSec='+str(s-12),'CPUQuota=200%' if mode=='train' else 'CPUQuota=100%',
              'CPUAccounting=yes','Nice=10' if cuda else 'Nice=19','IOWeight=25' if cuda else 'IOWeight=10',
              'IOAccounting=yes','TasksMax=64','KillMode=control-group','TimeoutStopSec=4',
              'OOMPolicy=kill','Restart=no','SendSIGKILL=yes','RemainAfterExit=yes','UMask=0077']
        if not cuda: args+=['IOSchedulingClass=idle']
        made=False; live=None; settled=None; err=None; guard=old.RuntimeMemory(trace); peak={};inv=None
        result=None;post=None;last=time.monotonic()
        log=RUN/(unit.removesuffix('.service')+'.log')
        seen_job=time.monotonic()
        try:
            _systemd(unit,[*args,*old.shared.property_args(plan)],environment,argv,log)
            made=True
            while True:
                z=SYS.show(unit)
                group=z['ControlGroup']
                if group:cgs.add(group)
                if z['MainPID']!='0' and group:
                    loc=Path('/sys/fs/cgroup')/group.lstrip('/')
                    if live is None:
                        try: live=SYS.enroll(dict(unit=unit),z)
                        except FileNotFoundError: pass
                    try:
                        vals=actual_stats(loc); cur=int((loc/'memory.current').read_text())
                        for k,v in vals.items():peak[k]=max(v,peak.get(k,0))
                    except FileNotFoundError:vals=None
                else:vals=None
                if z['MainPID']==z['ControlPID']=='0' and (
                    z['ActiveState'] in ('failed','inactive') or z['SubState']=='exited'):
                    if live is not None or z['ActiveState']=='failed' or time.monotonic()-seen_job>7:
                        settled=z;break
                sample=guard.check()
                if group and vals and sample and time.monotonic()-last>=30:
                    last=time.monotonic()
                    candidate=old.large_after(m,cur,*sample)
                    if candidate>m and old.call('systemctl','--user','set-property','--runtime',unit,
                              'MemoryHigh='+str(old.bounded_high(candidate-(1<<30),candidate)),
                              'MemoryMax='+str(candidate),ok=False).returncode==0:m=candidate
                safety()
                if time.monotonic()-begun>=s-8 or cpu_time()+peak.get('cpu_s',0)>=BUDGET['cpu_s']-120:
                    raise TimeoutError('stage or cgroup CPU limit')
                time.sleep(.6)
        except Exception as exc:
            err=repr(exc)
        finally:
            # RemainAfterExit preserves actual ExecMain status rather than
            # treating systemd-run --no-block wrapper return as child outcome.
            if made and settled is None:old.call('systemctl','--user','stop','--no-block',unit,ok=False)
            wait=min(begun+s,time.monotonic()+8)
            while made and time.monotonic()<wait:
                z=SYS.show(unit)
                if z['ControlGroup']:cgs.add(z['ControlGroup'])
                if z['MainPID']==z['ControlPID']=='0' and (
                      z['ActiveState'] in ('failed','inactive') or z['SubState']=='exited') and all(old.empty_cgroup(g) for g in cgs):
                    settled=z;break
                time.sleep(.3)
            if only_ok:=bool(made and live and settled):
                val=old.call('systemctl','--user','show','-p','CPUUsageNSec','--value',unit,ok=False).stdout.strip()
                measured=val.isdigit() and int(val)<2**64-1
                charged=max(peak.get('cpu_s',0),int(val)/1e9 if measured else 0)
                # CPU sealing/disks are charged even if a failed service missed a trailing sample.
                if not measured:charged=max(charged,2*(time.monotonic()-begun))
                cg_cpu+=charged
                try:
                    verified=err is None and settled['ExecMainStatus']=='0' and check(settled)
                except Exception as exc:
                    err=repr(exc);verified=False
                result=SYS.terminal(live,settled,launcher_rc=0,accounting_complete=measured,
                            completion_artifact_verified=verified,cancelled=stopfile.exists())
                result['cgroup_oom_kill']=result['cgroup_oom_kill'] or peak.get('oom_kills',0)>live['oom_kill_at_enroll']
                if settled['SubState']=='exited':old.call('systemctl','--user','stop',unit,ok=False)
            if made and (settled is None or any(not old.empty_cgroup(g) for g in cgs)):
                old.call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',unit,ok=False)
                old.retain_until_empty(lambda:old.unitstat(unit),cgs)
            for _ in range(4):
                t=old.gpu_snapshot()
                if old.healthy_again(idle,t):post=t;break
                time.sleep(.2)
            duration=time.monotonic()-begun
            if mode!='export': train_s+=duration
            e=dict(unit=unit,mode=mode,elapsed_s=duration,stage_cap_s=s,actual_exit=result,
                   guard_error=err,measured=peak,gpu_after=post,accounted_cpu_s=cg_cpu,
                   current_train_lock_s=train_s,swap_limit=plan['swap_max'],max_memory=m)
            stages.append(e);REC.publish(RUN/(unit.removesuffix('.service')+'.receipt.json'),e)
        if (result is None or not REC.cleanup_ok(result) or post is None or err
             or not result['accounting_complete']):
            raise REC.Blocked('real systemd status, phase accounting or GPU release not established')
        return result

    def inspect_latest(f,ctx):
        # Only on the sole confirmed OOM retry path; could charge one additional
        # CPU checkpoint hash/validation, never in the start queue preparation.
        import torch
        from worker import inspect_checkpoint
        torch.set_num_threads(1)
        assert not torch.cuda.is_initialized()
        q=inspect_checkpoint(f,ctx,torch); return q

    def fit_segment(seg,source,source_sha):
        begin,end=CT.SEGS[seg]; block=RUN/f'epoch-{end:02d}'; block.mkdir(mode=0o700)
        rolling=block/'recovery-rolling';rolling.mkdir(mode=0o700)
        ident=REC.Identity(f'{ID}-e{end}',expected,end*700)
        outer=dict(identity=asdict(ident),parent_e6_sha256=E6SHA,segment=seg)
        per_attempt={}
        def meter():
            return REC.Meter(int(cpu_time()*1000),int(gpu_time()*1000),int(gpu_time()*1000)),REC.Meter(
                      BUDGET['cpu_s']*1000,BUDGET['total_gpu_s']*1000,BUDGET['wall_s']*1000)
        def run_child(claim,left,retry):
            def recent_step():
                f=block/'fit-attempt-0/progress.jsonl'
                if not f.exists():return 2.68
                with f.open('rb') as r:
                    r.seek(max(0,f.stat().st_size-65536))
                    tail=r.read().splitlines()[1:]
                vals=[json.loads(x)['elapsed'] for x in tail[-50:-1]]
                return sum(vals)/len(vals) if vals else 2.68
            attempt=claim['attempt']
            start_epoch=begin if retry is None else retry['witness']['cursor']['next_epoch']
            ck=source if retry is None else Path(retry['path'])
            sh=source_sha if retry is None else retry['sha256']
            if retry:
                # One global retry claim; no retry from old e6, no reset or
                # invented pending accumulations; require a complete NEW epoch.
                s=retry['witness']['cursor']['update']
                needed=(end*700-s)*max(2.68,recent_step())+60
                assert s>=(begin*700) and s<end*700 and needed<secs(BUDGET['train_s']-train_s)
                REC.publish(RUN/'typed-retry-claimed.json',dict(segment=seg,checkpoint_sha256=sh,
                              failed_attempt=0,selected_absolute_update=s,provisioned_seconds=needed))
            out=block/f'fit-attempt-{attempt}'
            bad=block/f'failure-{attempt}.json'
            per_attempt[attempt]=(out,bad)
            def command(s):
                permit=block/f'fit-permit-{attempt}.json'
                REC.publish(permit,dict(owner_authorization=AUTH,scope=CT.SCOPE,segment=seg,
                    extension_plan_sha256=F.digest(CT.NEW),entry_sha256=F.digest(D/'base/continue_entry.py'),
                    parent_e6_sha256=E6SHA,resume_sha256=sh,remaining_train_gpu_seconds=secs(BUDGET['train_s']-train_s),
                    remaining_total_gpu_seconds=secs(BUDGET['total_gpu_s']-gpu_time()),gpu_seconds=s,
                    typed_retry_checkpoint_sha256=sh if retry else None))
                cfg=block/f'fit-config-{attempt}.json'
                REC.publish(cfg,dict(outer,claim=claim,source=str(ck),source_sha256=sh,begin=start_epoch,
                     retry_checkpoint=retry,permit=str(permit),out=str(out),
                     rolling=str(rolling),failure=str(bad)))
                return [PY,'-Bu',D/'worker.py','train',cfg]
            def finish(z):
                sd=read(out/'segment-terminal.json')
                q=read(out/'complete-authenticated.json')
                path=out/f'epoch-{end:02d}-compact.ckpt'
                return ((sd['absolute_updates']==end*700) and (q['invocation']==z['InvocationID'])
                      and (q['artifact_sha256']==sd['boundary_state_sha256']==F.digest(path)))
            term=phase(claim['unit'],BUDGET['train_s']-train_s-30,command,finish)
            return term
        summary=REC.supervise(block,ident,not (RUN/'typed-retry-claimed.json').exists(),
           lock=old.lease,budget=meter,remaining_floor=REC.Meter(90000,120000,150000),
           stop_requested=stopfile.exists,health=healthy,run_child=run_child,
           read_failure=lambda cl:safeget(per_attempt[cl['attempt']][1]),
           read_complete=lambda cl:safeget(per_attempt[cl['attempt']][0]/'complete-authenticated.json'),
           read_restored=lambda cl:safeget(per_attempt[cl['attempt']][0]/'restored.json'),
           checkpoint_directory=rolling,inspect_native=lambda f:inspect_latest(f,outer))
        if summary['outcome']!='COMPLETE':raise REC.Blocked(f'{seg} typed supervisor: {summary}')
        successful=per_attempt[max(per_attempt)][0]
        path=successful/f'epoch-{end:02d}-compact.ckpt'
        proof=read(successful/'segment-terminal.json')
        digest=proof['boundary_state_sha256']
        (block/'train').symlink_to(successful)
        return block,path,digest,proof

    def publish_epoch(e,block,path,digest):
        def argv(s):
            pm=block/'publish-permit.json'
            REC.publish(pm,dict(owner_authorization=AUTH,epoch=e,scope='swinl_extension_cpu_publish_milestone',
                source_sha256=digest,parent_e6_sha256=E6SHA,publisher_sha256=F.digest(D/'base/materialize_milestone.py'),
                extension_plan_sha256=F.digest(CT.NEW)))
            return [PY,'-Bu',D/'worker.py','publish','--approval',pm,'--out',block/'published','--source',path,
                    '--source-sha256',digest,'--parent-e6-sha256',E6SHA,'--epoch',str(e)]
        def ok(z):
            docs=(block/'published/progress.jsonl').read_text().splitlines()
            r=json.loads(docs[-1]);return all((r['kind']=='CPU_MILESTONE_PUBLISH_COMPLETE',
               r['source_sha256']==digest,r['epoch']==e,bool(r['ckpt_sha256']),bool(r['pth_sha256'])))
        term=phase(f'mmd-{ID}-e{e}-publish.service',min(240,BUDGET['train_s']-train_s-12),argv,ok,cuda=False,mode='publish')
        if not term['completion_artifact_verified']:raise REC.Blocked('full checkpoint and weights not independently sealed')
        return json.loads((block/'published/progress.jsonl').read_text().splitlines()[-1])

    def export_epoch(e,block,path,digest):
        def argv(s):
            pm=block/'export-permit.json'
            REC.publish(pm,dict(owner_authorization=AUTH,epoch=e,scope='swinl_extension_dual_h600_export',
                 entry_sha256=F.digest(D/'base/export_milestone_dual.py'),extension_plan_sha256=F.digest(CT.NEW),
                 milestone_checkpoint_sha256=digest,parent_e6_sha256=E6SHA,checkpoint_kind='extension_epoch_training_state',
                 evaluation_authority_sha256=CT.proposed()['evaluation']['h600_authoritative_annotation_sha256'],
                 h600_image_list_sha256=F.digest(RUN/'h600-images-only.json'),
                 gpu_seconds=s,remaining_export_gpu_seconds=BUDGET['export_each_s']))
            return [PY,'-Bu',D/'worker.py','export','--approval',pm,'--out',block/'export','--checkpoint',path,
                    '--checkpoint-sha256',digest,'--parent-e6-sha256',E6SHA,'--images',RUN/'h600-images-only.json',
                    '--epoch',str(e)]
        def ok(z):
            p=read(block/'export/dual-bank-export.json')
            assert p['checkpoint_sha256']==digest and p['images']==p['model_forwards']==600
            return all(F.digest(block/'export'/fname)==p[key] for fname,key in
                       [('native-top100.jsonl','native_top100_sha256'),('raw-top300.jsonl','raw_top300_sha256')])
        t=phase(f'mmd-{ID}-e{e}-export.service',BUDGET['export_each_s'],argv,ok,mode='export')
        if not t['completion_artifact_verified']:raise REC.Blocked('exact forward or paired bank seal missing')
        p=read(block/'export/dual-bank-export.json')
        REC.publish(block/'gpu-complete.json',dict(outcome='GPU_COMPLETE',safe_gpu_handoff=True,
            started_unix=wall0,train_proof=F.digest(block/'train/segment-terminal.json'),
            export_proof=F.digest(block/'export/dual-bank-export.json'),native_sha256=p['native_top100_sha256'],
            raw_sha256=p['raw_top300_sha256'],epoch=e))
        return p

    failure=None
    try:
        with old.shared.one_recovery_lease():
            source,digest=E6,E6SHA
            # Both guards already live. Verify locked lightweight source bytes
            # before beginning without repeating the previously accepted probe.
            for pin in read(D/'base/asset-pins.json')['files']:
                x=ROOT/pin['path']
                if x.stat().st_size<32*(1<<20):assert F.digest(x)==pin['sha256']
                elif 'size' in pin:assert x.stat().st_size==pin['size']
            for seg,end in (('7-10',10),('11-20',20),('21-24',24)):
                safety()
                block,source,digest,note=fit_segment(seg,source,digest)
                milestones[end]={'training':note}
                pub=publish_epoch(end,block,source,digest)
                milestones[end]['published']=pub
                if not (RUN/'h600-images-only.json').exists():REC.publish(RUN/'h600-images-only.json',image_manifest())
                milestones[end]['candidates']=export_epoch(end,block,source,digest)
                REC.publish(block/'handoff.json',dict(epoch=end,block=milestones[end],
                          remaining_train_gpu_seconds=secs(BUDGET['train_s']-train_s),
                          remaining_total_gpu_seconds=secs(BUDGET['total_gpu_s']-gpu_time()),
                          score_is_not_gate=True))
    except Exception as exc:
        failure=repr(exc)
    after=old.gpu_snapshot()
    safe=old.healthy_again(idle,after)
    complete=failure is None and len(milestones)==3 and all('candidates' in x for x in milestones.values())
    # Detach separately managed, CUDA-hidden numerical scoring only after GPU
    # units are proven clean. Failure of scoring must not rerun or pick a model.
    if safe and any('candidates' in x for x in milestones.values()):
        tail=['/usr/bin/python3','-Bu',str(D/'score_tail.py')]
        seconds=secs(min(54*60,BUDGET['cpu_s']-cpu_time()-60,remaining_wall()-60))
        if seconds>30:
            tail_unit=f'mmd-{ID}-score-launch.service'
            try:
                _systemd(tail_unit,['RuntimeMaxSec='+str(seconds),'CPUQuota=100%','Nice=19','MemoryMax=5G',
                     'MemorySwapMax=0','IOWeight=10','KillMode=control-group','OOMPolicy=kill'],
                      dict(ENV,CUDA_VISIBLE_DEVICES=''),tail+[str(seconds)],RUN/'score-launch.log')
            except Exception as exc:
                REC.publish(RUN/'score-deferred.json',dict(reason=repr(exc),no_export_repeat=True))
    report=dict(outcome='GPU_EXTENSION_COMPLETE_LOCKED_SCORES_SEPARATE' if complete else 'EXTENSION_STOP',
         error=failure,milestones=milestones,verified_gpu_release=safe,post_gpu=after,release_sha256=expected,
         charged_wall_s=gpu_time(),charged_train_and_publisher_gpu_lock_s=train_s,charged_cpu_s=cpu_time(),
         predecessor_numbers=[166,167],stages=stages,new_disk_bytes=disk_used(),limits=BUDGET,
         source_e6_sha256=E6SHA,test1000=False,production=False,score_is_not_gate=True)
    REC.publish(RUN/'complete.json',report)
    return 0 if safe and complete else 77

if __name__=='__main__':
    cmd,sha=sys.argv[1:]
    if cmd=='preflight':print(json.dumps(preflight(sha)));sys.exit(0)
    if cmd!='run':raise ValueError('invalid dispatcher mode')
    try:sys.exit(do_run(sha))
    except Exception as exc:
        if not (RUN/'complete.json').exists():
            REC.publish(RUN/'complete.json',dict(outcome='EXTENSION_PRECONDITION_STOP',error=repr(exc),
                           no_gpu_release_claim=True,no_automatic_repeat=True))
        raise
