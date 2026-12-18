"""Single authorized epoch-10 last-stage fit and its fixed-H600 export/scorer."""
from pathlib import Path
import fcntl,gzip,importlib.util,json,os,re,subprocess,sys,time,resource
from dispatch_last_stage import sha,read,write,call,assert_upstream,gpu,populated

G=1<<30
ROOT=Path.home()/'projects/mmd'
HERE=Path(__file__).resolve().parent; RUN=HERE.parent
ID='astra-codetr-swinb-last-stage-10e-20261218a'
L='astra-codino-swinl-train1400-20261218a'
AUTH='Sentinel_c1474bf304c081919a74061fc23b554a'
CARD='Sentinel_d24cbc658c888191a87fe314d6cf4b8d'
MODEL='56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba'
ANN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
HVAL='0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
SCORER='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
TRUTH='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
HSTEMS='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
C3='168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc'
Q=ROOT/'runs/ops/training-queue';LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
GUARD=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
SIDECAR=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
B143=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
B144=ROOT/'runs/research/astra-codetr-swinb-last-stage-20261218a'
B144_FINISHED='3cafa326ae756013a134cec159582e887e561d4ba378009f342c6fbe77af124a'
B144_TERM='bc644e1b52a90ab48f1b7c8503eeb1ef422b0e828ab50722d20ed1eccad9c3a9'
H_STAGE=ROOT/'runs/data/mmd-r11-coco/val.json'
H_LIST=ROOT/'.e02-split/multimodal_val_30.txt'
HTRUTH=ROOT/'runs/val/mmd-r9b/joint-v1/truth.json.gz'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
CAP={'fit':dict(gpu=12600,cpu=21000,wall=14700,ram=9*G,disk=2*G),
     'export':dict(gpu=720,cpu=1200,wall=1800,ram=8*G,disk=int(.35*G))}
SIDE_UNIT='mmd-'+ID+'-h-score.service'


def verify(p,expected):
    if sha(p)!=expected:raise ValueError('frozen identity changed: '+p.name)


def only_reference():
    # Establish the comparator before parsing any H600 annotation records.
    record=read(ROOT/'runs/ops/r38-c3/endpoint/report.json')
    if (record['candidate_sha256']!=C3 or record['architecture']!='DEIMv2-DINOv3-X' or
        record['candidate_contract']['topk']!=300 or record['training_images']!=1400 or
        record['h600_training_overlap'] is not False or record['slot']['weight']!=4):
        raise ValueError('C3 provenance changed')
    return dict(mode='STANDALONE_NATIVE_ONLY',mature_slot_trial=False,C3_role='full-image RGB DEIMv2-X, weight 4',
                C3_candidate_sha256=C3,reason='C3 cached raw300 before NMS; this approved native endpoint is capped 100 before any pool. '
                 'P2E2/P13E2 use separate exact raw300 ECDet slot weight 2, not the C3 recipe. Do not change either interface or infer matched-budget pool gains.',
                train_images=1400,historical_c3_development_selection_bias=record['historical_h600_selection_bias'],
                selector_policy='frozen by source role and interface before label use; no heldout metric lookup')


def preflight(pin):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CUDA must be hidden')
    t=time.monotonic();r=resource.getrusage(resource.RUSAGE_CHILDREN)
    c=time.process_time()+r.ru_stime+r.ru_utime
    a=call('/usr/bin/python3','-B',str(HERE/'asset_sha_preflight.py'),'--root',str(ROOT),'--manifest',str(RUN/'inputs.json'),
           '--manifest-sha256',pin,'--max-total-bytes','520000000',timeout=30)
    if not a.stdout.startswith('PASS: ') or pin not in a.stdout:raise ValueError('trusted preflight did not pass')
    assert_upstream()
    verify(B144/'result/finished.json',B144_FINISHED);verify(B144/'complete.json',B144_TERM)
    v=read(B144/'result/finished.json')
    if v['updates']!=10 or v['profile']!='last_stage' or not v['can_propose_10e']:raise ValueError('not accepted B last-stage aperture')
    write(RUN/'comparison-lock.json',only_reference())
    # The image manifest has no labels. Truth is independently pinned in inputs.json;
    # actual outcome/label parsing starts only in the separately budgeted scoring child.
    r=sorted(read(H_STAGE)['images'],key=lambda x:x['id'])
    h={Path(x['file_name']).stem for x in r}
    canonical=[Path(q.strip().replace(chr(92),'/')).stem for q in H_LIST.read_text().splitlines() if q.strip()]
    rr=set(canonical)
    fit={Path(x['file_name']).stem for x in read(ROOT/'runs/data/mmd-r11-coco/train.json')['images']}
    if len(r)!=600 or len(h)!=600 or len(canonical)!=600 or h!=rr or len(fit)!=1400 or h&fit:
        raise ValueError('not exactly 600 approved image-disjoint H600 stems')
    by_stem={Path(x['file_name']).stem:x for x in r}
    write(RUN/'h-images-only.json',dict(scope='H600_LOCKED_SCORE_ONLY',visible_root=str(ROOT/'datasets/Train2000/visible'),
        images=[{k:by_stem[s][k] for k in ('id','file_name','height','width')} for s in canonical]))
    fit_permit=permit('fit')
    fit_permit.update(epochs=10,updates=7000,profile_probe_receipt=str(B144/'result/finished.json'),profile_probe_sha256=B144_FINISHED)
    write(RUN/'fit.permit.json',fit_permit)
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    write(RUN/'preflight.json',dict(approval=AUTH,card=CARD,manifest_sha256=pin,preflight=a.stdout.strip(),image_count=600,
       comparison_sha256=sha(RUN/'comparison-lock.json'),fit_permit_sha256=sha(RUN/'fit.permit.json'),
       h_manifest_sha256=sha(RUN/'h-images-only.json'),cpu_seconds=time.process_time()+r.ru_stime+r.ru_utime-c,
       wall_seconds=time.monotonic()-t,cuda=False))
    psha=sha(RUN/'preflight.json')
    spec=dict(id=ID,authorization=AUTH,authorized=True,gpu=True,cwd=str(HERE),directory=str(RUN/'fifo'),stages=[
        dict(name='B-fit-7000',argv=['/usr/bin/python3','-B',str(Path(__file__).resolve()),'fit',pin,psha]),
        dict(name='B-final-H600-export',argv=['/usr/bin/python3','-B',str(Path(__file__).resolve()),'export',pin,psha])])
    write(RUN/'queue.release.json',spec)


def permit(mode):
    return dict(owner_approval=AUTH,schema='codetr-swinb-formal-transfer-v1',profile='last_stage',mode=mode,
      output=str(RUN/mode),entry_sha256=sha(HERE/'formal_transfer.py'),profile_code_sha256=sha(HERE/'transfer_profiles.py'),
      parent_sha256=MODEL,fit_annotation_sha256=ANN,input_area_side=1024,accumulation=2,
      allowed_reserved_bytes=int(7.35*G),gpu_lock_seconds=CAP[mode]['gpu'])


def unit_info(name):
    q=call('systemctl','--user','show',name,'-p','ActiveState','-p','ControlGroup','-p','InvocationID',ok=False)
    return dict(x.split('=',1) for x in q.stdout.splitlines() if '=' in x)


def unit_receipt(name):
    q=call('journalctl','--user','-u',name,'--no-pager','-o','json',ok=False)
    vals=[json.loads(l) for l in q.stdout.splitlines() if l.startswith('{')]
    records=[x for x in vals if x.get('CPU_USAGE_NSEC','').isdigit() and x.get('USER_INVOCATION_ID')]
    if len(records)!=1:raise ValueError('missing or repeated exact service accounting')
    r=records[0]
    return dict(cpu_seconds=int(r['CPU_USAGE_NSEC'])/1e9,mem_peak=int(r['MEMORY_PEAK']),
                swap_peak=int(r['MEMORY_SWAP_PEAK']),invocation=r['USER_INVOCATION_ID'],
                journal_message=r['MESSAGE'])


def release_scores(deadline,used):
    # Reuse the existing bounded CPU sidecar lane. No scheduler replacement.
    remaining=int(min(1190-used,deadline-time.monotonic()-4))
    if remaining<=5:raise TimeoutError('no remaining approved H600 CPU/wall time')
    args=['/usr/bin/python3','-B',str(SIDECAR),'reserve',SIDE_UNIT,'2','6','3072','0']
    reservation=call(*args)
    write(RUN/'score-reserved.json',dict(reserve=reservation.stdout.strip(),gpu=False))
    cmd=['systemd-run','--user','--no-block','--service-type=exec','--unit='+SIDE_UNIT.removesuffix('.service')]
    for p in ('MemoryMax=3G','MemoryHigh=2500M','MemorySwapMax=0','CPUQuota=100%','CPUAffinity=6','Nice=19',
             'IOSchedulingClass=idle','KillMode=control-group','OOMPolicy=kill','Restart=no','TimeoutStopSec=4',
             'WorkingDirectory='+str(HERE),'RuntimeMaxSec='+str(remaining),'UMask=0077'):
        cmd+=['-p',p]
    cmd+=['--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
          '--setenv=OPENBLAS_NUM_THREADS=1','/usr/bin/python3','-B',str(Path(__file__).resolve()),'score']
    call(*cmd)


def run_phase(mode,pin,pre_sha):
    t0=time.monotonic();f=int(os.environ['MMD_GPU_LOCK_FD']);cap=CAP[mode]
    if not os.path.samefile(f'/proc/self/fd/{f}',LOCK):raise ValueError('only the authorized existing FIFO may dispatch')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rec=RUN/(mode+'-release.json')
    if rec.exists() or (RUN/mode).exists():raise ValueError('one execution only')
    if mode=='export':
        fit=read(RUN/'fit-release.json')
        if fit['outcome']!='PHASE_PASS':
            write(rec,dict(outcome='SKIPPED_NO_VERIFIED_EPOCH10',gpu=False,fit_sha=sha(RUN/'fit-release.json')))
            return 0
    name='mmd-'+ID+'-'+mode+'.service'
    bad=None;before=None;after=None;p=None;rc=None;acct=None;groups=set();samples=[];plan=None;rid=None;fsha=None
    def check():
        q=unit_info(name)
        if q.get('ControlGroup'):groups.add(q['ControlGroup'])
        return q
    try:
        prep=read(RUN/'preflight.json')
        if sha(RUN/'preflight.json')!=pre_sha or prep['manifest_sha256']!=pin or prep['approval']!=AUTH:
            raise ValueError('missing approved manifest/preflight binding')
        verify(RUN/'inputs.json',pin)
        for a in read(RUN/'inputs.json')['files']:
            if Path(a['path']).name=='official.pth':continue # actual model loader checks original SHA again
            verify(ROOT/a['path'],a['sha256'])
        assert_upstream()
        verify(RUN/'comparison-lock.json',prep['comparison_sha256'])
        verify(RUN/'h-images-only.json',prep['h_manifest_sha256'])
        permit_path=RUN/(mode+'.permit.json')
        if mode=='fit':
            verify(permit_path,prep['fit_permit_sha256'])
        else:
            end=RUN/'fit'/'final-native.pth'
            verify(end,fit['endpoint_sha256'])
            x=permit(mode)
            x.update(dataset='H600_LOCKED_SCORE_ONLY',manifest_sha256=prep['h_manifest_sha256'],endpoint_sha256=fit['endpoint_sha256'])
            write(permit_path,x)
        m=importlib.util.spec_from_file_location('host_admission',GUARD)
        guard=importlib.util.module_from_spec(m);m.loader.exec_module(guard)
        with guard.one_recovery_lease():
            before=gpu()
            if before['apps'] or check()['ActiveState'] not in ('inactive','failed'):raise RuntimeError('preceding GPU not safely released')
            plan=guard.await_low_pressure(receipt=samples.append,check=lambda:None,timeout=15,memory_limit=cap['ram'],
                                           minimum_memory=5*G,swap_limit=0,requested_swap=0)
            deadline=t0+cap['gpu']-22
            dur=int(deadline-time.monotonic())
            if dur<=20:raise TimeoutError('no budget for the only fixed run')
            props=['CPUQuota=100%','MemoryAccounting=yes','Nice=10','IOWeight=25','KillMode=control-group',
                'OOMPolicy=kill','Restart=no','SendSIGKILL=yes','UMask=0077','TasksMax=40','TimeoutStopSec=4',
                'RuntimeMaxSec='+str(dur),'WorkingDirectory='+str(HERE)]+guard.property_args(plan)
            env=dict(MMD_TRANSFER_DISPATCH_PID=str(os.getpid()),MMD_TRANSFER_DISPATCH_FD=str(f),
                MMD_TRANSFER_DEADLINE=str(deadline),CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',
                MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(B143/'tx-pure'),
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
            cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+name.removesuffix('.service')]
            for z in props:cmd+=['-p',z]
            for k,v in env.items():cmd+=['--setenv='+k+'='+v]
            cmd += [str(PY),'-Bu',str(HERE/'formal_transfer.py'),mode,str(B143/'upstream'),str(B143/'input'/'official.pth'),
                    str(permit_path),str(RUN/mode),sha(permit_path)]
            if mode=='export':
                cmd+=['--manifest',str(RUN/'h-images-only.json'),'--endpoint',str(end)]
            p=subprocess.Popen(cmd)
            h=guard.RuntimeGuard(samples.append,interval=8)
            while True:
                left=deadline-time.monotonic()
                if left<=0:raise TimeoutError('hard phase GPU lease')
                try:rc=p.wait(timeout=min(8,left));break
                except subprocess.TimeoutExpired:
                    cg=check();h.check()
                    if cg.get('InvocationID'):rid=cg['InvocationID']
                    # The unit is quota-limited to one CPU. Fit's lower GPU cap
                    # already dominates its aggregate CPU hard cap.
    except Exception as e:bad=repr(e)
    finally:
        try:
            tail=check()
            if p is not None and (p.poll() is None or populated(groups)):
                call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',name,ok=False)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            if before is not None:
                until=min(t0+cap['gpu']-3,time.monotonic()+14)
                while time.monotonic()<until:
                    if not populated(groups) and check()['ActiveState'] in ('inactive','failed'):
                        a=gpu()
                        if not a['apps'] and a['uuid']==before['uuid'] and a['used_mib']<=before['used_mib']+160:
                            after=a;break
                    time.sleep(.5)
        except Exception as e:bad=bad or repr(e)
    if p is not None:
        try:
            acct=unit_receipt(name)
            if rid and acct['invocation']!=rid:raise ValueError('accounting from different unit invocation')
        except Exception as e:bad=bad or repr(e)
    elapsed=time.monotonic()-t0
    safe=after is not None or (before is None and p is None)
    size=sum(x.stat().st_size for x in (RUN/mode).rglob('*') if x.is_file())
    try:
        if mode=='fit':
            y=read(RUN/'fit'/'finished.json')
            if y['updates']!=7000 or y['scope']!='fit' or y['profile']!='last_stage':raise ValueError('not fixed epoch10')
            fsha=y['final_sha256'];verify(RUN/'fit'/'final-native.pth',fsha)
        else:
            y=read(RUN/'export'/'native-H600.json')
            if len(y['rows'])!=600 or y['endpoint']!=fit['endpoint_sha256']:raise ValueError('not final locked H600 native output')
            fsha=sha(RUN/'export'/'native-H600.json')
    except Exception as e:bad=bad or repr(e)
    # Account an entire supervisor wall interval as CPU upper bound, conservative
    # even if journal only counts the one numerics cgroup.
    cpu_hi=None if not acct else acct['cpu_seconds']+elapsed+(prep['cpu_seconds'] if mode=='fit' else 0)
    done=(bad is None and rc==0 and safe and acct and
          acct['mem_peak']<=cap['ram'] and acct['swap_peak']==0 and elapsed<min(cap['gpu'],cap['wall']) and
          cpu_hi<cap['cpu'] and size<=cap['disk'])
    write(rec,dict(outcome='PHASE_PASS' if done else 'PHASE_ENGINEERING_OR_RESOURCE_STOP',mode=mode,authorization=AUTH,
        gpu_lock_seconds=elapsed,cpu_upper_bound_seconds=cpu_hi,accounting=acct,fit_samples=samples,limits=cap,
        host_plan=plan,exit_code=rc,new_result_disk_bytes=size,error=bad,safe=safe,
        endpoint_sha256=fsha if mode=='fit' else None,native_h600_sha256=fsha if mode=='export' else None,
        wall_start_monotonic=t0,wall_deadline_monotonic=t0+cap['wall'],h600_labels_read=False,test1000_read=False))
    if done and mode=='export':
        try:release_scores(t0+cap['wall'],cpu_hi)
        except Exception as e:
            write(RUN/'score-handoff-stop.json',dict(outcome='SCORE_HANDOFF_BLOCKED_SEALED_GPU_EXPORT_KEPT',error=repr(e)))
    return 0 if safe else 1


def score():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not os.environ.get('INVOCATION_ID'):
        raise ValueError('authorized isolated CPU sidecar only')
    t=time.monotonic()
    out=RUN/'score.json'
    try:
        exp=read(RUN/'export-release.json'); p=read(RUN/'preflight.json')
        if exp['outcome']!='PHASE_PASS' or exp['mode']!='export' or read(RUN/'comparison-lock.json')['mode']!='STANDALONE_NATIVE_ONLY':
            raise ValueError('no fixed export/comparator')
        verify(RUN/'comparison-lock.json',p['comparison_sha256'])
        pred_path=RUN/'export'/'native-H600.json'; verify(pred_path,exp['native_h600_sha256'])
        verify(HTRUTH,TRUTH);verify(HERE/'e05_competition_eval.py',SCORER)
        from e05_competition_eval import Box,valid_box,score_competition
        g=json.loads(gzip.decompress(HTRUTH.read_bytes()))['truth']; rows=read(pred_path)
        if set(g)!=set(rows['rows']) or len(g)!=600 or sum(map(len,g.values()))!=4028:
            raise ValueError('H600 official GT identity mismatch')
        def parse(a):return {s:[Box(int(q[0]),tuple(q[1:5]),float(q[5])) for q in v] for s,v in a.items()}
        pred=parse(rows['rows'])
        if any(len(a)>100 or not all(map(valid_box,a)) for a in pred.values()):raise ValueError('invalid locked output')
        metrics=score_competition(parse(g),pred)
        if time.monotonic()>=exp['wall_deadline_monotonic']:raise TimeoutError('H600 total wall budget')
        write(out,dict(outcome='SCORED_NATIVE_ONLY',comparison_lock=read(RUN/'comparison-lock.json'),images=600,gt=4028,
           metrics=metrics,candidate_sha256=exp['native_h600_sha256'],endpoint_sha256=rows['endpoint'],
           official_label_sha256=TRUTH,scorer_sha256=SCORER,score_wall=time.monotonic()-t,cpu=time.process_time(),
           no_score_selection=True,test1000_read=False,production_started=False))
    except Exception as e:
        write(RUN/'score-failure.json',dict(outcome='SCORE_ONLY_ENGINEERING_STOP_SEALED_GPU_OUTPUT_KEPT',error=repr(e)))
        raise


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='preflight':preflight(sys.argv[2]);sys.exit(0)
    if len(sys.argv)==4 and sys.argv[1] in CAP:sys.exit(run_phase(*sys.argv[1:]))
    if sys.argv[1:]==['score']:score();sys.exit(0)
    raise SystemExit('one approved fit, dependent export and CUDA-hidden CPU scoring only')
