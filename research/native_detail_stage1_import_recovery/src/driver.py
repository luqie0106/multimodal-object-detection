"""Single authorized job in the existing MMD FIFO. No direct training invocation from a shell."""
import datetime,fcntl,importlib.util,json,os,shutil,subprocess as sp,sys,time,signal,traceback
from pathlib import Path
from meta import S,J,ROOT,G,M,sha,load,verify,ASSETS
ID='native-detail-stage1-import-recovery-20261218a'
RECOVERY='Sentinel_65c7b60a75ec8191bb7d3a0b0a86d532'
OLD=J.parent/'native-detail-stage1-recovery-20261217a'
def record(name,elapsed,used,**kw):
    return dict(name=name,utc=time.time(),service_wall=elapsed,service_cpu=used,**kw)
def check_seal():
    assert sha(J/'prior.json')==sha(OLD/'complete.json')=='2ebbfc76e9a3211a6a8ab449ceb3cade7d8c2238f5408a5d8ed85bd1746ee382'
    assert sha(J/'teachers.json')==sha(OLD/'teachers.json')=='163fcfde9beaf01acc72fe32eafe320da96ba291885127329a0ad058b384e07d'
    meta=load(J/'teachers.json')
    assert sha(J/'bank.pt')==meta['targets'] and sha(J/'windows.json')==meta['windows']
    return meta

APPROVAL='Sentinel_ba46d238a3e081919f7f8ad8ab6325f7'
UNIT='mmd-'+ID+'.service'
Q=ROOT/'runs/ops/training-queue'
FIFO=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
BUDGET=dict(gpu_s=2100,cpu_core_s=4200,service_wall_s=3600,memory_bytes=9<<30,reserved_bytes=int(6.5*(1<<30)),disk_bytes=3<<30,swap_max=0)
def carried(prior,reg):
    # The prior top-level totals already include the original attempt, its first
    # recovery/reuse check, and the failed H launch. Do not sum nested receipts.
    # The original synthetic smoke was separately reported, not in those totals.
    s=prior['prior']['synthetic']
    return {'gpu_s':prior['gpu_lock_seconds'], 'cpu_s':prior['cpu_core_seconds']+s['cpu_s']+reg['cpu_s'],
            'wall_s':prior['wall_seconds']+s['wall_s']+reg['wall_s'],
            'disk':prior['new_bytes'], 'memory':prior['memory_peak'],'swap':prior['swap_peak']}
NOW=time.monotonic
os.umask(0o077)
def write(path,data):
    tmp=path.with_name(path.name+'.part')
    with tmp.open('x') as f:
        json.dump(data,f,allow_nan=False,ensure_ascii=False,indent=2)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def command(*argv):return sp.check_output(argv,text=True,timeout=10).strip()
def ownership():
    q=load(Q/'state.json');running=[t['spec']['id'] for t in q['tasks'] if t['status']=='running']
    assert running==[ID],running
def source():
    check=load(S/'manifest.json')
    assert J==ROOT/'runs/research'/ID and check['approval']==APPROVAL
    assert all(sha(S/k)==v for k,v in check['sources'].items())
    assert sha(J/'smoke-cpu.log')=='68f941fb63866df3ba90e6f4211f36656a200d95fac741fe257a538651e3cb70'
    assert sha(J/'regression.json')==check['regression'] and load(J/'regression.json')['pass']
    return sha(S/'manifest.json')
def fifo(append):
    tag=source();check_seal()
    prior=verify(False); accumulated=carried(load(J/'prior.json'),load(J/'regression.json'))
    assert all(accumulated[k] < BUDGET[b] for k,b in (('gpu_s','gpu_s'),('cpu_s','cpu_core_s'),('wall_s','service_wall_s'),('disk','disk_bytes')) )
    assert PY.is_file() and PROD.is_file() and LOCK.exists()
    assert command('systemctl','--user','is-active','mmd-training-queue.service')=='active'
    assert command('loginctl','show-user',str(os.getuid()),'-p','Linger','--value')=='yes'
    assert not (J/'attempt').exists() and not (J/'complete.json').exists()
    spec=importlib.util.spec_from_file_location('q_native',FIFO)
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    assert q.DEFAULT==str(Q) and q.GPU_LOCK==str(LOCK)
    argv=['/usr/bin/python3','-Bu',str(S/'driver.py'),'dispatch',tag]
    task=dict(id=ID,directory=str(J/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
        terminal_receipt=str(J/'complete.json'),stages=[dict(name='paired_native_detail',argv=argv,resume_argv=argv)],
        env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
        resource_envelope=BUDGET,shared_lock_held_by='systemd child, GPU phase only')
    q.validate(task)
    receipt=dict(task=task,manifest=tag,unit=UNIT,approval=APPROVAL,prior=prior,accumulated=accumulated)
    if append:
        with q.state(Q) as state:
            assert not state['paused']
            assert not any(t['spec']['id']==ID or t['spec']['directory']==str(J/'fifo') for t in state['tasks'])
            ahead={t['spec']['id']:t['status'] for t in state['tasks'] if t['status'] not in ('done','cancelled','skipped')}
            assert all(v in ('running','queued') for v in ahead.values())
            receipt.update(queue_index=len(state['tasks'])+1,ahead=ahead,at=time.time())
            state['tasks'].append(dict(spec=task,status='queued',stage=0,added=time.time()))
        write(J/'queued.json',receipt)
    print(json.dumps(receipt,indent=2))
def active():
    return command('systemctl','--user','show',UNIT,'-p','ActiveState','--value') in ('active','activating','deactivating')
def dispatch(tag):
    note={'unit':UNIT,'start':time.time(),'manifest':tag}
    try:
        ownership()
        assert tag==source() and 'MMD_GPU_LOCK_FD' not in os.environ
        if (J/'complete.json').exists():
            note['reused_terminal']=True
        elif (J/'dispatch.claim').exists():
            while active():time.sleep(3)
        else:
            (J/'dispatch.claim').touch(exist_ok=False)
            available=int(BUDGET['service_wall_s']-carried(load(J/'prior.json'),load(J/'regression.json'))['wall_s']-4)
            props=['Type=exec','TimeoutStopSec=3',f'RuntimeMaxSec={available}s','CPUAccounting=yes','MemoryAccounting=yes',
                   'MemoryMax=9G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity=2 3','Nice=19','IOSchedulingClass=idle',
                   'UMask=0077','TasksMax=65','KillMode=control-group','Restart=no',
                   'StandardOutput=append:'+str(J/'service.log'),'StandardError=append:'+str(J/'service.log')]
            cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
                 *['--property='+v for v in props],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
                 '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','/usr/bin/python3','-Bu',str(S/'driver.py'),'service',tag]
            run=sp.run(cmd,timeout=3605,capture_output=True,text=True)
            note.update(exit_code=run.returncode,stderr=run.stderr,stdout=run.stdout,argv=cmd)
        receipt=load(J/'complete.json')
        assert receipt['manifest']==tag
        note.update(receipt_sha256=sha(J/'complete.json'),result=receipt['outcome'])
    except BaseException as e:
        note['error']=repr(e)
        if not active() and not (J/'complete.json').exists():
            write(J/'complete.json',dict(outcome='ENGINEERING_STOP',unit=UNIT,error=repr(e),exit_code=1,manifest=tag))
    finally:
        if active():raise RuntimeError('child still active; cannot release FIFO')
        note['end']=time.time();write(J/'dispatch.json',note)
        print('FIFO terminal handoff',note,flush=True)
    # Control transport finishes even on non-overlapping failures. q status consumes complete.json directly.
def service(tag):
    start=NOW();(J/'attempt').touch(exist_ok=False)
    cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    def usage():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def mem(k):return int((cg/k).read_text().strip())
    def disk():return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in J.rglob('*') if not p.is_symlink() and p.is_file())
    def event(name,**kw):
        with (J/'progress.jsonl').open('a') as f:f.write(json.dumps(record(name,NOW()-start,usage(),**kw))+'\n')
    def budget():
        if NOW()-start+acc['wall_s']>BUDGET['service_wall_s']-6 or usage()+acc['cpu_s']>BUDGET['cpu_core_s']-6 or disk()+acc['disk']>BUDGET['disk_bytes']-64*(1<<20):raise TimeoutError('Cumulative CPU/wall/disk envelope')
    prior=load(J/'prior.json');reg=load(J/'regression.json');acc=carried(prior,reg);phases=[];gpu=0.;verdict=None;failure=None;outcome='ENGINEERING_STOP'
    def launch(name,executable,entry,args=(),deadline=None):
        budget();gpu_phase=deadline is not None
        env=os.environ.copy()
        for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
            env[k]='2' if gpu_phase else '1'
        env.update(CUDA_VISIBLE_DEVICES='0' if gpu_phase else '',NUMBA_CACHE_DIR=str(J/'cache'),PYTHONPATH=str(ROOT))
        if gpu_phase:env['NG_STAGE_DEADLINE']=str(deadline)
        cmd=[str(executable),'-Bu',str(S/entry),*args]
        if not gpu_phase:cmd=['taskset','-c',str(min(os.sched_getaffinity(0))),*cmd]
        event('start',stage=name);t=NOW();c=usage()
        with (J/(name+'.log')).open('xb') as f:
            proc=sp.Popen(cmd,env=env,cwd=ROOT,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    budget()
                    if gpu_phase and NOW()>deadline-3:raise TimeoutError('GPU budget')
                    time.sleep(.5)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=.5)
                    except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=1)
                p=dict(stage=name,exit=proc.returncode,seconds=NOW()-t,cpu=usage()-c)
                event('phase',**p);phases.append(p)
        if proc.returncode:raise RuntimeError(f'{name}: exit {proc.returncode}; see {name}.log')
    def term(sig,frame):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,term)
    try:
        assert source()==tag and UNIT in str(cg)
        ownership()
        assert mem('memory.max')<=BUDGET['memory_bytes'] and mem('memory.swap.max')==0
        event('service',approval=APPROVAL,limits=BUDGET,metadata=verify(True))
        assert shutil.disk_usage(J).free>4<<30
        teachers=check_seal()
        assert reg['pass'] and reg['bank']==teachers['targets'] and reg['cpu_s']<=30 and reg['wall_s']<=60
        phases.append(dict(stage='teachers',exit=0,reused_sha256=teachers['targets'],prior_receipt=sha(J/'prior.json')))
        event('reuse',**phases[0])
        with LOCK.open('r+') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);t=NOW()
            try:
                assert not command('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'), 'external CUDA owner'
                deadline=t+BUDGET['gpu_s']-acc['gpu_s']
                assert len(phases)==1
                for a in ('H','L'):
                    launch('train-'+a,PY,'nd_stage1_trainer.py',(a,),deadline)
                    assert load(J/a/'train.json')['updates']==700
                assert load(J/'H/aux.json')['flip_order_sha256']==load(J/'L/aux.json')['flip_order_sha256']
                assert {**load(J/'H/settings.json'),'arm':'L'}==load(J/'L/settings.json')
                for a in ('H','L'):
                    launch('B700-'+a,PY,'export.py',(a,),deadline)
                    launch('H600-'+a,PY,'h_export.py',(a,),deadline)
            finally:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN);gpu=NOW()-t
                event('released',gpu=gpu)
        assert gpu+acc['gpu_s']<BUDGET['gpu_s']
        for stage,executable,entry in [('B700-score',PY,'b_score.py'),('H600-score',PROD,'h_score.py')]:
            try:launch(stage,executable,entry)
            except RuntimeError as e:print('Retain independent score phase',str(e),flush=True)
        assert all(x['exit']==0 for x in phases) and len(phases)==9
        B=load(J/'b700.json');H=load(J/'h600.json')
        def summary(x):return {d:{k:s['point'][0] for k,s in v['delta'].items()} for d,v in x.items()}
        comparison={'B700':summary(B),'H600':summary(H)}
        positive=[d for d in ('P2E2','P13E2') if min(comparison['H600'][d][key] for key in ('H-C','H-L'))>0]
        verdict='REVIEW_ONLY' if positive else 'SCIENTIFIC_STOP'
        peak=max([load(J/'teachers.json')['reserved']]+[load(J/a/f)[k] for a in ('H','L') for f,k in [('train.json','peak_reserved_bytes'),('native.json','reserved_bytes'),('h600.json','reserved')]])
        assert peak<=BUDGET['reserved_bytes']
        write(J/'report.json',dict(approval=APPROVAL,manifest=tag,scientific_verdict=verdict,real_detail_positive=positive,
            deployment='unchanged full-image inference; no automatic expansion',mature='same H600; 229 images in shared A scene groups; true OOF S0, no SAM/Agree/HS',
            summary_pp=comparison,peak_reserved_bytes=peak,B700=B,H600=H))
        budget()
        assets={str(p.relative_to(J)):sha(p) for p in J.rglob('*') if p.is_file() and p.suffix in ('.pth','.pt','.json','.gz','.npz','.pkl') and not 'fifo' in p.parts}
        write(J/'assets.json',dict(files=assets,upstream={str(k):v for k,v in ASSETS.items()}))
        budget();outcome='COMPLETE'
    except BaseException as ex:
        failure=repr(ex);traceback.print_exc()
    finally:
        receipt=dict(outcome=outcome,scientific_verdict=verdict,error=failure,approval=APPROVAL,unit=UNIT,manifest=tag,
            budget=BUDGET,phases=phases,recovery=RECOVERY,prior=prior,regression=reg,
            accumulated_before_this_run=acc,gpu_lock_seconds=gpu+acc['gpu_s'],cpu_core_seconds=usage()+acc['cpu_s'],wall_seconds=NOW()-start+acc['wall_s'],
            memory_peak=max(mem('memory.peak'),acc['memory']),swap_peak=max(mem('memory.swap.peak'),acc['swap']),new_bytes=disk()+acc['disk'],
            report_sha256=sha(J/'report.json') if (J/'report.json').is_file() else None,exit_code=0 if outcome=='COMPLETE' else 1)
        write(J/'complete.json',receipt)
        print('TERMINAL',receipt,flush=True)
    return receipt['exit_code']
if __name__=='__main__':
    if sys.argv[1]=='plan':fifo(False)
    elif sys.argv[1]=='append':fifo(True)
    elif sys.argv[1]=='dispatch':dispatch(sys.argv[2])
    elif sys.argv[1]=='service':sys.exit(service(sys.argv[2]))
    else:raise ValueError('mode')
