"""One authorized scoring-only continuation of the sealed Z-ROI execution."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
RUN=ROOT/'runs/research'
QUEUE=ROOT/'runs/ops/training-queue'
FIFO=RUN/'ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
ID='z-roi-b700-20261216a-cpu-score'
UNIT='mmd-'+ID+'.service'
FIRST_ID='z-roi-b700-20261216a'
RESUME_ID=FIRST_ID+'-resume'
ORIGINAL=RUN/RESUME_ID
OLDER=RUN/FIRST_ID
ORIG_SHA='38ba4b4bbdf84dacecb76463fcc2b311b8dbb658cb5f6334ace04754a87b9810'
FIRST_SHA='e03eb30d1e5d4d23df148f5b0427ea63f16669f29e307a9b61315d33f5feb83e'
CROP_SHA='254a259369458fa3fcf39ba25d95e88c82db7813c474ed398d91f7dc01be6033'
PROTOCOL='1db42c4fa7ae962f2d603989d48d29d66d682b10'
APPROVAL='Sentinel_078d26cf9aa08191bdc624362a41633d'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
ORIG_BUILD=RUN/'rf2-a-to-f-20261216a/run.jsonl'
LIMITS=dict(cpu_core_s=1440,wall_s=1800,gpu_lock_s=900,memory_bytes=8<<30,
            reserved_bytes=4<<30,disk_bytes=1<<30)
# First two formal launches charged using the slightly larger service accounting.
# Diagnosis charged conservatively and separately (two timed read-only probes
# 4.21+4.40 kernel-s, plus import/metadata checks; no scoring or GPU).
CHARGED=dict(cpu_core_s=5.229+133.231+12.,wall_s=6.849+118.409+30.,
             gpu_lock_s=116.15001371200196,disk_bytes=26398720)
REMAIN={k:v-CHARGED.get(k,0) for k,v in LIMITS.items()}
HOLDS={'ecdet-dense-a700-20261216a','rf2-full-after-irx-deferred-20261216a'}
TERMINAL={'done','skipped','cancelled'}
M=time.monotonic


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def read(p): return json.loads(p.read_text())


def write(p,obj):
    t=p.with_suffix('.tmp')
    with t.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2,ensure_ascii=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    t.replace(p)


def ready():
    r=read(SRC/'ready.json')
    assert r['approval']==APPROVAL and r['protocol']==PROTOCOL and len(r['source'])==40
    assert set(r['files_sha256'])=={'common.py','score.py','cpu_recovery.py'}
    assert all(sha(SRC/p)==a for p,a in r['files_sha256'].items())
    assert JOB==RUN/ID and CPU.is_file()
    return r


def order(q,ix,finished):
    assert not q['paused'] and HOLDS<=q['task_holds'].keys()
    assert all(t['status']=='cancelled' and t['stage']==0 and not t.get('pid')
               for t in q['tasks'] if t['spec']['id'] in HOLDS)
    d={t['spec']['id']:t['status'] for t in q['tasks'][:ix]}
    for k in (FIRST_ID,RESUME_ID): assert d[k]=='done'
    assert all(v in (TERMINAL if finished else TERMINAL|{'queued','running'}) for v in d.values())
    return {k:v for k,v in d.items() if k.startswith(('z-roi','sib','da0','e-side'))}


def add():
    r=ready()
    spec=importlib.util.spec_from_file_location('original_fifo',FIFO)
    fifo=importlib.util.module_from_spec(spec);spec.loader.exec_module(fifo)
    assert str(QUEUE)==fifo.DEFAULT
    argv=['/usr/bin/python3','-Bu',str(SRC/'cpu_recovery.py'),'dispatch']
    task=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='z_roi_score_only',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    fifo.validate(task)
    with fifo.state(QUEUE) as q:
        assert all(t['spec']['id']!=ID for t in q['tasks'])
        ahead=order(q,len(q['tasks']),False)
        write(JOB/'queue.json',dict(id=ID,source=r['source'],approval=APPROVAL,ahead=ahead,
                                   holds=sorted(HOLDS),task=task,charged_in_advance=CHARGED))
        q['tasks'].append(dict(spec=task,status='queued',stage=0,added=time.time()))
    print('QUEUE_ADD',ID,ahead,flush=True)


def dispatch():
    if (JOB/'service.json').exists():
        print('Preserved prior one-shot service response',flush=True);return
    r=ready()
    n=dict(unit=UNIT,source=r['source'],approval=APPROVAL,started=time.time())
    try:
        with (JOB/'invoked').open('x') as f:f.write(r['source']+'\n')
        q=read(QUEUE/'state.json')
        ix=next(i for i,t in enumerate(q['tasks']) if t['spec']['id']==ID and t['status']=='running')
        n['prior_terminal']=order(q,ix,True)
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
        other=subprocess.check_output(['systemctl','--user','list-units','--type=service','--state=running,activating',
                      '--no-legend','--no-pager'],text=True,timeout=5)
        assert not any(x.split()[0].startswith('mmd-') and x.split()[0]!='mmd-training-queue.service'
                       for x in other.splitlines() if x.strip()),'non-FIFO MMD service is running'
        n['affinity_cpu']=min(os.sched_getaffinity(0))
        log=JOB/'service.log'
        prop=['Type=exec','RuntimeMaxSec=1640s','TimeoutStopSec=2s','CPUAccounting=yes',
              'MemoryAccounting=yes','MemoryMax=8G','MemorySwapMax=0','Nice=19','IOSchedulingClass=idle',
              'CPUQuota=100%',f'CPUAffinity={n["affinity_cpu"]}','UMask=0077','TasksMax=6',
              'KillMode=control-group','LimitFSIZE=976M','Restart=no','StandardOutput=append:'+str(log),
              'StandardError=append:'+str(log)]
        env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
             'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',**{x+'_NUM_THREADS':'1' for x in
                  ('OMP','OPENBLAS','MKL','NUMEXPR','NUMBA')}}
        argv=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
              *['--property='+x for x in prop],*[f'--setenv={k}={v}' for k,v in env.items()],
              '/usr/bin/python3','-Bu',str(SRC/'cpu_recovery.py'),'score']
        n['argv']=argv
        p=subprocess.run(argv,text=True,capture_output=True,timeout=1644)
        n.update(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
        z=read(JOB/'complete.json')
        assert z['process_exit_code']==p.returncode and z['source']==r['source']
        n.update(outcome=z['outcome'],decision=z['decision'],complete_sha256=sha(JOB/'complete.json'))
    except Exception as e:
        n.update(outcome='ENGINEERING_STOP',error=repr(e))
    finally:
        p=subprocess.run(['systemctl','--user','is-active',UNIT],text=True,capture_output=True,timeout=5)
        assert p.stdout.strip() not in ('activating','active','deactivating')
        n['finished']=time.time()
        write(JOB/'service.json',n)
        print('TERMINAL',n['outcome'],flush=True)


def copy_seal():
    r=read(ORIGINAL/'complete.json')
    s=read(ORIGINAL/'service.json')
    a=read(OLDER/'complete.json')
    assert sha(ORIGINAL/'complete.json')==ORIG_SHA==s['hash']
    assert sha(OLDER/'complete.json')==FIRST_SHA
    assert s['service_exit']==r['process_exit_code']==1 and r['outcome']=='ENGINEERING_STOP'
    assert r['decision'] is None and r['stages']['reuse_sealed']['exit']==r['stages']['forward']['exit']==0
    assert r['stages']['score']['exit']==1 and r['source']=='4d1289e566f87723c275d7bc8b5ede38ba47f2e3'
    assert r['cumulative']['gpu_lock_seconds']==CHARGED['gpu_lock_s'] and r['cumulative']['new_bytes']==CHARGED['disk_bytes']
    assert r['resource_limits']['disk']==LIMITS['disk_bytes']
    old_argv=None
    for ln in ORIG_BUILD.open():
        if '"stage_start"' not in ln or '"name": "base"' not in ln: continue
        old_argv=json.loads(ln)['argv'];break
    assert old_argv is not None and str(CPU) in old_argv
    assert sha(SRC/'score.py')==sha(ORIGINAL/'source/score.py')
    assert sha(SRC/'common.py')==sha(ORIGINAL/'source/common.py')
    assets=('identity.json','windows.json','parity.json','admission.json','forward.json','crops.jsonl.gz')
    for key in assets:
        shutil.copyfile(ORIGINAL/key,JOB/key)
        assert sha(JOB/key)==r['assets'][key],key
    assert r['assets']['crops.jsonl.gz']==CROP_SHA==read(JOB/'forward.json')['crop_sha256']
    assert read(JOB/'identity.json')['plan_sha256']==r['assets']['windows.json']
    assert read(JOB/'parity.json')['whole_image_new_forwards']==0
    assert read(JOB/'admission.json')['passed'] and read(JOB/'forward.json')['physical_forwards']==1362
    # Keep immutable upstream identities exactly as used for export; no prediction
    # other than locked B700 enters this job. The official scorer checks B SHA/stat again.
    proof=read(JOB/'identity.json')
    for name,k in proof['verified'].items():
        p=Path(name); st=p.stat()
        assert [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==k['stat'] and sha(p)==k['sha256'],name
    return dict(first_terminal_sha=FIRST_SHA,resume_terminal_sha=ORIG_SHA,
                upstream_assets={k:r['assets'][k] for k in assets},historical_baseline_command=old_argv,
                crop_forwards_this_run=0,gpu_lock_this_run=False,score_byte_identical=True)


def service():
    r=ready(); start=M()
    with (JOB/'executed').open('x') as f:f.write(r['source']+'\n')
    cg=Path('/sys/fs/cgroup')/next(k[3:].lstrip('/') for k in
                    Path('/proc/self/cgroup').read_text().splitlines() if k.startswith('0::'))
    def cpu():
        return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():
        return sum(max(p.stat().st_size,p.stat().st_blocks*512)
                   for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())
    c0=cpu(); applied={}
    def guard():
        assert M()-start<REMAIN['wall_s']-5,'effective wall budget'
        assert cpu()-c0<REMAIN['cpu_core_s']-3,'effective CPU budget'
        assert disk()<REMAIN['disk_bytes'],'effective disk budget'
    def handle(sig,_): raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,handle)
    outcome='ENGINEERING_STOP'; dec=None; error=None; child=None
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
        assert len(os.sched_getaffinity(0))==1 and int((cg/'memory.max').read_text())==LIMITS['memory_bytes']
        assert int((cg/'memory.swap.max').read_text())==0
        p=copy_seal()
        env=os.environ.copy();env['NUMBA_CACHE_DIR']=str(JOB/'cache')
        envinfo=subprocess.check_output([CPU,'-Bu','-c',
            'import json, sys, importlib.metadata as m, numpy, ensemble_boxes.ensemble_boxes_wbf as w; '
            'print(json.dumps(dict(exe=sys.executable,numpy=numpy.__version__,'
            'ensemble_boxes=m.version("ensemble-boxes"),numpy_file=numpy.__file__,wbf_file=w.__file__)))'],
            text=True,env=env,timeout=15)
        info=json.loads(envinfo)
        assert info['exe']==str(CPU) and info['numpy']=='1.26.4' and info['ensemble_boxes']=='1.0.11'
        assert all(Path(info[k]).is_relative_to(CPU.parent.parent) for k in ('numpy_file','wbf_file'))
        info['wbf_sha256']=sha(Path(info['wbf_file']))
        p.update(runtime=info, charged=CHARGED, limits_remaining=REMAIN)
        write(JOB/'bridge.json',p);guard()
        cmd=[CPU,'-Bu',SRC/'score.py','score']
        with (JOB/'score.log').open('xb') as fh:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while child.poll() is None:
                    guard();time.sleep(.25)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try: child.wait(.3)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait(1)
        assert child.returncode==0,f'locked scorer exited {child.returncode}'
        z=read(JOB/'report.json')
        dec=z['decision']; assert dec in ('STOP','MATURE_REVIEW_ONLY')
        applied={k:sha(JOB/k) for k in ('bridge.json','report.json','ap_arrays.npz','formal.json.gz','lineage.json.gz')}
        guard(); outcome='COMPLETE'
    except BaseException as e:
        error=repr(e); traceback.print_exc()
        dec=None
    finally:
        used=dict(cpu_core_s=cpu()-c0,wall_s=M()-start,gpu_lock_s=0.,disk_bytes=disk())
        if (JOB/'bridge.json').is_file() and 'bridge.json' not in applied:
            applied['bridge.json']=sha(JOB/'bridge.json')
        write(JOB/'complete.json',dict(source=r['source'],approval=APPROVAL,protocol=PROTOCOL,
            outcome=outcome,error=error,decision=dec,process_exit_code=int(outcome!='COMPLETE'),
            score_exit_code=None if child is None else child.returncode,count_gpu_forwards=0,gpu_visible=False,
            limits=LIMITS,pre_charged=CHARGED,cpu_recovery_only=used,cumulative={k:v+CHARGED[k] for k,v in used.items()},
            peak_ram_bytes=int((cg/'memory.peak').read_text()),swap_max=int((cg/'memory.swap.max').read_text()),
            output_sha256=applied))
    raise SystemExit(int(outcome!='COMPLETE'))


if __name__=='__main__': {'add':add,'dispatch':dispatch,'score':service}[sys.argv[1]]()
