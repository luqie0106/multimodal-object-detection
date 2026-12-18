"""One separately approved Train1400 stage-3 Co-Deformable-DETR admission."""
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,re,resource,subprocess,sys,time

G=1<<30
ROOT=Path.home()/'projects/mmd'
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
OLD=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
SHARED=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
Q=ROOT/'runs/ops/training-queue'
IDENT='astra-codetr-swinb-last-stage-20261218a'
UNIT='mmd-'+IDENT+'.service'
AUTH='Sentinel_410363bb54f8819181842a1457caf227'
CARD='Sentinel_c58956f5875c819195dd485dd1bec662'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
TERM_SHA='cb9a82578b288d55b3073b4e0f266aaef728b56588be4506df22b82da3349846'
POLICY_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
FORMAL='ecd00a9acf58bcf0eddf3edd74d3a8efdb9f1482'
PUBLIC_PRE='08bb0ffc5cd93f80f3a42fcca44034e7bc65bf3c'
GPULIM, CPULIM, WALLLIM=360,600,600
WORK=331
HARD_RES=int(7.35*G)
MODEL='56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba'
ANN='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'


def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):d.update(b)
    return d.hexdigest()


def read(path):return json.loads(path.read_bytes())


def write(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def call(*cmd,ok=True,timeout=6):
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
    if ok and p.returncode:raise RuntimeError(cmd[0]+' failed: '+p.stderr[-600:])
    return p


def assert_upstream():
    p=OLD/'upstream'
    if call('git','--no-replace-objects','-C',str(p),'rev-parse','HEAD').stdout.strip()!='26653521e47157fdd819e764b4bb949057ea9f3b':
        raise ValueError('original official source drift')
    if call('git','-C',str(p),'status','--porcelain','--untracked-files=no').stdout.strip():
        raise ValueError('original official source has modified tracked files')
    if sha(OLD/'result/complete.json')!=TERM_SHA:
        raise ValueError('original B admission receipt drift')
    b=read(OLD/'result/complete.json')
    if b['outcome']!='ADMITTED_NOT_LONG_TRAIN' or not b['independent_task_may_continue']:
        raise ValueError('original exact model not admitted')


def children_cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime


def preflight(manifest_sha):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU preflight must hide CUDA')
    if not re.fullmatch(r'[a-f0-9]{64}',manifest_sha):raise ValueError('expected independent full manifest SHA')
    if (RUN/'preflight.json').exists():raise ValueError('same preparation already sealed')
    started=time.monotonic();cpu=time.process_time();child_cpu=children_cpu()
    y=call('/usr/bin/python3','-B',str(HERE/'asset_sha_preflight.py'),'--root',str(ROOT),'--manifest',str(RUN/'inputs.json'),
           '--manifest-sha256',manifest_sha,'--max-total-bytes',str(520_000_000),timeout=25)
    assert_upstream()
    if not y.stdout.startswith('PASS: ') or manifest_sha not in y.stdout:
        raise ValueError('no real preflight witness '+y.stdout[-600:])
    # Read current exact policy once; no equality rerun, heavy model loading or GPU call here.
    permit=dict(owner_approval=AUTH,card=CARD,schema='codetr-swinb-formal-transfer-v1',
                profile='last_stage',mode='probe',updates=10,output=str(RUN/'result'),
                entry_sha256=sha(HERE/'formal_transfer.py'),profile_code_sha256=sha(HERE/'transfer_profiles.py'),
                parent_sha256=MODEL,fit_annotation_sha256=ANN,input_area_side=1024,accumulation=2,
                allowed_reserved_bytes=HARD_RES,gpu_lock_seconds=GPULIM)
    write(RUN/'permit.json',permit)
    write(RUN/'preflight.json',dict(outcome='PASS_CPU_ASSET_SHA_PREFLIGHT',manifest_sha256=manifest_sha,tool_commit=PUBLIC_PRE,
          formal_source=FORMAL,invocation=y.stdout.strip(),permit_sha256=sha(RUN/'permit.json'),
          wall_seconds=time.monotonic()-started,counted_preflight_cpu_seconds=time.process_time()-cpu+children_cpu()-child_cpu+10,
          initial_cpu_bound_seconds=10,initial_wall_bound_seconds=25,no_cuda=True))
    spec=dict(id=IDENT,authorized=True,authorization=AUTH,cwd=str(HERE),gpu=True,
              directory=str(RUN/'fifo'),stages=[dict(name='last-stage-ten-updates',argv=['/usr/bin/python3','-B',
              str(HERE/'dispatch_last_stage.py'),'dispatch',manifest_sha,sha(RUN/'preflight.json')])])
    write(RUN/'queue.release.json',spec)


def control():
    x=call('systemctl','--user','show',UNIT,'-p','ActiveState','-p','SubState','-p','ControlGroup','-p','Result',
           '-p','ExecMainStatus','-p','CPUUsageNSec','-p','MemoryPeak','-p','MemorySwapPeak',ok=False)
    s=dict(v.split('=',1) for v in x.stdout.splitlines() if '=' in v)
    if not s:raise RuntimeError('systemd receipt unavailable')
    return s


def gpu():
    p=call('nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits').stdout.strip().splitlines()
    if len(p)!=1:raise RuntimeError('expected one TX training GPU')
    u,m=p[0].split(',')
    a=call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits').stdout.strip().splitlines()
    return dict(uuid=u.strip(),used_mib=int(m),apps=[x for x in a if x.strip().isdigit()])


def populated(groups):
    for g in groups:
        p=Path('/sys/fs/cgroup')/g.lstrip('/')/'cgroup.events'
        try:
            if dict(a.split() for a in p.read_text().splitlines()).get('populated')!='0':return True
        except FileNotFoundError:pass
    return False


def dispatch(pin,pre_sha):
    t0=time.monotonic();cpu0=time.process_time()
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    if not os.path.samefile(f'/proc/self/fd/{fd}',LOCK):raise ValueError('dispatch needs original shared queue lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    terminal=RUN/'complete.json'
    if terminal.exists() or (RUN/'result').exists():raise FileExistsError('no repeated admission')
    pre=None;post=None;st={};groups=set();bad=None;proc=None;rc=None;plan=None;samples=[]; pf={}
    def stats():
        s=control()
        if s.get('ControlGroup'):groups.add(s['ControlGroup'])
        return s
    try:
        pf=read(RUN/'preflight.json')
        if not all([pf['outcome']=='PASS_CPU_ASSET_SHA_PREFLIGHT',sha(RUN/'preflight.json')==pre_sha,
                    pf['manifest_sha256']==sha(RUN/'inputs.json')==pin,sha(RUN/'permit.json')==pf['permit_sha256'],
                    sha(SHARED)==POLICY_SHA]):raise ValueError('release or trusted CPU preflight drift')
        for f in read(RUN/'inputs.json')['files']:
            if Path(f['path']).name=='official.pth':continue # strictly reverified by the real model before use
            if sha(ROOT/f['path'])!=f['sha256']:raise ValueError('preflight input drift '+f['path'])
        assert_upstream()
        z=importlib.util.spec_from_file_location('recovery_guard',SHARED)
        policy=importlib.util.module_from_spec(z);z.loader.exec_module(policy)
        with policy.one_recovery_lease():
            pre=gpu()
            if pre['apps'] or stats()['ActiveState'] not in ('inactive','failed'):raise RuntimeError('GPU is not safely released')
            plan=policy.await_low_pressure(receipt=samples.append,timeout=14,memory_limit=9*G,
                   swap_limit=0,minimum_memory=5*G,requested_swap=0,check=lambda:None)
            remain=int(t0+WORK-time.monotonic())
            if remain<35:raise TimeoutError('too little shared lock time left')
            props=['CPUQuota=100%','CPUAccounting=yes','MemoryAccounting=yes','TasksMax=40','Nice=10','IOWeight=25',
                   'TimeoutStopSec=4','KillMode=control-group','OOMPolicy=kill','Restart=no','SendSIGKILL=yes',
                   'UMask=0077','WorkingDirectory='+str(HERE),'RuntimeMaxSec='+str(remain)]+policy.property_args(plan)
            env=dict(MMD_TRANSFER_DISPATCH_PID=str(os.getpid()),MMD_TRANSFER_DISPATCH_FD=str(fd),
                     MMD_TRANSFER_DEADLINE=str(t0+WORK),CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(OLD/'tx-pure'),
                     HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
            cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+UNIT.removesuffix('.service')]
            for prop in props:cmd+=['-p',prop]
            for n,v in env.items():cmd+=['--setenv='+n+'='+v]
            cmd += [str(PY),'-Bu',str(HERE/'formal_transfer.py'),'probe',str(OLD/'upstream'),str(OLD/'input'/'official.pth'),
                    str(RUN/'permit.json'),str(RUN/'result'),pf['permit_sha256']]
            proc=subprocess.Popen(cmd)
            guard=policy.RuntimeGuard(samples.append,interval=4)
            while True:
                left=t0+WORK-time.monotonic()
                if left<=0:raise TimeoutError('one approved probe deadline')
                try:rc=proc.wait(timeout=min(3,left));break
                except subprocess.TimeoutExpired:
                    st=stats();guard.check()
    except Exception as e:bad=repr(e)
    finally:
        try:
            st=stats()
            if proc is not None and (proc.poll() is None or populated(groups)):
                call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT,ok=False)
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if pre is not None:
                until=min(t0+GPULIM-2,time.monotonic()+17)
                while time.monotonic()<until:
                    st=stats()
                    if not populated(groups) and st['ActiveState'] in ('inactive','failed'):
                        a=gpu()
                        if a['uuid']==pre['uuid'] and not a['apps'] and a['used_mib']<=pre['used_mib']+160:post=a;break
                    time.sleep(.5)
        except Exception as e:bad=bad or repr(e)
    last=RUN/'result'/'finished.json'; progress=RUN/'result'/'progress.json'
    result=read(last) if last.exists() else {}
    elapsed=time.monotonic()-t0
    used=int(st['CPUUsageNSec'])/1e9 if st.get('CPUUsageNSec','').isdigit() else None
    cpu=None if used is None else used+time.process_time()-cpu0
    size=sum(f.stat().st_size for f in RUN.rglob('*') if f.is_file() and not f.is_symlink())
    safe=post is not None or (pre is None and proc is None)
    ok=(bad is None and rc==0 and result.get('updates')==10 and result.get('profile')=='last_stage' and safe and
        elapsed<=GPULIM and elapsed+pf['wall_seconds']+pf['initial_wall_bound_seconds']<=WALLLIM and cpu is not None and
        cpu+pf['counted_preflight_cpu_seconds']<=CPULIM and size<=int(.25*G))
    outcome=('ADMISSION_PASS_ONLY' if result.get('can_propose_10e') else 'TEN_STEPS_THROUGHPUT_OR_MEMORY_GATE_STOP') if ok else 'ENGINEERING_OR_RESOURCE_STOP'
    write(terminal,dict(outcome=outcome,owner=AUTH,card=CARD,profile='last_stage',updates=(read(progress)['updates'] if progress.exists() else 0),
          ap_measured=False,fit_started=False,test1000_read=False,h600_read=False,gpu_lock_seconds=elapsed,
          service_cpu_seconds=used,cpu_with_dispatch_seconds=cpu,preflight_cpu_seconds=pf.get('counted_preflight_cpu_seconds'),
          release_wall_seconds=elapsed,new_disk_bytes=size,systemd=st,unit=UNIT,worker_exit=rc,error=bad,clean=post,
          safe_for_next=safe,plan=plan,samples=samples,manifest_sha256=pin,preflight_sha256=pre_sha,
          progress_sha256=sha(progress) if progress.exists() else None,finished_sha256=sha(last) if last.exists() else None))
    # Independent following L is not gated by B's throughput/scientific result.
    # Leave the serial queue paused if GPU cleanup cannot actually be established.
    return 0 if safe else 1


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='preflight':preflight(sys.argv[2]);sys.exit(0)
    if len(sys.argv)==4 and sys.argv[1]=='dispatch':sys.exit(dispatch(*sys.argv[2:]))
    raise SystemExit('one CPU preflight or one real FIFO dispatch only')
