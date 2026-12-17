"""P1 draft only; plan writes a spec, never queues."
   A dedicated systemd worker receives exactly one cumulative hard GPU budget."""
from pathlib import Path
import fcntl,hashlib,json,os,runpy,signal,subprocess as sp,sys,time
from extract import ROOT,JOB,RR,R20,C3,SRC_D,SRC_E,STEMS,sha,read
ID='nrf-20261217a';UNIT='mmd-'+ID+'.service'
OWNER='Sentinel_c0f48f4875fc819196d1cab547afcb61'
BUDGET=dict(gpu_s=1800,cpu_s=1800,wall_s=2400,mem=9<<30,vram=4<<30,disk=1<<30,swap=0)
NET=ROOT/'.r45-envs/ltdetr/bin/python'
RF=ROOT/'.r45-envs/rfdetr-lowenc/bin/python'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
FIFO=ROOT/'runs/ops/training-queue'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
S=Path(__file__).resolve().parent
THIS=S/'stage.py'
NAMES=['extract.py','relation.py','score.py','stage.py']
rf_model=ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages/rfdetr/models'
BIND={
    STEMS:'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
    R20/'D/effective_config.yml':'60f304d76decbe2a00541450274c9d7096f8853889b9976dd576d65c945e7a90',
    R20/'R/effective_config.json':'9c057d9dafb72079de38bc78a6feeb76e027e39b4f83e85a3b554a4a343d961a',
    SRC_D/'engine/deim/deim_decoder.py':'9cd76c73320d18fab50423fcf1bcf0f13ce7446fe5d01a096f806e74ca5cb66d',
    SRC_E/'engine/edgecrafter/decoder.py':'78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef',
    C3/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml':'463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0',
    rf_model/'lwdetr.py':'965cff7657fbd379aae2872c2aa7aa28e525b1eb13ac117215ef9fe4c1507617',
    rf_model/'postprocess.py':'0e9a13190e559e517d84b2239ab034fa7bed5e1f6372b0a608c2a095c1b67b82',
}
def bindings():
    for p,h in BIND.items():assert sha(p)==h,p
    return {str(p.relative_to(ROOT)):h for p,h in BIND.items()}

def write(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('x') as fp:
        json.dump(value,fp,indent=2,allow_nan=False);fp.flush();os.fsync(fp.fileno())
    tmp.rename(path)

def plan():
    assert all((JOB/f'smoke-{k}B.pt').is_file() for k in 'DER')
    files={f:sha(S/f) for f in NAMES}
    seal={'source':files,'budget':BUDGET,'request':OWNER,'external_bindings':bindings(),
          'cpu_smoke':{k:sha(JOB/f'smoke-{k}B.pt') for k in 'DER'}}
    write(JOB/'sealed.json',seal)
    argv=[str(NET),'-Bu',str(THIS),'dispatch',sha(JOB/'sealed.json')]
    task=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              terminal_receipt=str(JOB/'complete.json'),resource_envelope=BUDGET,
              env={'CUDA_VISIBLE_DEVICES':''},stages=[dict(name='nrf_frozen',argv=argv,resume_argv=argv)])
    q=runpy.run_path(str(ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'))
    assert q['DEFAULT']==str(FIFO) and q['GPU_LOCK']==str(LOCK)
    q['validate'](task);write(JOB/'spec.json',task)
    print('Plan only',sha(JOB/'spec.json'),flush=True)

def valid(seal):
    assert seal==sha(JOB/'sealed.json')
    d=read(JOB/'sealed.json')
    assert d['budget']==BUDGET and d['request']==OWNER and d['external_bindings']==bindings()
    assert all(sha(S/f)==h for f,h in d['source'].items())
    assert [r['spec']['id'] for r in read(FIFO/'state.json')['tasks'] if r['status']=='running']==[ID]

def dispatch(tag):
    valid(tag)
    p=JOB/'complete.json'
    if p.exists():assert read(p)['seal']==tag;return
    claim=JOB/'started'
    if claim.exists():raise RuntimeError('previous launch exists; do not rerun GPU')
    claim.touch(exist_ok=False)
    props=['Type=exec','RuntimeMaxSec=2396s','MemoryMax=9G','MemorySwapMax=0','CPUQuota=150%',
           'Nice=19','IOSchedulingClass=idle','Restart=no','KillMode=control-group','TimeoutStopSec=3','UMask=0077',
           'StandardOutput=append:'+str(JOB/'service.log'),'StandardError=append:'+str(JOB/'service.log')]
    rc=sp.run(['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
               *('--property='+s for s in props),str(NET),'-Bu',str(THIS),'service',tag]).returncode
    if not p.exists():
        assert sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode
        write(p,dict(seal=tag,outcome='ENGINEERING_STOP',error='no resource receipt',exit_code=rc))

def service(tag):
    valid(tag);t=time.monotonic()
    cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==BUDGET['mem'] and int((cg/'memory.swap.max').read_text())==0
    def cpu():return int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():return sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file())
    phases=[];held=0.;status='ENGINEERING_STOP';err=None
    def child(py,name,args,fd=None,deadline=None):
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1',
             'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONPATH':str(ROOT),
             'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '','MMD_GPU_LOCK_FD':str(fd),'MMD_NRF_DEADLINE':str(deadline)}
        start=time.monotonic();c=cpu()
        with (JOB/(name+'.log')).open('xb') as log:
            pr=sp.Popen([str(py),'-Bu',str(S/args[0]),*args[1:]],env=env,stdout=log,stderr=sp.STDOUT,cwd=ROOT,
                        start_new_session=True,pass_fds=() if fd is None else (fd,))
            try:
                while pr.poll() is None:
                    assert cpu()<BUDGET['cpu_s']-5 and time.monotonic()-t<BUDGET['wall_s']-5 and disk()<BUDGET['disk']
                    if deadline is not None:assert time.monotonic()<deadline-3
                    time.sleep(.5)
            finally:
                if pr.poll() is None:
                    os.killpg(pr.pid,signal.SIGTERM)
                    try:pr.wait(timeout=1)
                    except sp.TimeoutExpired:os.killpg(pr.pid,signal.SIGKILL);pr.wait()
                phases.append(dict(stage=name,cpu_s=cpu()-c,wall_s=time.monotonic()-start,exit=pr.returncode))
        assert pr.returncode==0,name
    def sigterm(s,_):raise InterruptedError(s)
    signal.signal(signal.SIGTERM,sigterm)
    try:
        with LOCK.open("r+") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);begin=time.monotonic()
            try:
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=4).strip()
                for k in 'DER':
                    for f in 'BH':
                        # Reserve the final four minutes for the fixed head dose and export.
                        child(RF if k=='R' else NET,'export-'+k+f,('extract.py',k,f),lock.fileno(),begin+1560)
                child(NET,'relation-fit-eval',('relation.py','formal'),lock.fileno(),begin+BUDGET['gpu_s'])
            finally:held=time.monotonic()-begin;fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
        child(CPU,'score',('score.py',));status='COMPLETE'
    except BaseException as e:err=repr(e)
    receipt=dict(seal=tag,outcome=status,error=err,exit_code=int(status!='COMPLETE'),phases=phases,cpu_s=cpu(),
      wall_s=time.monotonic()-t,gpu_lock_s=held,new_bytes=disk(),ram=int((cg/'memory.peak').read_text()))
    write(JOB/'complete.json',receipt)
    return receipt['exit_code']

if __name__=='__main__':
    k=sys.argv[1]
    if k=='plan':plan()
    elif k=='dispatch':dispatch(sys.argv[2])
    elif k=='service':sys.exit(service(sys.argv[2]))
