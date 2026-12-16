"""Authorized once-only import-path continuation. All original prediction code stays unchanged."""
import fcntl, json, os, shutil, subprocess as sp, sys, time
from pathlib import Path
import run as orig
from sealed import ROOT, RUN, SOURCE, ANCHOR, atomic, sha
from recovered_a import verdict

UNIT='mmd-irx-realpair-hs-resume-20261216a.service'
OLD=orig.UNIT
AP='Sentinel_ca1cb36ec8948191bf631a5a6975a50b'
Q=ROOT/'runs/ops/training-queue'
P=Q/'rf2-irx-serial-20261216a'
sys.path.insert(0,str(P))
from fifo_gate import release, show, write, child_task
GATE=P/'irx.continuation.gate.json'
CHILD=P/'irx.continuation.child.json'
ID='irx-realpair-hs-continuation-20261216a'

def check():
    proofs={'anchor.json':'e0841f3973810ab747ff5e7cb4d4d15c96dac698e7b11a5500190f853e1a9619',
            'failure.json':'dc39a42cd0c89849d73994757eda3ad2b6f14f6a2b4d33031fdd041360fb9641',
            'fusion.log':'95faba0109190473c6aa3bd2d93f368e8ac7fe41b601d12345cbc2737aa960b1',
            'service.log':'ba6127ed67778da180b4440454869cc96d4b2ccd2b320a01f8cee31f703074b7'}
    assert all(sha(RUN/n)==h for n,h in proofs.items())
    old_child=P/'irx.recovered.child.json'
    assert sha(old_child)=='f62ead57cbdb59323eec83c8e4f21837c6e7020cbd818322c733df677674805d'
    old=show(OLD)
    assert old['ActiveState']=='failed' and old['MainPID']=='0' and old['ExecMainStatus']=='1'
    assert old['InvocationID']=='7e5c41444ca04dfcb67612000c854381'
    assert (RUN/'started').is_file()
    assert not any((RUN/n).exists() for n in ('continuation.started','paired_s0.json.gz','fusion.json','sam.json',
                                               'geometry-cache','delivery','package.json','complete.json'))
    assert not (SOURCE/'continue_once.py').is_symlink() and RUN.stat().st_mode & 0o077==0
    assert orig.rec(SOURCE/'handoff.json')==verdict()
    for f in ('SHA256SUMS','RECOVERY_SHA256SUMS'):
        sp.run(['sha256sum','-c','--quiet',f],cwd=SOURCE,check=True,timeout=10)
    tasks={x['spec']['id']:x for x in orig.rec(Q/'state.json')['tasks']}
    assert all(tasks[k]['status']=='cancelled' for k in
               ('rf2-full-after-irx-deferred-20261216a','ecdet-dense-a700-20261216a'))
    return proofs

def enqueue():
    assert not any(x.exists() for x in (GATE,CHILD,P/'irx.continuation.invoked',P/'irx.continuation.spec.json'))
    proofs=check()
    assert show(UNIT)['LoadState']=='not-found'
    argv=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'fifo']
    spec=dict(id=ID,directory=str(P/'irx-continuation-fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='gate',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                       OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    mp=P/'irx.continuation.spec.json'
    write(mp,spec)
    write(P/'irx.continuation.seal.json',dict(proofs=proofs,source_sha256=sha(Path(__file__)),approval=AP))
    sp.run([Q/'q','add',mp],check=True,timeout=10)

def fifo():
    if GATE.exists(): print(GATE.read_text(),flush=True); return
    try:
        with (P/'irx.continuation.invoked').open('x') as f:f.write(str(time.time()))
    except FileExistsError:
        write(GATE,dict(status='INTERRUPTED_NO_RETRY'));return
    try:
        seals=orig.rec(P/'irx.continuation.seal.json')
        assert seals['proofs']==check() and seals['approval']==AP and seals['source_sha256']==sha(Path(__file__))
        release()
        cmd=orig.rec(P/'irx.systemd.json')['argv'].copy()
        cmd[cmd.index('--unit='+OLD)]='--unit='+UNIT
        cmd[cmd.index('--property=RuntimeMaxSec=1920')]='--property=RuntimeMaxSec=1912'
        for outer in ('StandardOutput','StandardError'):
            cmd[cmd.index('--property='+outer+'=append:'+str(RUN/'service.log'))]='--property='+outer+'=append:'+str(RUN/'service.resume.log')
        cmd[-1:]=[str(Path(__file__).resolve()),'service']
        child=child_task(UNIT,cmd)
        write(CHILD,child)
        assert child['exit_code']==0 and child['unit_status_after']['MainPID']=='0' and child['unit_status_after']['ActiveState']=='inactive'
        p=RUN/'complete.json'
        d=orig.rec(p)
        assert d['status']=='complete' and d['exit_code']==0 and d['anchor_sha256']==ANCHOR and d['anchor_exact']
        assert d['crc_pass'] and d['images']==1000 and d['classes']==12 and d['max_rows']<=100
        assert d['A_handoff']==orig.rec(SOURCE/'handoff.json') and d['gpu_lock_released'] and not d['submitted']
        assert d['source_sha256']==sha(SOURCE/'SHA256SUMS')
        fs=Path(d['zip_path']); assert fs==RUN/'delivery/results.zip' and sha(fs)==d['zip_sha256']
        release()
        ev=dict(status='IRX_VERIFIED',receipt_sha256=sha(p),zip_sha256=d['zip_sha256'],zip_bytes=fs.stat().st_size,
                resumed_child=CHILD.name)
        write(GATE,ev)
    except Exception as exc:
        write(GATE,dict(status='BLOCKED_NO_DEPENDENT',error=repr(exc),no_automatic_retry=True))
    finally:print(GATE.read_text(),flush=True)

def measure(a):
    b=orig.resources()
    b['original_attempt']=a
    b['continuation_cpu_core_seconds']=b['cpu_core_seconds']
    b['continuation_service_wall_seconds']=b['service_wall_seconds']
    b['cpu_core_seconds']+=a['cpu_core_seconds']
    b['service_wall_seconds']+=a['service_wall_seconds']
    b['memory_peak_bytes']=max(b['memory_peak_bytes'],a['memory_peak_bytes'])
    return b

def service():
    old=orig.rec(RUN/'failure.json')['resources']
    try:
        assert orig.cg.name==UNIT and (orig.cg/'memory.max').read_text().strip()==str(8*2**30)
        assert (orig.cg/'memory.swap.max').read_text().strip()=='0'
        assert sp.check_output(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value'],text=True).strip()=='yes'
        seals=orig.rec(P/'irx.continuation.seal.json')
        assert seals['proofs']==check() and sha(Path(__file__))==seals['source_sha256']
        ac=orig.rec(RUN/'anchor.json')
        assert ac['images']==1000 and ac['exit_code']==0 and ac['anchor_sha256']==ANCHOR and ac['anchor_exact']
        assert old['cpu_core_seconds']==5.921513 and old['gpu_lock_seconds']==0
        orig.BUDGET_CPU-=old['cpu_core_seconds']
        orig.BUDGET_WALL-=old['service_wall_seconds']
        mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert mem>=8*2**30 and shutil.disk_usage(RUN).free>=orig.BUDGET_DISK+512*2**20
        (RUN/'continuation.started').touch(exist_ok=False)
        # Only fix the launch import path. Verify no shadow module.
        os.environ['PYTHONPATH']=str(ROOT)
        orig.need(sp.check_output([orig.CPU,'-Bc','from importlib.util import find_spec; print(find_spec("e05_competition_eval").origin)'],
                   text=True,timeout=6).strip()==str(ROOT/'e05_competition_eval.py'),'Wrong e05 import')
        print('Continued post verified anchor. Fusion first; no prior prediction files.',flush=True)
        orig.stage('fusion-resume',orig.CPU,'fusion.py')
        with orig.LOCK.open("r+") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            tg=time.monotonic()
            try:
                assert "RTX 5050" in sp.check_output(["nvidia-smi","--id=0","--query-gpu=name","--format=csv,noheader"],text=True,timeout=5)
                assert not sp.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True,timeout=5).strip()
                orig.stage("sam",orig.SAM,"geometry.py","sam",fd=lk.fileno(),deadline=tg+orig.BUDGET_GPU)
            finally:
                fcntl.flock(lk,fcntl.LOCK_UN)
                orig.gpu=time.monotonic()-tg
        assert orig.gpu<=600
        orig.stage('emit',orig.SAM,'geometry.py','emit')
        package=orig.rec(RUN/'package.json')
        assert package['images']==1000 and package['crc_pass'] and package['max_rows']<=100
        assert sha(Path(package['zip_path']))==package['zip_sha256']
        r=measure(old)
        assert r['cpu_core_seconds']<=1440 and r['service_wall_seconds']<=1920 and r['disk_bytes']<=orig.BUDGET_DISK
        atomic(RUN/'complete.json',dict(**package,status='complete',anchor_sha256=ANCHOR,anchor_exact=True,
               anchor_reused=True,resources=r,gpu_lock_released=True,source_sha256=sha(SOURCE/'SHA256SUMS'),
               A_handoff=orig.rec(SOURCE/'handoff.json'),sam=orig.rec(RUN/'sam.json'),fusion=orig.rec(RUN/'fusion.json'),
               no_test_training=True,continuation_code_sha256=seals['source_sha256']))
    except BaseException as exc:
        if not (RUN/'continuation.failure.json').exists():
            atomic(RUN/'continuation.failure.json',dict(status='failed',exit_code=1,error=repr(exc),resources=measure(old)))
        raise

if __name__=='__main__':
    {'enqueue':enqueue, 'fifo':fifo, 'service':service}[sys.argv[1]]()
