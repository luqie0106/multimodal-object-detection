"""Explicit-owner RF Full exploratory execution. No code here changes FIFO state."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time

ROOT = Path.home()/'projects/mmd'
SRC = Path(__file__).resolve().parent
JOB = ROOT/'runs/research/rf2-full-exploratory-20261216c-after-dense'
SECOND = ROOT/'runs/research/rf2-full-exploratory-20261216b-fresh'
SUNIT = 'mmd-'+SECOND.name+'.service'
FIRST = ROOT/'runs/research/rf2-full-exploratory-20261216a'
FUNIT = 'mmd-'+FIRST.name+'.service'
UNIT = 'mmd-'+JOB.name+'.service'
OPS = ROOT/'runs/ops/training-queue'
DENSE_ID = 'ecdet-dense-a700-20261216a-mosaiclog'
DROOT = ROOT/'runs/research'/DENSE_ID
DENSE = DROOT/'service.receipt'
DUNIT = 'mmd-'+DROOT.name+'.service'
HANDOFF = OPS/'rf2-dense-checkpoint-handoff-20261216a'
OLD = ROOT/'runs/research/rf2-full-after-irx-20261216a'
PY = ROOT/'.r45-envs/rfdetr-lowenc/bin/python'
LOCK = ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
TRAIN = ROOT/'runs/production/train2000-20261212/rf-data/train'
P = OPS/'rf2-irx-serial-20261216a'
A0 = ROOT/'runs/research/rf2-a-to-f-20261216a'
AR = ROOT/'runs/research/rf2-a-to-f-20261216a-report-repair'
IRX = ROOT/'runs/production/irx-realpair-hs-20261216a'
APPROVAL = 'Sentinel_22e1872d99f88191bbe24a04eab93374'
LIMITS = dict(gpu_s=16920, cpu_core_s=25200, service_s=18600, ram=10<<30,
              reserved=int(4.8*(1<<30)), disk=6<<30, swap=0)
FILES = {
    'train.py':'ec4afca7d9f7ed1159aa26eff4f74ca219f897cf3174c8cd22ace3003e3d90f4',
    'original_f.json':'18a457f064ab677af56e602c87b3e246b88fff8f2511114de2fc90c02f128b55',
    'assets.py':'88117c1532bcf8980f4cf1577d0b30ac5e8b2c68314832f3e89801f318f91bcc',
}
argv = ['/usr/bin/python3','-Bu',str(SRC/'full_explore.py'),'dispatch']
spec = dict(id=JOB.name,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
            stages=[dict(name='gate',argv=argv,resume_argv=argv)],
            env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1'))
read = lambda f: json.loads(f.read_text())

def sha(path,kind='sha256'):
    d=hashlib.new(kind)
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):d.update(b)
    return d.hexdigest()

def proof(path,digest):
    assert sha(path)==digest,path
    return read(path)

def write(path,doc):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def show(unit):
    s=sp.check_output(['systemctl','--user','show',unit,'-p',
        'ActiveState,SubState,MainPID,ControlPID,Result,ExecMainCode,ExecMainStatus'],text=True,timeout=6)
    return dict(l.split('=',1) for l in s.splitlines())

def stopped(z):
    return z['ActiveState'] in ('inactive','failed') and z['MainPID']=='0' and z['ControlPID']=='0'

def prepared():
    assert ROOT==Path.cwd().resolve() and SRC==JOB/'src'
    m=read(SRC/'READY.json')
    assert m['approval']==APPROVAL and m['A_verdict']=='STOP' and m['production'] is False
    assert sha(SRC/'full_explore.py')==m['entry_sha256'] and len(m['source'])==40
    assert all(sha(SRC/n)==d for n,d in FILES.items())
    return m

def prerequisites():
    s=read(OPS/'state.json')
    ids=[t['spec']['id'] for t in s['tasks']]
    dense = {k:v for line in DENSE.read_text().splitlines() if '=' in line for k,v in [line.split('=',1)]
             if k in ('source','result','exit_code','exit_status','invocation')}
    assert all(dense.get(k) for k in ('source','result','exit_code','exit_status','invocation'))
    assert dense['source']=='f5f5df608840152f8592cedc32d642743f4f203d'
    assert dense['invocation']=='9f2c519495614f6490bd9f758e5e6d0d'
    assert dense['exit_status']=='0' and (DROOT/'systemd-run.exit').read_text().strip()=='0'
    assert (DROOT/'result.json').is_file() and stopped(show(DUNIT))
    f,g,a,b=(ids.index(k) for k in (FIRST.name,SECOND.name,DENSE_ID,JOB.name))
    assert f<g<a<b and all(s['tasks'][i]['status']=='done' for i in (f,g,a)) and s['tasks'][b]['status']=='running'
    assert s['tasks'][b]['spec']==spec
    return sha(DENSE)

def completed_owner_cancel():
    v=proof(HANDOFF/'owner-cancel-for-clean-restart.json','ced27dc8223b2eacb582345c3304c6606b2c1d2b30958206506a2c0b078abfc3')
    z=proof(HANDOFF/'owner-cancel-service-result.json','ca56e64bcb93918d4a47ca815542cded14015fa8da9cc116285dd738b44bf2e1')[FUNIT]
    d=proof(HANDOFF/'dense-fresh-queue-receipt.json','e2063d85369d5e067bb6baff6c79475ff1bbb582e32628ff91a1d3fa952fd784')
    assert v['approval']==d['authorization']=='Sentinel_64e00f91b3fc8191a8049314b975c135'
    assert d['original_rf_done']=='done' and d['clean_no_checkpoint'] is True
    assert v['watch']['MainPID']=='0' and stopped(show('mmd-rf2-dense-checkpoint-handoff-20261216a.service'))
    assert z['stop_returncode']==0 and z['after']['ActiveState'] in ('inactive','failed') and z['after']['MainPID']=='0'
    assert z['before']['InvocationID']==z['after']['InvocationID']=='f2eb570472ad4f8bb9b2d4f2debf0bd7'
    assert stopped(show(FUNIT))
    t=proof(FIRST/'terminal.json','0cd84b6503d2514de3d90999d665ff27575f394be931f0d317d01804a285d99a')
    g=proof(FIRST/'gate.json','7279025af4cc4e7bb51b10797679e3277b9727d7d4513107601484c01f711205')
    assert g['unit']==FUNIT and g['exit_code']==1 and g['retry'] is False and stopped(g['child_status'])
    assert t['exploratory'] is True and not t['production'] and not t['exported']
    assert t['A_scientific_verdict']=='STOP' and t['outcome']=='ENGINEERING_STOP'
    assert t['error']=='InterruptedError(15)' and t['result'] is None
    assert 0<t['gpu_lock_seconds']<=LIMITS['gpu_s'] and 0<t['cpu_core_seconds']<=LIMITS['cpu_core_s']
    assert 0<t['wall_seconds']<=LIMITS['service_s']
    owner=proof(SECOND/'owner-cancel-latest-secondary.json','c10a15b122bbe4370f0f791eded934f8a895182055eaa44144b962002940ca15')
    canceled=proof(SECOND/'terminal.json','052cbfda6eb257e2af7df2c06194f7402976ddbe6abe6005c94aa03b00c6353f')
    assert owner['approval']=='Sentinel_f8af5a862ed881918c9b957092b9295e' and owner['owner_cancelled'] and owner['unit']==SUNIT
    assert owner['after']['InvocationID']=='81bc23ba3f25410f9fb20bad7495db3c'
    assert owner['stop_cli_exit']==0 and owner['gpu_lock_released'] and stopped(owner['after']) and stopped(show(SUNIT))
    assert owner['terminal']==canceled and canceled['error']=='InterruptedError(15)' and canceled['result'] is None
    assert canceled['A_scientific_verdict']=='STOP' and not canceled['production'] and not canceled['exported']
    return dict(owner_requested_cancel_no_checkpoint=True, first_RF_terminal_sha256=sha(FIRST/'terminal.json'),
                second_RF_terminal_sha256=sha(SECOND/'terminal.json'),
                prior_gpu_s=t['gpu_lock_seconds']+canceled['gpu_lock_seconds'],
                prior_cpu_s=t['cpu_core_seconds']+canceled['cpu_core_seconds'],
                prior_service_s=t['wall_seconds']+canceled['wall_seconds'])

def A_and_IRX(previous):
    a=proof(AR/'verified.json','736a8c41ed82a573e799a110d6d68ef50bcd6a45b737984eb50be7229d539b53')
    b=proof(AR/'result.json',a['result_sha256'])
    assert a['status']=='RECOVERED_FROZEN_STOP' and a['verdict']==b['verdict']=='STOP' and a['checks']==b['checks']
    assert a['checks']['two_pos_intervals'] is False and a['recovered_exit_code']==0 and a['new_gpu_seconds']==0
    assert a['repair_systemd']['MainPID']=='0' and a['repair_systemd']['ExecMainStatus']=='0'
    assert a['no_retrain'] and a['no_new_forward'] and a['input_identity_exact'] and not a['original_log_mutated']
    assert sha(A0/'run.jsonl')==a['original_run_sha256']
    origin=proof(A0/'A/complete.json',a['A_complete_sha256'])
    bn=proof(A0/'A/B.json',a['B_export_receipt_sha256'])
    ck=A0/'A/last.ckpt'; cc=origin['counts']
    assert ck==Path(origin['checkpoint']) and origin['sha']==a['checkpoint_sha256']==sha(ck)
    assert read(A0/'A/admission.json')['passed'] and origin['epochs']==50 and cc['accumulation_boundaries']==2200
    assert cc['successful_optimizer_updates']==cc['ema_updates']>0 and cc['ema_updates']+cc['amp_skips']==2200
    assert read(A0/'A/B.json')['images']==700 and bn['sha']==a['B_candidate_sha256']
    assert sha(A0/'A/B.json.gz')==a['B_candidate_sha256']
    cost=a['resources']
    assert cost['cumulative_verified_cpu_s']+previous['prior_cpu_s']+LIMITS['cpu_core_s']<=585*60
    assert cost['original_GPU_lock_s']+previous['prior_gpu_s']+LIMITS['gpu_s']<=387*60
    assert cost['original_service_s']+cost['repair_service_s']+previous['prior_service_s']+LIMITS['service_s']<=440*60
    i=proof(P/'irx.continuation.gate.json','44330b2ea31c43e3600f4b500ad9939608b79413e817388281fe9994fa406ec4')
    x=proof(P/'irx.continuation.child.json','03038fb9d7e51d5f3267e8f1f39cae0f9e0af32f8e1ae64f3550e4ad4771b002')
    assert i['status']=='IRX_VERIFIED' and x['status']=='CHILD_EXITED' and x['exit_code']==0
    assert x['unit_status_after']['MainPID']=='0' and x['unit_status_after']['ActiveState']=='inactive'
    z=proof(IRX/'complete.json',i['receipt_sha256'])
    assert z['status']=='complete' and z['exit_code']==0 and z['anchor_exact'] and z['crc_pass']
    assert z['gpu_lock_released'] and z['classes']==12 and z['max_rows']<=100 and z['images']==1000
    assert z['zip_sha256']==i['zip_sha256']=='cd00b54af754a7ef1f2ad90730f6b3a16ed5a95d0ff85a50fde57257026c8ca7'
    assert Path(z['zip_path'])==IRX/'delivery/results.zip' and Path(z['zip_path']).stat().st_size==i['zip_bytes']
    return dict(A_scientific_verdict='STOP',mode='OWNER_EXPLORATORY_EXCEPTION',A_cost=cost,
                A_result_sha256=a['result_sha256'],IRX_verified_sha256=i['receipt_sha256'])

def start_child():
    prepared()
    result=JOB/'gate.json'
    if result.exists():print(result.read_text(),flush=True);return
    with (JOB/'dispatch.once').open('x') as f:f.write(APPROVAL+'\n')
    rc=None
    try:
        dense=prerequisites()
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             '--property=Type=exec','--property=RuntimeMaxSec=18580','--property=TimeoutStopSec=20',
             '--property=MemoryMax=10G','--property=MemorySwapMax=0','--property=Nice=10',
             '--property=IOSchedulingClass=idle','--property=CPUQuota=400%','--property=CPUAffinity=2-5',
             '--property=TasksMax=70','--property=KillMode=control-group','--property=Restart=no',
             '--property=UMask=0077','--property=OOMPolicy=stop',
             *['--property='+k+'=append:'+str(JOB/'service.log') for k in ('StandardOutput','StandardError')],
             *['--setenv='+k+'=1' for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE')],
             *['--setenv='+k+'=2' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')],
             '/usr/bin/python3','-Bu',str(SRC/'full_explore.py'),'run']
        rc=sp.run(cmd,timeout=18620).returncode
        assert stopped(show(UNIT))
        assert rc==0 and read(JOB/'terminal.json')['outcome']=='COMPLETE_NO_EXPORT'
        write(result,dict(status='FULL_COMPLETE_NO_EXPORT',unit=UNIT,exit_code=rc,dense_terminal_sha256=dense,
                          terminal_sha256=sha(JOB/'terminal.json'),A_scientific_verdict='STOP'))
    except Exception as e:
        live=show(UNIT)
        write(result,dict(status='RF_EXPLORATORY_ENGINEERING_STOP',unit=UNIT,exit_code=rc,error=repr(e),
                          child_status=live,retry=False,A_scientific_verdict='STOP'))
        if not stopped(live):raise
    print(result.read_text(),flush=True)

def run():
    start=time.monotonic()
    cg=Path('/sys/fs/cgroup')/next(k[3:] for k in Path('/proc/self/cgroup').read_text().splitlines() if k.startswith('0::')).lstrip('/')
    cs=lambda: int(dict(l.split() for l in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    num=lambda n: int((cg/n).read_text())
    disk=lambda: sum(f.stat().st_size for f in JOB.rglob('*') if f.is_file() and not f.is_symlink())
    initial=cs(); held=0.; proc=None; out=None; outcome='ENGINEERING_STOP'; error=None
    def interrupt(sig,_):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    with (JOB/'service.once').open('x') as f:f.write(APPROVAL+'\n')
    try:
        man=prepared()
        dense=prerequisites()
        assert cg.name==UNIT and num('memory.max')==LIMITS['ram'] and num('memory.swap.max')==0
        assert sorted(os.sched_getaffinity(0))==[2,3,4,5]
        assert (cg/'cpu.max').read_text().split()[0]!='max'
        prior=completed_owner_cancel()
        assert prior['prior_gpu_s']+165*60+LIMITS['gpu_s']<=8*3600, 'owner 8h GPU accounting (reserve whole Dense cap)'
        b=A_and_IRX(prior)
        write(JOB/'owner_cancel_accounting.json',prior)
        assert not (OLD/'F').exists() and not (JOB/'F').exists(), 'not a fresh unstarted Full model'
        assert shutil.disk_usage(JOB).free>LIMITS['disk']
        assert int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024>=11<<30
        anno=TRAIN/'_annotations.coco.json'
        assert sha(anno)=='7f9e98340850ac4531e705b43e81534bb3640b3f1889d736d4d048feb08da89e'
        assert len(read(anno)['images'])==2000
        assert sha(ROOT/'weights/pretrained/rfdetr/rf-detr-medium.pth','md5')=='7223f764a87b863f02eb8d52bf0ce2ee'
        assert sha(ROOT/'runs/research/rf_medium_lowenc_20261211/runtime.py')=='3b0629bc04e263f292e1881042cb693cf77c5bec5093385a13db618f513d76a7'
        write(JOB/'preflight.json',dict(**b,source=man['source'],approval=APPROVAL,dense_terminal_sha256=dense,
                                      limits=LIMITS,official_Train2000=True,seed=1,resume=False))
        # No CUDA initialization before this single original lock has been taken.
        with LOCK.open('r+') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu=time.monotonic()
            try:
                assert stopped(show(DUNIT))
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=6).strip()
                names=sp.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True,timeout=6).splitlines()
                assert len(names)==1 and 'RTX 5050' in names[0]
                layout=JOB/'rf-data-full';layout.mkdir()
                (layout/'train').symlink_to(TRAIN,target_is_directory=True)
                # Native folder format only; train.py F disables sanity and validation.
                (layout/'valid').symlink_to(TRAIN,target_is_directory=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',RF2_CPU_S0=str(initial),RF2_CPU_CAP=str(LIMITS['cpu_core_s']),
                         LGF_TRAIN_CAP=str(int(LIMITS['gpu_s']-(time.monotonic()-gpu)-8)))
                # The untouched training entry also checks measured reserved during training.
                boot=("import torch,sys,runpy,pathlib; assert torch.cuda.device_count()==1; "
                      f"torch.cuda.set_per_process_memory_fraction({LIMITS['reserved']}/torch.cuda.get_device_properties(0).total_memory,0); "
                      "sys.argv=sys.argv[1:]; sys.path[0]=str(pathlib.Path(sys.argv[0]).parent); runpy.run_path(sys.argv[0],run_name='__main__')")
                with (JOB/'F-train.log').open('xb') as fh:
                    proc=sp.Popen([str(PY),'-Bu','-c',boot,str(SRC/'train.py'),'F'],env=env,stdout=fh,stderr=sp.STDOUT,start_new_session=True)
                    try:
                        while proc.poll() is None:
                            t=time.monotonic()
                            assert t-gpu<LIMITS['gpu_s']-7 and t-start<LIMITS['service_s']-7, 'clock hard cap'
                            assert cs()-initial<LIMITS['cpu_core_s']-20 and disk()<=LIMITS['disk'], 'core or disk hard cap'
                            time.sleep(1)
                        assert proc.returncode==0,f'frozen F trainer exit {proc.returncode}'
                    finally:
                        if proc.poll() is None:
                            try:os.killpg(proc.pid,signal.SIGTERM)
                            except ProcessLookupError:pass
                            try:proc.wait(5)
                            except sp.TimeoutExpired:
                                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                end=read(JOB/'F/complete.json')
                cnt=end['counts']
                assert end['epochs']==50 and cnt['accumulation_boundaries']==6250 and end['peak_mib']<=4.8*1024
                assert cnt['successful_optimizer_updates']==cnt['ema_updates']>0 and cnt['ema_updates']+cnt['amp_skips']==6250
                assert read(JOB/'F/admission.json')['passed'] and Path(end['checkpoint'])==JOB/'F/last.ckpt'
                # train.py F already strict-loads and hashes the finite EMA endpoint.
                out=dict(checkpoint=end['checkpoint'],checkpoint_sha256=end['sha'],counts=cnt,reserved_mib=end['peak_mib'])
            finally:
                held=time.monotonic()-gpu
                fcntl.flock(fd,fcntl.LOCK_UN)
        assert held<=LIMITS['gpu_s'] and cs()-initial<=LIMITS['cpu_core_s'] and disk()<=LIMITS['disk']
        assert time.monotonic()-start<=LIMITS['service_s']
        outcome='COMPLETE_NO_EXPORT'
    except BaseException as e:
        error=repr(e)
    finally:
        write(JOB/'terminal.json',dict(outcome=outcome,error=error,A_scientific_verdict='STOP',approval=APPROVAL,
              exploratory=True,production=False,exported=False,result=out,gpu_lock_seconds=held,wall_seconds=time.monotonic()-start,
              cpu_core_seconds=cs()-initial,memory_peak_bytes=num('memory.peak'),swap_max=num('memory.swap.max'),disk_bytes=disk(),limits=LIMITS))
    raise SystemExit(int(outcome!='COMPLETE_NO_EXPORT'))

if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==2
    mode=sys.argv[1]
    if mode=='spec':
        prepared()
        assert not any((JOB/n).exists() for n in ('F','dispatch.once','service.once'))
        print(json.dumps(spec))
    elif mode=='dispatch':start_child()
    else:
        assert mode=='run'
        run()
