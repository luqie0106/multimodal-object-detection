"""Native detached GPU handoff, one visual task only. Does not edit FIFO."""
import argparse
from hashlib import sha256
import importlib.util
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time

ROOT=Path.home()/'projects/mmd';OLD=ROOT/'runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a'
HIST=ROOT/'runs/research/astra-detector-cpu-20261219a'
BASE=ROOT/'runs/research/swinb-e10-frozen-visual-20261219a'
SRC=BASE/'source';RUN=BASE.name
AUTH='Sentinel_669adfb96b308191b69d1c07732320a8'
UNIT='mmd-swinb-e10-frozen-visual-20261219a.service'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=ROOT/'runs/ops/training-queue/state.json'
HOST=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
HOST_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
ENTRY={'bridge.py','heads.py','entry.py','visual.py','modal.py','visual_scores.py','historical.py','conditional_m.py',
       'm_certificate.py','pool_replay.py','visual_replay.py','score_backend.py'}
FILES=ENTRY|{'visual_live.py','visual_release.py'}
CAP={'base':900,'added':600,'total':1500,'ram':8<<30,'reserved':int(6.8*(1<<30)),'disk':3<<30,'swap':0}
ABS_STOP_UTC=1797688800  # 2026-12-19 22:00 Beijing, original operator hard stop
ABS_DRAIN=28
E10='8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'
HM='1a6bf43a5483a918e96246600bc5beaadae40c9defa7779a2d517bf696ce7657'
RAW='491ee7a1f0af96f96f8f1614319a32a28b3ad6b3adec666089ed0b7a9a59697a'
Q32='99022842a959f7b7c10bb333bfa3d2cd57d340168bfc22f13e204d0e308aeb70'
RECEIPT='3e49106a3d7359bedd1e30184d369bbc09757dfe55a843c08c8d0c8595a044b4'
EXIT='9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa'
RAW_RELEASE='d12a1395bfeb4275cc33d18c66374d80c84760929a81a8af03836febccc5e557'
AP={'P2E2':'00620e3393f70c831f4da9a5cfb6d985064169287f50e266e2e91039ce3642da',
    'P13E2':'184df40450a8373bf120ea6b5a2d708c44988cf165629dfb24ae1e2ea6b7b9de'}

def need(v,m):
    if not v:raise ValueError(m)
def sha(p):
    d=sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):d.update(x)
    return d.hexdigest()
def check(p,s):
    need(p.is_file() and not p.is_symlink() and re.fullmatch('[a-f0-9]{64}',s) and sha(p)==s,'pinned release asset differs: '+str(p))
    return p
def rd(p):
    return json.loads(p.read_text())
def put(p,z):
    x=p.with_name('.'+p.name+'.pending')
    with x.open('x') as f:
        json.dump(z,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(x,p);x.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
def wall():
    return time.clock_gettime(time.CLOCK_BOOTTIME)

def freeze(rev,source):
    need(Path(__file__).resolve()==SRC/'visual_release.py' and set(source)==FILES and
         re.fullmatch('[a-f0-9]{40}',rev) and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
         'isolated exact cold Python-only release')
    for f,h in source.items():check(SRC/f,h)
    fold=rd(check(OLD/'h-images-only.json',HM))['images']
    names=[Path(r['file_name']).stem for r in fold]
    old=rd(check(HIST/'gpu_end.json',RECEIPT))
    need(len(names)==len(set(names))==600 and old['images']==600 and old['updates']==0 and old['ops']['fused_forward']==7200,
         'old completed original E10 multihead archive required')
    need(check(HIST/'gpu.exit',EXIT).read_text().strip()=='0','original GPU did not exit normally')
    raw=rd(check(OLD/'export/raw300-release.json',RAW_RELEASE))
    need(raw['outcome']=='RAW300_SEALED' and raw['sha256']==RAW and raw['same_forward'],'true Q32 row origin')
    # Only 32 existing archive frames; no labels, forward, E10 tensor load or model/optimizer write at cold prep.
    old_frames={}
    for s in names[:32]:
        f=HIST/'gpu'/(s+'.npz')
        need(f.is_file() and not f.is_symlink() and 0<f.stat().st_size<8<<20,'bounded archived prefix row payload')
        old_frames[s]=sha(f)
    p=BASE/'historical-prefix.json'
    put(p,dict(scope='B_E10_HISTORICAL_Q32_EXACT_AUTHORITY',parent=E10,h600_images_sha256=HM,ap_npz=AP,
       q_q32_rpn_roi_frame_sha256=old_frames,raw300_release_sha256=RAW_RELEASE,raw300_sha256=RAW,q32raw_sha256=Q32,
       original_multihead_receipt_sha256=RECEIPT,original_gpu_exit_sha256=EXIT))
    spec_id=BASE/'ready.json'
    put(spec_id,dict(scope='ONE_FROZEN_ROI_VISUAL_PLUS_SAME_FEATURE_PERTURB',authorization=AUTH,
          endpoint=E10,release_source=rev,source_files=source,cap=CAP,historical_manifest_sha256=sha(p),
          hard_stop_utc=ABS_STOP_UTC,hard_stop_drain_s=ABS_DRAIN,
          no_labels=True,no_GPU=True,prefix_frames=len(old_frames)))
    signed=sha(spec_id)
    s=dict(id=RUN,authorized=True,authorization=AUTH,cwd=str(ROOT),gpu=True,directory=str(BASE/'fifo'),
        terminal_receipt=str(BASE/'gpu-terminal.json'),complete_outcomes=['COMPLETE','BASE_COMPLETE_PERTURB_INCOMPLETE'],
        env={'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
        stages=[dict(name='one_e10_feature_pass_visual_and_c',argv=['/usr/bin/python3','-Bu',str(SRC/'visual_release.py'),'gpu',signed])])
    put(BASE/'fifo-spec.json',s)
    print(signed,sha(BASE/'fifo-spec.json'))

def own_running_row(expected):
    token=os.environ['MMD_QUEUE_RUN_TOKEN'];pid=os.getpid()
    until=time.monotonic()+1.5
    while True:
        state=rd(Q);f=state.get('release_fence') or {}
        rows=[r for r in state['tasks'] if r['spec']['id']==RUN and r['status']=='running']
        need(len(rows)==1 and rows[0]['spec']==expected and rows[0].get('run_token')==f.get('token')==token
             and f.get('id')==RUN and f.get('gpu') is True,'actual native FIFO parent/spec/token')
        process,group=rows[0].get('pid'),f.get('pgid')
        if process is None and group is None:
            # Popen can enter this CLI before the original worker writes the
            # two IDs together. Only an already exact own-token claim may wait.
            left=until-time.monotonic()
            need(left>0,'native worker did not publish its Popen PID')
            time.sleep(min(.12,left));continue
        need(process==pid and group==pid,'actual native FIFO parent PID/PGID')
        return rows[0]

def remaining(deadline,begin):
    return min(deadline-time.monotonic(),CAP['total']-(wall()-begin)-5,
               ABS_STOP_UTC-time.time()-ABS_DRAIN)


def bound(pin):
    a=rd(check(BASE/'ready.json',pin))
    need(a['authorization']==AUTH and a['scope']=='ONE_FROZEN_ROI_VISUAL_PLUS_SAME_FEATURE_PERTURB' and
       a['cap']==CAP and set(a['source_files'])==FILES and a['endpoint']==E10
       and a['hard_stop_utc']==ABS_STOP_UTC and a['hard_stop_drain_s']==ABS_DRAIN,'exact frozen single supported scope')
    for f,h in a['source_files'].items():check(SRC/f,h)
    check(BASE/'historical-prefix.json',a['historical_manifest_sha256'])
    r=BASE/'independent-review.json'
    need(r.is_file() and not r.is_symlink() and r.stat().st_mode&0o077==0,'actual independent cold review required')
    n=rd(r)
    need(n['scope']=='INDEPENDENT_REVIEW_E10_ROI_ACTUAL_RELEASE' and n['phase']=='RoI_visual_single_and_perturb'
         and n['task_id']==RUN and n['endpoint']==E10 and n['authorization']==AUTH and
         n['source']==a['release_source'] and n['ready_sha256']==pin and
         n['fifo_sha256']==sha(BASE/'fifo-spec.json') and n['historical_manifest_sha256']==a['historical_manifest_sha256'] and
         n['source_files']=={k:a['source_files'][k] for k in ENTRY},'independent actual release identity')
    running=own_running_row(rd(BASE/'fifo-spec.json'))
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    need(os.path.samefile(f'/proc/self/fd/{fd}',LOCK),'original inherited physical GPU lock only')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return a,n,sha(r),running,fd

def sysprops():
    j=sp.run(['systemctl','--user','show',UNIT,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup','-pResult'],
         capture_output=True,text=True,timeout=6)
    return dict(x.split('=',1) for x in j.stdout.splitlines() if '=' in x)
def gpu_state():
    j=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=5)
    lines=[v.strip() for v in j.splitlines() if v.strip()];need(len(lines)==1,'one exact physical GPU')
    u,m=lines[0].split(',')
    a=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=5)
    return dict(uuid=u.strip(),memory_mib=int(m),compute_apps=a.split())
def drained(p,observed):
    raw=p.get('ControlGroup','') or observed
    cg=(Path('/sys/fs/cgroup')/raw.lstrip('/')/'cgroup.events') if raw else None
    return p.get('ActiveState') in ('inactive','failed') and p.get('MainPID')==p.get('ControlPID')=='0' and (
      cg is None or not cg.exists() or 'populated 0' in cg.read_text().splitlines())

def run(pin):
    a,n,rh,t,fd=bound(pin)
    need(ABS_STOP_UTC-time.time()>=CAP['total']+ABS_DRAIN,'no full 25-minute guarded window before 22:00 Beijing')
    before=gpu_state();need(not before['compute_apps'],'previous GPU process remains')
    host=importlib.util.spec_from_file_location('known_original_memory_guard',check(HOST,HOST_SHA))
    g=importlib.util.module_from_spec(host);host.loader.exec_module(g)
    begin=wall()-max(0,time.time()-float(t['started']));deadline=time.monotonic()+CAP['total']-(wall()-begin)-5
    p=BASE/'gpu-permit.json'
    put(p,dict(phase='RoI_visual_single_and_perturb',authorization=AUTH,task_id=RUN,block='E10_VISUAL_AND_FOUR_PERTURBATIONS_ONLY',
       B_report='5a6b553c7044417ef49a14a8bfcd00b6f189847a',visual_report='427da405776f422c1013e39a2acde05d00775566',
       budget=[CAP['total'],CAP['ram'],CAP['reserved'],CAP['disk']],endpoint_sha256=E10,
       new_explicit_formal_approval=True,no_test1000=True,max_reserve_bytes=CAP['reserved'],incremental_disk_bytes=CAP['disk'],
       source_files=n['source_files'],release_files=a['source_files'],independent_review=str(BASE/'independent-review.json'),
       independent_review_sha256=rh,historical_manifest=str(BASE/'historical-prefix.json'),
       historical_manifest_sha256=a['historical_manifest_sha256'],parent_lock_boottime=begin,
       hard_stop_utc=ABS_STOP_UTC,hard_stop_drain_s=ABS_DRAIN,output=str(BASE/'gpu')))
    cmd=['systemd-run','--user','--wait','--pipe','--service-type=exec','--unit='+UNIT.removesuffix('.service')]
    samples=[];status=None;err=None;observed='';child=None
    try:
        with g.one_recovery_lease():
            mem=g.await_low_pressure(receipt=samples.append,check=lambda:need(remaining(deadline,begin)>30,'outside approved time window'),timeout=15,memory_limit=CAP['ram'],
                 minimum_memory=CAP['ram'],minimum_available=10<<30,swap_limit=0,requested_swap=0)
            for prop in ('CPUAffinity=6','CPUQuota=100%','Nice=10','KillMode=control-group','OOMPolicy=kill','Restart=no','UMask=0077',
              'RuntimeMaxSec='+str(max(1,int(remaining(deadline,begin)-2))), 'LimitCPU=1490','TimeoutStopSec=3s',
              'WorkingDirectory='+str(ROOT),*g.property_args(mem)):
                cmd+=['-p',prop]
            for k,v in dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               MMD_QUEUE_RUN_TOKEN=t['run_token'],MMD_REAL_PARENT_GPU_FD=str(fd),MMD_REAL_PARENT_PID=str(os.getpid()),
               MMD_REVIEWED_GPU_MONOTONIC_DEADLINE=str(deadline),
               PYTHONPATH=str(ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a/tx-pure'),
               PYTHONDONTWRITEBYTECODE='1').items():cmd+=['--setenv='+k+'='+v]
            cmd += [str(PY),'-Bu',str(SRC/'visual_live.py'),str(p),sha(p)]
            need(wall()-begin<45 and remaining(deadline,begin)>30,'too slow or late to start the protected process')
            child=sp.Popen(cmd)
            meter=g.RuntimeGuard(samples.append,interval=8)
            while True:
                left=remaining(deadline,begin)
                if left<=0:raise TimeoutError('actual outer Gpu budget cutoff')
                zz=sysprops();observed=zz.get('ControlGroup') or observed
                try:status=child.wait(timeout=min(left,4));break
                except sp.TimeoutExpired:meter.check()
    except BaseException as e:err=repr(e)
    zz=sysprops()
    if child is not None and not drained(zz,observed):
        sp.run(['systemctl','--user','stop',UNIT],check=False,timeout=6)
        zz=sysprops()
    if child is not None and child.poll() is None:
        try:child.wait(timeout=3)
        except sp.TimeoutExpired:child.kill();child.wait()
    after=gpu_state();safe=(drained(zz,observed) or child is None and not zz.get('ActiveState')) and before['uuid']==after['uuid'] and not after['compute_apps'] and after['memory_mib']<=before['memory_mib']+160
    full=BASE/'gpu'; br=full/'base/base-seal.json'; cr=full/'child-resources.json'; hs=full/'sealed-h600.json'
    brc=rd(br) if br.is_file() else {};cr0=rd(cr) if cr.is_file() else {}
    age=wall()-begin
    compact=(hs.is_file() and brc.get('outcome')=='BASE_COMPLETE' and age<CAP['total']
          and cr0.get('base_active_seconds',10000)<=CAP['base'] and cr0.get('perturb_active_seconds',10000)<=CAP['added'])
    billed_base=age-cr0.get('perturb_active_seconds',0.)
    ok=(err is None and status==0 and safe and time.time()<ABS_STOP_UTC and age<=CAP['total'] and 0<billed_base<=CAP['base'] and
        cr0.get('perturb_active_seconds',CAP['total'])<=CAP['added'] and brc.get('outcome')=='BASE_COMPLETE')
    result='COMPLETE' if ok and compact else 'BASE_COMPLETE_PERTURB_INCOMPLETE' if ok else 'ENGINEERING_OR_RESOURCE_STOP'
    put(BASE/'gpu-terminal.json',dict(outcome=result,native_status=status,safe_release=safe,service=zz,driver=after,
        gpu_lock_s=age,hard_stop_utc=ABS_STOP_UTC,within_absolute_stop=time.time()<ABS_STOP_UTC,
        billed_base_gpu_lock_seconds=billed_base,child=cr0,base_sha256=sha(br) if br.is_file() else None,gpu_bank_sha256=sha(hs) if result=='COMPLETE' else None,
        no_h600_truth=True,Test1000_read=False,training=False,no_automatic_retry=True,error=err))
    return 0 if ok else 1

if __name__=='__main__':
    a=argparse.ArgumentParser();q=a.add_subparsers(dest='m',required=True)
    x=q.add_parser('cold');x.add_argument('revision');x.add_argument('source_hashes')
    x=q.add_parser('gpu');x.add_argument('ready_pin')
    p=a.parse_args()
    if p.m=='cold':freeze(p.revision,json.loads(p.source_hashes))
    else:raise SystemExit(run(p.ready_pin))
