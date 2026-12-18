#!/usr/bin/env python3
"""Two finite, approval-bound V2 export services on the existing worker/lock."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import subprocess
import sys
import time

ROOT=Path('/home/luqie/projects/mmd')
SHARED=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=ROOT/'runs/ops/training-queue'
QPY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
RF_PY=ROOT/'.r45-envs/rfdetr-lowenc/bin/python'
ME=Path(__file__).resolve().parent
OLD_IDS={'A':'v2-train1400-a700-dref-er-20261219a','H':'v2-train1400-mature-h600-dref-20261219a'}
IDS={'H':'v2-train1400-mature-h600-dref-r-20261219a'}
REQUEST='Sentinel_facc2030a4008191a922bed087afcb0c'
ENDPOINT_APPROVAL='Sentinel_382906d35a9481919d21da1f91a08d52'
PROTOCOL='4b9661832a3a7ab127f1ee8f36c18a6ec0616a2d'
CAP={
 'H':dict(gpu_s=600,cpu_s=840,wall_s=1200,ram=8<<30,cuda_reserved=4<<30,disk=1<<30,swap=0)
}
AFTER={'A':{'D':222,'E':72,'R':0},'H':{'D':256,'E':105,'R':0}}
BARRIER='hybrid-qf-a-dr457-20261218a'
P0_OR_V1=() # explicit original queue identities passed as additional predecessors if present.
INPUTS=('export.py','dispatch.py','cpu-smoke.json','prior-stop.json','prior-D-source.json','prior-E-source.json','prior-R-mismatch.json')

def sha(p):
    with Path(p).open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
        return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def publish(p,obj):
    p=Path(p);tmp=p.with_name(p.name+'.part')
    with tmp.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.rename(p)
def job(s):return ROOT/'runs/research'/IDS[s]
def active():
    q=read(Q/'state.json')
    return [a['spec']['id'] for a in q['tasks'] if a['status']=='running']
def cgroup():
    path=next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
    return Path('/sys/fs/cgroup')/path
def counter(g,name):
    return int((g/name).read_text())
def cpu(g):
    return int(dict(x.split() for x in (g/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def usage_disk(j):return sum(f.stat().st_size for f in j.rglob('*') if f.is_file())
def verify(s,tag,actual=True):
    j=job(s)
    manifest=j/'seal.json'
    assert sha(manifest)==tag
    m=read(manifest)
    assert (m['approval'],m['protocol'],m['limits'],m['split'])==(REQUEST,PROTOCOL,CAP[s],s)
    assert all(sha(j/k)==v for k,v in m['files'].items())
    old=ROOT/'runs/research'/OLD_IDS[s]/'complete.json'
    assert sha(old)==m['files']['prior-stop.json']
    prior=read(j/'prior-stop.json')
    assert prior['outcome']=='ENGINEERING_STOP' and prior['source_stop']=='R' and prior['qualified_sources']==['D','E']
    prev=old.parent/'result'
    w=read(j/'prior-R-mismatch.json')
    assert sha(prev/'R-mismatch.json')==m['files']['prior-R-mismatch.json'] and w['ordinal_image']==1
    expect={'D':('592ccd9ca0c2e9bb4d7418f5854584cef18e0416050490514aad0b9271c136ff','XFinal','D_current_FP32_same_weight'),
            'E':('1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826','ECDet','E_FP32_same_weight')}
    for k,(weight,slot,endpoint) in expect.items():
        d=read(j/f'prior-{k}-source.json')
        assert sha(prev/f'{k}-source.json')==m['files'][f'prior-{k}-source.json']
        assert (d['split'],d['kind'],d['images'],d['same_forward_query_row'])==('H',k,600,True)
        assert (d['checkpoint_sha256'],d['slot'],d['endpoint_contract'])==(weight,slot,endpoint)
        assert all((prev/d[x]).is_file() for x in ('filename','geometry_file'))
    if actual: assert active()==[IDS[s]], 'approved spec is not current original FIFO job'
def plan(s):
    j=job(s); lim=CAP[s]
    assert j==ME and not any((j/z).exists() for z in ('started','complete.json','result'))
    d=read(j/'cpu-smoke.json')
    assert len(d['witness'])==3 and {w['family'] for w in d['witness']}==set('DER')
    assert all(w['success'] and w['cpu_real_frames']==1 and w['split']==s for w in d['witness'])
    publish(j/'seal.json',dict(approval=REQUEST,protocol=PROTOCOL,split=s,limits=lim,stage_id=IDS[s],
                             files={x:sha(j/x) for x in INPUTS}))
    tag=sha(j/'seal.json')
    v=['/usr/bin/python3','-Bu',str(j/'dispatch.py'),'dispatch',s,tag]
    spec=dict(id=IDS[s],directory=str(j/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,authorization=REQUEST,
              resource_envelope=lim,terminal_receipt=str(j/'complete.json'),
              stages=[dict(name='sealed_true_native_export_'+s,argv=v,resume_argv=v)],
              env={'CUDA_VISIBLE_DEVICES':''},shared_lock_held_by='finite original FIFO user systemd child')
    runpy.run_path(str(QPY))['validate'](spec)
    publish(j/'spec.json',spec)
    print(json.dumps({'stage':s,'revision':tag,'spec':sha(j/'spec.json'),'planned_not_queued':True}),flush=True)
def enroll(splits,barriers):
    assert len(splits)==len(set(splits)) and all(x in IDS for x in splits)
    ctl=runpy.run_path(str(QPY))
    specs=[read(job(x)/'spec.json') for x in splits]
    for x,sp in zip(splits,specs):
        verify(x,sha(job(x)/'seal.json'),actual=False);ctl['validate'](sp)
    with ctl['state'](Q) as q:
        now={a['spec']['id']:i for i,a in enumerate(q['tasks'])}
        assert BARRIER in now and not any(x['id'] in now for x in specs)
        assert all(v in now for v in barriers)
        checks={BARRIER,*OLD_IDS.values(),*P0_OR_V1,*barriers}
        # Do not jump existing ready formal V1 or explicit P0 entries.
        for item in q['tasks']:
            k=item['spec']['id']
            priority=str(item['spec'].get('priority','')).lower()
            if item['status'] in ('running','queued') and (('v2' not in k and ('der-native' in k or 'der-set' in k or 'der-v1' in k)) or priority=='p0'):
                checks.add(k)
        live=[i for i,a in enumerate(q['tasks']) if a['status']=='running']
        checks.update(a for a in IDS.values() if a in now)
        after=max([now[x] for x in checks]+live)
        backup=Q/f'pre-v2-AH-{time.time_ns()}.json'
        publish(backup,q)
        previous=q['tasks'][after]['spec']['id']
        following=q['tasks'][after+1]['spec']['id'] if after+1<len(q['tasks']) else None
        b=[x['spec']['id'] for x in q['tasks']]
        for i,sp in enumerate(specs,1):
            q['tasks'].insert(after+i,dict(spec=sp,status='queued',stage=0,added=time.time()))
        expected=b[:after+1]+[sp['id'] for sp in specs]+b[after+1:]
        assert [x['spec']['id'] for x in q['tasks']]==expected
        snap={'after':previous,'before':following,'active':[b[i] for i in live],'paused':q['paused'],'backup':str(backup)}
    reality=read(Q/'state.json')['tasks']
    ids=[x['spec']['id'] for x in reality]
    assert ids==expected
    for s,sp in zip(splits,specs):
        idx=ids.index(sp['id'])
        rec=dict(**snap,id=sp['id'],position=idx+1,status=reality[idx]['status'],spec_sha256=sha(job(s)/'spec.json'),
                 seal_sha256=sha(job(s)/'seal.json'),approval=REQUEST,hard_limits=CAP[s])
        publish(job(s)/'queue-registered.json',rec);print(json.dumps(rec),flush=True)
def dispatch(s,tag):
    verify(s,tag)
    j=job(s);unit='mmd-'+IDS[s]+'.service';done=j/'complete.json';lim=CAP[s]
    initial=read(j/'cpu-smoke.json')['actual']
    def in_service():
        return subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
    if done.exists():
        assert read(done)['seal']==tag;print(done.read_text(),flush=True);return
    if (j/'started').exists():
        if in_service():raise RuntimeError('Original finite service still active; no duplicate')
        publish(done,dict(outcome='ENGINEERING_STOP',seal=tag,exit_code=1,reason='Interrupted earlier stage; prior artifacts retained',resources='unknown'))
        print(done.read_text(),flush=True);return
    publish(j/'started',dict(seal=tag,epoch=time.time()))
    p=[f"RuntimeMaxSec={max(1,int(lim['wall_s']-initial['wall_seconds']-2))}s",'CPUQuota=100%',f"MemoryMax={lim['ram']}",'MemorySwapMax=0',
       'UMask=0077','Nice=19','IOSchedulingClass=idle','Restart=no','KillMode=control-group','TimeoutStopSec=2',
       'OOMPolicy=stop','StandardOutput=append:'+str(j/'service.log'),'StandardError=append:'+str(j/'service.log')]
    proc=subprocess.run(['systemd-run','--user','--wait','--unit='+unit,'--working-directory='+str(ROOT),
                *['--property='+x for x in p],'/usr/bin/python3','-Bu',str(j/'dispatch.py'),'service',s,tag])
    if not done.exists():
        if in_service():raise RuntimeError('Finite native service still active')
        p=j/'result'
        publish(done,dict(outcome='ENGINEERING_STOP',seal=tag,exit_code=proc.returncode or 1,
                           reason='terminated without resource receipt',resources='unknown',
                           sealed_per_source=[x for x in 'DER' if (p/f'{x}-source.json').exists()]))
    print(done.read_text(),flush=True)
def service(s,tag):
    verify(s,tag)
    j=job(s);out=j/'result';out.mkdir(exist_ok=False)
    lim=CAP[s];g=cgroup()
    prior=read(j/'prior-stop.json')
    assert prior['cumulative_gpu_lock_seconds']>prior['gpu_lock_seconds']>0 and prior['swap_peak']==0
    assert ('mmd-'+IDS[s]+'.service') in str(g)
    assert counter(g,'memory.max')==lim['ram'] and counter(g,'memory.swap.max')==0
    resource.setrlimit(resource.RLIMIT_FSIZE,(lim['disk'],lim['disk']))
    prep=read(j/'cpu-smoke.json')['actual']
    # Probes and setup are charged explicitly to the unexpanded original envelope.
    t=time.monotonic();cp=cpu(g)
    begin=None;end=None;source=None;err=None;checks={}
    prev=ROOT/'runs/research'/OLD_IDS[s]/'result'
    for k in 'DE':
        d=read(j/f'prior-{k}-source.json')
        for file,hash in (('filename','sha256'),('geometry_file','geometry_sha256')):
            p=(prev/d[file]).resolve()
            if sha(p)!=d[hash]:
                raise ValueError('Qualified D/E bytes differ from sealed receipt')
            d[file]=str(p)
        checks[k]=d
    prior_disk=prior['new_bytes']+52847  # initial mature H attempt receipt, counted once
    try:
        with SHARED.open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            begin=time.monotonic();due=begin+lim['gpu_s']-prior['cumulative_gpu_lock_seconds']-2
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                   V2_GPU_FD=str(lock.fileno()),V2_GPU_DEADLINE=str(due),
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            try:
                if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=4).strip():
                    raise RuntimeError('GPU has an actual external CUDA process')
                for source in 'R':
                    if prep['cpu_core_seconds']+cpu(g)-cp>=lim['cpu_s'] or usage_disk(j)+prior_disk>=lim['disk'] or time.monotonic()+3>=due:
                        raise RuntimeError('remaining approved resources exhausted')
                    env['V2_LATER_RESERVE']=str(AFTER[s][source])
                    proc=subprocess.run([str(RF_PY if source=='R' else PY),'-Bu',str(j/'export.py'),s,source,str(out)],cwd=ROOT,
                        env=env,pass_fds=(lock.fileno(),),timeout=max(1,due-time.monotonic()))
                    if proc.returncode:raise RuntimeError(f'Native source {source} exit {proc.returncode}')
                    r=read(out/f'{source}-source.json')
                    # Exporter hashed/releases each artifact after fsync; verify inode/size via presence here.
                    assert (out/r['filename']).is_file() and (out/r['geometry_file']).is_file()
                    checks[source]=r
            finally:end=time.monotonic()
        disk=usage_disk(j)+prior_disk; usedcpu=prep['cpu_core_seconds']+cpu(g)-cp; usedwall=prep['wall_seconds']+time.monotonic()-t; lock_s=end-begin
        if not(lock_s+prior['cumulative_gpu_lock_seconds']<=lim['gpu_s'] and usedcpu<=lim['cpu_s'] and usedwall<=lim['wall_s'] and disk<=lim['disk']):
            raise RuntimeError('cumulative export resource exceeded')
        # Written only after synchronous CUDA child return and owner releasing shared lock.
        publish(out/'manifest.json',dict(schema='mmd-v2-same-forward-native-bank-v1',split=s,
           cohort='A700' if s=='A' else 'H600-mature',images=700 if s=='A' else 600,
           origin='A-only-detectors, in-sample' if s=='A' else 'true mature 25-slot P2/P13',
           view='native-whole-no-flip',purpose='no fit/no H AP/no Test1000',
           associated_s0_anchor='old mature S0 separately; assemble REF* with current native same-forward D/E/R only',
           native_D_endpoint='same_weight_current_FP32_no_archive_join',recovery_authorization=ENDPOINT_APPROVAL,
           mature_R_endpoint_approval=REQUEST,reused_source_receipts_sha256={k:sha(j/f'prior-{k}-source.json') for k in 'DE'},
           source_seal=tag,protocol=PROTOCOL,sources=checks))
    except Exception as e:
        err=f'{type(e).__name__}: {e}'
    finally:
        man=out/'manifest.json'
        complete=dict(outcome='COMPLETE' if err is None else 'ENGINEERING_STOP',exit_code=0 if err is None else 1,
           source_stop=source if err else None,reason=err,seal=tag,qualified_sources=list(checks),
           gpu_lock_seconds=(end-begin) if end is not None else (0 if begin is None else None),
           cumulative_gpu_lock_seconds=(prior['cumulative_gpu_lock_seconds']+end-begin) if end is not None else prior['cumulative_gpu_lock_seconds'],
           prior_gpu_lock_seconds=prior['cumulative_gpu_lock_seconds'],
           cpu_core_seconds=prep['cpu_core_seconds']+cpu(g)-cp,wall_seconds=prep['wall_seconds']+time.monotonic()-t,prep_charged=prep,
           memory_peak=max(prep['peak_rss_bytes'],counter(g,'memory.peak')),
           swap_peak=counter(g,'memory.swap.peak') if (g/'memory.swap.peak').exists() else None,
           new_bytes=usage_disk(j)+prior_disk,current_attempt_bytes=usage_disk(j),
           manifest_sha256=sha(man) if man.exists() else None)
        publish(j/'complete.json',complete);print(json.dumps(complete),flush=True)
    if err:sys.exit(1)
if __name__=='__main__':
    action=sys.argv[1]
    if action=='enroll':enroll(sys.argv[2],sys.argv[3:])
    elif action=='plan':plan(sys.argv[2])
    elif action=='dispatch':dispatch(*sys.argv[2:])
    elif action=='service':service(*sys.argv[2:])
    else:raise SystemExit('Unknown mode')
