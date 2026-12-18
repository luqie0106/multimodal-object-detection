"""Bind approved 5d121d9 DR457 to the existing FIFO and finite user service."""
import hashlib,json,os,resource,runpy,subprocess,sys,time
from pathlib import Path

ROOT=Path('/home/luqie/projects/mmd')
J=Path(__file__).resolve().parent
Q=ROOT/'runs/ops/training-queue'
QPY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
ID='hybrid-qf-a-dr457-20261218a'
UNIT='mmd-'+ID+'.service'
REQUEST='Sentinel_741c1fb7e8bc8191ad01780ab062c037'
FROZEN='5d121d908991d1ba35e6232abcdd0bf4edae6b90'
SOURCE='65b214f8e565ff7ee5afec66c5e637b0c293674659f1de7f5ce2d07691d48f4a'
LIMITS=dict(gpu_s=360,cpu_s=360,wall_s=600,cuda_reserved=4<<30,ram=6<<30,swap=0,added_disk=250<<20)
FILES=('dr457.py','dr457_service.sh','dr457_queue.py','prep.json','owner-approved.json')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text())


def write(p,obj):
    temp=p.with_suffix('.part')
    with temp.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.rename(p)


def plan():
    prep=read(J/'prep.json')
    assert prep['mode']=='CPU_PREPARED_NOT_AUTHORIZED_FOR_GPU' and prep['images']==457 and prep['scenes']==127
    assert sha(J/'dr457.py')==SOURCE==prep['source_sha'] and prep['limits_proposed']==LIMITS
    assert not any((J/k).exists() for k in ('started','complete.json','features-DB457.pt','features-RB457.pt'))
    write(J/'owner-approved.json',dict(owner_approval_message=REQUEST,research_source=FROZEN,
        source_sha=SOURCE,limits=LIMITS,cohort_sha=prep['cohort_sha']))
    write(J/'formal-seal.json',dict(request=REQUEST,frozen=FROZEN,limits=LIMITS,files={x:sha(J/x) for x in FILES}))
    tag=sha(J/'formal-seal.json')
    v=['/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'dispatch',tag]
    s=dict(id=ID,directory=str(J/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
           resource_envelope=LIMITS,terminal_receipt=str(J/'complete.json'),
           stages=[dict(name='export_dr457_only',argv=v,resume_argv=v)],env={'CUDA_VISIBLE_DEVICES':''},
           shared_lock_held_by='dedicated user systemd service, frozen DR457 shell')
    runpy.run_path(str(QPY))['validate'](s)
    write(J/'spec.json',s)
    print('Prepared formal spec; not yet enrolled',sha(J/'spec.json'),flush=True)


def enroll():
    ctl=runpy.run_path(str(QPY));spec=read(J/'spec.json')
    ctl['validate'](spec)
    with ctl['state'](Q) as q:
        ids=[x['spec']['id'] for x in q['tasks']]
        if ID in ids or any(x['spec']['directory']==spec['directory'] for x in q['tasks']):
            raise ValueError('duplicate ID/directory')
        before=ids[-1] if ids else None;idx=len(ids)
        q['tasks'].append(dict(spec=spec,status='queued',stage=0,added=time.time()))
        r=dict(id=ID,index=idx,after=before,before=None,paused=q['paused'],status='queued',
               unchanged_running=[x['spec']['id'] for x in q['tasks'] if x['status']=='running'],
               spec_sha=sha(J/'spec.json'),seal_sha=sha(J/'formal-seal.json'),
               approved_by=REQUEST,frozen=FROZEN,resource_envelope=LIMITS)
    latest=read(Q/'state.json')['tasks'];i=next(n for n,x in enumerate(latest) if x['spec']['id']==ID)
    if i and latest[i-1]['spec']['id']!=before:raise ValueError('queue predecessor drift')
    r['readback_status']=latest[i]['status']
    r['readback_following']=latest[i+1]['spec']['id'] if i+1<len(latest) else None
    write(J/'queued.json',r);print(json.dumps(r),flush=True)


def verify(tag):
    p=J/'formal-seal.json'
    assert sha(p)==tag
    z=read(p)
    assert z['request']==REQUEST and z['frozen']==FROZEN and z['limits']==LIMITS
    assert all(sha(J/x)==z['files'][x] for x in FILES)
    assert [x['spec']['id'] for x in read(Q/'state.json')['tasks'] if x['status']=='running']==[ID]


def dispatch(tag):
    verify(tag)
    done=J/'complete.json'
    if done.exists():
        assert read(done)['seal']==tag;print(done.read_text());return
    if (J/'started').exists():
        if subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('original service still active; no budget reset')
        write(done,dict(outcome='ENGINEERING_STOP',exit_code=1,seal=tag,error='interrupted service; no automatic retry'))
        print(done.read_text());return
    (J/'started').touch(exist_ok=False)
    props=['RuntimeMaxSec=598s','CPUQuota=60%','MemoryMax=6G','MemorySwapMax=0','UMask=0077',
           'Nice=19','IOSchedulingClass=idle','Restart=no','KillMode=control-group','TimeoutStopSec=2',
           'StandardOutput=append:'+str(J/'service.log'),'StandardError=append:'+str(J/'service.log')]
    cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
         *['--property='+z for z in props],'/usr/bin/python3','-Bu',str(Path(__file__).resolve()),'service',tag]
    p=subprocess.run(cmd)
    if not done.exists():
        if subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('service still active; not retrying')
        write(done,dict(outcome='ENGINEERING_STOP',exit_code=p.returncode or 1,seal=tag,
                        error='service terminated without terminal receipt',
                        preserved={k:(J/f'features-{k}B457.pt').exists() for k in 'DR'}))
    # Keep bounded experiment status in the actual terminal receipt, not as a
    # queue-wide pause that would alter the independently authorized work.
    print(done.read_text(),flush=True)


def service(tag):
    verify(tag)
    rel=next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/rel
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==LIMITS['ram']
    assert int((cg/'memory.swap.max').read_text())==0
    d=110<<20
    resource.setrlimit(resource.RLIMIT_FSIZE,(d,d))
    t=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1')
    proc=subprocess.run(['/bin/bash',str(J/'dr457_service.sh'),str(J)],cwd=ROOT,env=env)
    duration=time.monotonic()-t
    extra={};corrupt=False
    for k in 'DR':
        rp=J/('export-'+k+'.json');fp=J/('features-'+k+'B457.pt')
        if rp.exists() and fp.exists():
            z=read(rp)
            if z['images']==457 and z['sha']==sha(fp):extra[k]=z
            else:corrupt=True
    size=sum(p.stat().st_size for p in J.rglob('*') if p.is_file())
    ok=not proc.returncode and len(extra)==2 and not corrupt and size<=LIMITS['added_disk']
    cpu=int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    write(J/'complete.json',dict(outcome='COMPLETE' if ok else 'ENGINEERING_STOP',
          exit_code=0 if ok else proc.returncode or 1,seal=tag,gpu_lock_upper_s=duration,
          wall_s=time.monotonic()-t,cpu_core_s=cpu,memory_peak=int((cg/'memory.peak').read_text()),
          disk_bytes=size,certified_exports=extra,raw_service_exit=proc.returncode,
          note='No AP/score evaluation or training. Completed individual exports retained on stop.'))
    return 0 if ok else 1


if __name__=='__main__':
    m=sys.argv[1]
    if m=='plan':plan()
    elif m=='enroll':enroll()
    elif m=='dispatch':dispatch(sys.argv[2])
    elif m=='service':sys.exit(service(sys.argv[2]))

