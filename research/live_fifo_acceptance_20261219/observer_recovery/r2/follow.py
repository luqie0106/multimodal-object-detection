#!/usr/bin/env python3
"""One-shot approval-scoped FIFO producer. No executor, retry, or global resume."""
import contextlib, copy, fcntl, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
R=Path.home()/'projects/mmd'
Q=R/'runs/ops/training-queue'
OLD=Q/'day-approved-follow-20261219a'
R1=Q/'day-approved-follow-20261219a-driver-timeout-r1'
O=Q/'day-approved-follow-20261219a-driver-quota-r2'
R1_UNIT='mmd-afternoon-native-follow-driver-timeout-r1-20261219a.service'
R1_SRC='ec64814bd85b51a2ba0cb670ddcf640d95131029520d0414b17b75f668c96f86'
R1_END='590f6d544af92d8d2e3449de6986f11c12d038e155a86573ad24bc46a3e1534f'
R1_RETIRE='88cc6fb87570d593a87a7dd43ed8d6cfb166a7e8472f2381b78b4b448938f774'
R1_MARK='72c9233b863e54a80c88ce74fb5f9a4b5d484d88ad443a5a65ed315251ff9fc0'
AUX_CUTOFF=1797669448
AUX_ID='codetr-b10-aux-query-20261219a'
OBSERVER_PREFLIGHT_CORE_CAP=45
APPROVED_PINS=None
OLD_UNIT='mmd-afternoon-native-follow-20261219a.service'
UNIT='mmd-afternoon-native-follow-driver-quota-r2-20261219a.service'
Q200='6230359b7ca957a71a7bc3f444db133df96a3f7ae99c5262a5aa2097d6766aa9'
OLD_CODE='d25f8b5ff3988e5a77b6c0aa11175e9dc5fca994641b7c80b00de75319a044ac'
H2_FINAL='05ad5b83cc4744663eee6207515b1284be1f12653893c7a53496ddcdbd36e74a'
H2_HOLD='cf49d80be1781c70a08af3f6256be16cfc67bef6682ad09a3be7b0c6ab289c1b'
MAX_DRIVER_TIMEOUTS=3
N=Q/'deploy-fault-isolation-20261219'
H2=Q/'h2x-e10-15h-only-20261219a'
A='Sentinel_13eff4a5551c8191adfb26ca25ec96ef'
OLD_B='astra-codetr-b50-e20-rolling-20261219a'
OLD_L='astra-codino-l-e24-continue-20261218a-order-r1'
STATE='7d4e52cdd49e56791ace0c0e202757ce7091f8fc0b947a1612648cf9bb121009'
OPEN, TARGET, CLOSE=1797663600,1797685200,1797688800
PINS={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
      'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799',
      'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
      'terminal_status.py':'e1ff91c1493b637dbbb88612e1519bef8ca0e58c994ed633f1a66dfe16662728'}
# path, source, signed spec, signed ready, trusted reviewer, expected reviewer type,
# complete-fit eligibility guard (B official signed epoch policy tests per epoch itself)
STAGES=(
 ('codetr-b10-aux-query-20261219a','a1192afd64d9e45604d5d8ff0f8a73a74e755135',
  'fifo-spec.json','9688ddebd081df6ebdc06463b1e3334cc479f4f386ba16380b07ecc06e0bc854',
  'ready.json','bdb9b13432623ee9a08f2263fea98495dd4315ce1077c184397de54e2bc82d76',
  '619310f61630b4622c6e2dc9a19f4b164bbeb2438ed26007d034b2c7b11ea2de','INDEPENDENT_PASS_B_AUX_QUERY_PRECHECK',600,8),
 ('astra-swinl-lr-e7-e8-20261219a','ffc977723bda9fa8aa7ffb9d4286f3c08d6acc65',
  'fifo-spec.json','4f21dcbbff0a79e2a73edaf14eb9534981468f867684d2cbaaf8e643c883a3d7',
  'ready.json','1f9ac9c00cd712b567f2233c14887b53c04040773fbbd5b1141d785b4a853060',
  'b4b01931860359924f38809deb9133e3981030ab41ae533f401b4f39ac70a9a4','INDEPENDENT_PASS_L_R_NATIVE_ADMISSION',2820,9),
 ('astra-codetr-b50-e20-hold-day-20261219a-r1','3505a16dc3c629ce6cea9aa1bef666143169fd18',
  'queue.ready.json','015c129877918f0dfc889725252d16ddfa9823fdf0b92c5d55375bc8de0650ac',
  'block-20/release-contract.json','ad9a83fdc2d15088b6d7ca29a5998e7a608636f607ba272cabfb12365f3d88b9',
  'b6fcd927f9c027a04deebe3de08c763c68b4d4c9ee8c1c9f15a7494cccb3d93e','INDEPENDENT_PASS_B_DAY_WINDOW_PRECHECK',780,8))
STOP={'done','failed','blocked','cancelled','skipped','interrupted'}
def need(x,m):
    if not x:raise ValueError(m)
def doc(p):return json.loads(p.read_text())
def sha(p):
    need(p.is_file() and p.stat().st_size<8<<20,'pin size/path '+str(p));return __import__('hashlib').sha256(p.read_bytes()).hexdigest()
def pin(p,h):
    need(sha(p)==h,'wrong exact SHA '+str(p));return p
def run(*argv):
    return subprocess.check_output(argv,text=True,timeout=6).strip()
def now():return time.time()
def hname(i):return 'owner-day-approved-postgpu-hold-'+str(i)+'-20261219a'
def native():
    for n,h in PINS.items():pin(N/n,h)
    sys.path.insert(0,str(N));import queue as n
    need(Path(n.__file__)==N/'queue.py' and Path(__file__).resolve()==O/'follow.py','wrong native queue module/source')
    global APPROVED_PINS
    pf=O/'release-pins.json'
    if pf.is_file():
        APPROVED_PINS=doc(pf)
        need(APPROVED_PINS.get('aux_latest_start_unix')==AUX_CUTOFF and
             APPROVED_PINS.get('aux',{}).get('directory')=='codetr-b10-aux-query-20261219a-day-window-r2'
             and APPROVED_PINS.get('lr',{}).get('directory')=='astra-swinl-lr-e7-e8-20261219a-aux-deadline-r1',
             'unexpected original owner scheduling substitutions')
    return n
def payload(i):
    name,source,s,sph,r,rh,vh,v,outbuf,mem=STAGES[i]
    t=R/'runs/research'/(name+'-day-window-r1' if not i else name)
    if APPROVED_PINS is not None and i<2:
        a=APPROVED_PINS['aux' if i==0 else 'lr']
        t=R/'runs/research'/a['directory']
        source,sph,rh,vh=a['source_alias'],a['spec_sha256'],a['ready_sha256'],a['review_sha256']
    review=doc(pin(t/'independent-review.json',vh))
    spec=doc(pin(t/s,sph))
    pin(t/r,rh)
    need(review['outcome']==v and review['ready_sha256']==rh and review['fifo_spec_sha256']==sph
         and source in review.values(),'bad independent witness '+name)
    need(spec['id']==name and spec.get('gpu') is True and spec.get('authorized') is True
         and len(spec['stages'])==1 and not spec.get('requires_artifacts')
         and 'resume_argv' not in spec['stages'][0] and 'protected_cpu_tail' not in spec,
         'actual scope derivative unsafe '+name)
    need(spec['authorization']==(A if i else 'Sentinel_c601fdc7373c8191b6f61ccc970072c4')
         and spec.get('after',[])==([STAGES[1][0]] if i==2 else []),'order/approval config '+name)
    return spec
def holdspec(i):
    d=O/f'hold-{i}'
    return dict(id=hname(i),directory=str(d/'fifo'),cwd=str(R),gpu=False,authorized=True,authorization=A,
        terminal_receipt=str(d/'hold.json'),stages=[dict(name='administrative_hold_only',
           argv=['/usr/bin/python3','-Bu',str(O/'follow.py'),'hold',str(i)])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
def exact_aux_skip(t):
    m=t.get('formal_terminal',{});p=O/'aux-deadline-skip.json'
    need(t['spec']['id']==AUX_ID and t.get('status')=='skipped' and
         t.get('task_outcome')=='OWNER_AUX_DEADLINE_SKIP' and not t.get('pid') and
         t.get('release_proof',{}).get('safe') is True and m.get('kind')=='owner_aux_deadline_skip'
         and m.get('path')==str(p),'not an exact owner deadline skip')
    w=doc(pin(p,m['sha256']))
    need(w.get('outcome')=='OWNER_AUX_DEADLINE_SKIP' and w.get('task_id')==AUX_ID
         and w.get('cutoff_utc')==AUX_CUTOFF and w.get('observed_at',0)>=AUX_CUTOFF
         and w.get('no_gpu_forward') is True and w.get('verified_gpu_release') is True,'invalid deadline attestation')
    return {'id':AUX_ID,'exit_code':None,'outcome':t['task_outcome'],'formal_terminal':m,'gpu':t['release_proof']['gpu']}

def terminal(n,t,hold=False):
    if t.get('status')=='skipped' and not hold:return exact_aux_skip(t)
    d=t.get('release_proof',{});g=d.get('gpu',{})
    need(t['status'] in STOP and d.get('safe') is True and not t.get('pid')
         and len(g.get('devices_mib',{}))==1 and max(g['devices_mib'].values())<=172 and not g.get('compute_apps'),
         'native true resource release/reaped/driver required')
    m=t.get('formal_terminal',{});kind=m.get('kind');p=n.outcome.terminal_path(t['spec'])
    need(p is not None and str(p)==m.get('path'),'missing declared terminal identity')
    if kind=='fresh':
        z=doc(pin(p,m['sha256']))
        need(list(n.outcome.stamp(p))==m['stamp'],'terminal changed since exact native check')
        label=n.outcome.assess(z,t.get('exit_code',0),t['spec'].get('complete_outcomes',[]))
        need(label==t['task_outcome'] and label!='EXECUTION_DONE_UNVERIFIED','terminal outcome mismatch')
        need(not any(z.get(k) is False for k in ('verified_gpu_release','gpu_release_safe','safe_release','safe_gpu_handoff')),'child explicitly unsafe')
    else:
        need(not hold and kind=='missing' and not p.exists()
             and t['task_outcome']=='ENGINEERING_FAILURE' and t['status']=='failed'
             and t.get('exit_code',0)!=0,'no authentic clean missing-terminal execution failure')
        s=t['spec']['stages'][0]
        ar=doc(Path(t['spec']['directory'])/(s['name']+f".attempt-{t['attempt_start_ns']}.json"))
        need(ar['run_token']==t['run_token'] and ar['exit_code']==t['exit_code'] and ar['argv']==s['argv'],
             'absent exact native attempt receipt')
    if hold:need(t['status']=='done' and t['task_outcome']=='COMPLETED','prior admin barrier did not finish')
    return {'id':t['spec']['id'],'exit_code':t.get('exit_code',0),'outcome':t['task_outcome'],
            'formal_terminal':m,'gpu':g}
def route(i,q,n):
    spec=payload(i);h=holdspec(i);n.validate(spec);n.validate(h)
    need(len(q['tasks'])==200+2*i and q['paused'] and q['pause_policy']==dict(manual=True,system=None)
         and not q.get('release_fence') and not any(t['status']=='running' for t in q['tasks']),
         'not the sole predecessor scope and manual-only pause')
    need(n.find(q,OLD_L)['task_outcome']=='INTERRUPTED_BY_PAUSE' and n.find(q,OLD_B)['status']=='queued',
         'protected legacy training changed')
    presure,prevhold=q['tasks'][-2:]
    previous='astra-h2x-step52-e10-20261219a' if not i else STAGES[i-1][0]
    hp='h2x-step52-e10-post-gpu-manual-hold-20261219a' if not i else hname(i-1)
    if not i:
        pin(H2/'native-queue-before.json',STATE)
        need(doc(H2/'native-queue-before.json')['tasks']==q['tasks'][:198],
             'old queue history changed after activation')
    need(presure['spec']['id']==previous and prevhold['spec']['id']==hp and
         (presure['logical_slot'],presure['attempt_ordinal'],prevhold['logical_slot'],prevhold['attempt_ordinal'])==
         (168,29+2*i,168,30+2*i), 'prior pair lost exact logical order')
    p=terminal(n,presure);mh=terminal(n,prevhold,hold=True)
    marking=doc(Path(mh['formal_terminal']['path']))
    need(marking['preceding']==p['id'] and marking['preceding_formal_terminal']==p['formal_terminal'],
         'hold did not bind exact predecessor terminal')
    need(not any(t['spec']['id'] in (spec['id'],h['id']) for t in q['tasks']) and
         not Path(spec['directory']).exists() and not n.outcome.terminal_path(spec).exists(),
         'duplicate task or artifact identity')
    w=copy.deepcopy(q)
    for j,x in enumerate((spec,h),31+2*i):
        w['tasks'].append(dict(spec=x,status='queued',stage=0,added=now(),logical_slot=168,attempt_ordinal=j,
                               owner_day_scoped_approval=A))
    w['pause_policy']=dict(manual=False,system=None);n.sync_pause(w)
    need(w['tasks'][:len(q['tasks'])]==q['tasks'] and
         [x['spec']['id'] for x in n.logical_rows(w) if x['status'] not in STOP][:2]==[spec['id'],h['id']] and
         n.eligible(w)[0]['spec']==spec and not n.outcome.unmet(w['tasks'][-2],n.eligible(w)[1]),
         'not exact native independent execution pair')
    return w,p,mh
@contextlib.contextmanager
def lock(p):
    with p.open('r+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
class DriverSnapshotTimeout(BlockingIOError):
    pass
def checked_driver(n,driver_readable=None):
    try:
        g=n.release.gpu_snapshot()
    except subprocess.TimeoutExpired as e:
        # No GPU inference, release claim or queue write is allowed from an
        # unreadable driver. Retry through the complete original guard.
        raise DriverSnapshotTimeout('original NVIDIA inventory query timed out') from e
    if driver_readable is not None:driver_readable()
    if len(g['devices_mib'])!=1 or g['compute_apps'] or max(g['devices_mib'].values())>172:
        raise BlockingIOError('driver still occupied')
    return g

def ensure_gpu_host(n,i,driver_readable=None):
    g=checked_driver(n,driver_readable)
    f=pin(R/'runs/ops/recovery-memory-v1-20261218a/admission.py','8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042')
    s=importlib.util.spec_from_file_location('shared_exact_host',f);host=importlib.util.module_from_spec(s);s.loader.exec_module(host)
    o=host.snapshot();mem=STAGES[i][-1]
    if not host.plan(o,memory_limit=mem*host.G,minimum_memory=mem*host.G,minimum_available=10*host.G,
                     swap_limit=0,requested_swap=0):raise BlockingIOError('native host pressure or live sidecar promises')
    pressure=lambda a,n=0:float(Path('/proc/pressure/'+a).read_text().splitlines()[n].split()[1].split('=')[1])
    if pressure('io')>=3 or pressure('io',1)>=1 or pressure('cpu')>=4:raise BlockingIOError('CPU or IO outside normal low-start protection')
    need(shutil.disk_usage(R).free>=4*host.G,'insufficient protected disk headroom')
    return {'driver':g,'host':o}
def exclusive_marker(p,label):
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=False)
    with p.open('x') as f:f.write(label+'\n');f.flush();os.fsync(f.fileno())
    fd=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def enabled():
    return not (O/'operator-stop').exists() and not (OLD/'operator-stop').exists()

def tax(n,mode,i=None,driver_readable=None):
    if mode=='hold':
        with lock(Q/'control.lock'):
            q=doc(Q/'state.json');a,h=q['tasks'][-2:];f=q.get('release_fence',{})
            need(a['spec']['id']==STAGES[i][0] and h['spec']==holdspec(i) and h['status']=='running'
                 and f.get('id')==hname(i) and f.get('token')==h['run_token']==os.environ.get('MMD_QUEUE_RUN_TOKEN')
                 and os.environ.get('MMD_PAUSE_FILE')==str(Path(h['spec']['directory'])/'pause.request')
                 and 'MMD_GPU_LOCK_FD' not in os.environ,'wrong actual native hold invocation')
            p=terminal(n,a)
            d=Path(h['spec']['terminal_receipt'])
            need(not d.exists(),'duplicate hold receipt')
            n.write(d,dict(outcome='COMPLETE',reason='SCOPED_OWNER_BARRIER_ONLY',preceding=p['id'],
                           preceding_formal_terminal=p['formal_terminal'],preceding_task_outcome=p['outcome']))
        return
    need(mode=='next' and i in range(3),'not the one approved next subject')
    cut=STAGES[i][-2];t=now()
    if i==0 and t>=AUX_CUTOFF:raise BlockingIOError('Aux absolute cutoff already passed')
    need(enabled() and OPEN<=t and t+cut<=CLOSE,'operator stop or insufficient approved time for next sealed unit')
    need(os.environ.get('FOLLOW_CPU_ONLY')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'MMD_GPU_LOCK_FD' not in os.environ,'not dedicated CPU-only service')
    with lock(Q/'control.lock'):
        q=doc(Q/'state.json')
        w,sub,oldhold=route(i,q,n)
        with lock(R/'runs/ops/mmd-next-stage-20261209.gpu.lock'), lock(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'):
            proof=ensure_gpu_host(n,i,driver_readable)
            if i==0 and now()>=AUX_CUTOFF:
                raise BlockingIOError('Aux absolute cutoff reached during admission')
            need(enabled() and now()+cut<=CLOSE,'scope revoked or owner hard clock crossed during admission')
            x=w['tasks'][-1]['spec']
            exclusive_marker(Path(x['directory'])/'pause.request','Only '+w['tasks'][-2]['spec']['id']+' authorized; keep legacy L/B untouched.')
            n.write(O/f'before-{i}.json',q)
            need(enabled() and now()+cut<=CLOSE,'not allowed at exact native state commit')
            n.write(Q/'state.json',w)
            need(doc(Q/'state.json')==w,'actual original state readback mismatch')
            n.write(O/f'append-{i}.json',dict(outcome='APPENDED_NATIVE_PAIR_NO_LEGACY_RELEASE',source_role='approved one or hold',
                    case=i,submitted_at=t,preferred_21=t+cut<=TARGET,expected_next=[201+2*i,202+2*i],
                    ids=[y['spec']['id'] for y in w['tasks'][-2:]],prior=sub,prior_hold=oldhold,proof=proof))
def record_aux_skip(n,driver_readable=None):
    need(enabled() and now()>=AUX_CUTOFF,'not the actual authorized cutoff')
    with lock(Q/'control.lock'):
        q=doc(Q/'state.json');k=len(q['tasks'])
        if q.get('release_fence') or any(t['status']=='running' for t in q['tasks']):
            raise BlockingIOError('actual native claim appeared, do not cancel')
        need(not q['pause_policy'].get('system'),'system stop cannot be changed')
        if k==200:
            w,_,_=route(0,q,n)
            previous=None
        elif k==202:
            if q.get('paused') or q['pause_policy'].get('manual'):
                raise BlockingIOError('manual or system pause must not be lifted during a queued skip')
            w=copy.deepcopy(q)
            a,h=q['tasks'][-2:]
            need(a['spec']==payload(0) and h['spec']==holdspec(0) and a['status']=='queued' and h['status']=='queued'
                 and not a.get('attempt_start_ns') and not a.get('pid') and not a.get('run_token')
                 and not Path(a['spec']['directory']).exists(),'not an untouched queued Aux')
            previous=a
        else:raise ValueError('not the exact Aux physical slot')
        with lock(R/'runs/ops/mmd-next-stage-20261209.gpu.lock'),lock(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'):
            g=checked_driver(n,driver_readable)
            p=O/'aux-deadline-skip.json'
            t=now()
            need(enabled() and t>=AUX_CUTOFF and not p.exists(),'deadline/scope changed or skip already recorded')
            n.write(p,dict(outcome='OWNER_AUX_DEADLINE_SKIP',task_id=AUX_ID,cutoff_utc=AUX_CUTOFF,observed_at=t,
                 no_gpu_forward=True,verified_gpu_release=True,previously_queued=k==202,
                 native_prior_row=previous,driver=g))
            a,h=w['tasks'][-2:];hfile=Path(h['spec']['directory'])/'pause.request'
            a.update(status='skipped',stage=0,task_outcome='OWNER_AUX_DEADLINE_SKIP',finished=t,pid=None,
                 formal_terminal={'kind':'owner_aux_deadline_skip','path':str(p),'sha256':sha(p)},
                 release_proof={'safe':True,'gpu':g,'never_launched':True})
            if k==200:
                exclusive_marker(hfile,'Aux never started before owner cutoff; exact scoped hold.')
            else:need(hfile.is_file(),'original exact scoped hold marker is absent')
            need(w['tasks'][:200]==q['tasks'][:200] and n.eligible(w)[0]['spec']==h['spec']
                 and enabled(),'only the true Aux skip followed by its original scoped hold is allowed')
            n.write(Q/'state.json',w)
            need(doc(Q/'state.json')==w,'native skip transaction did not read back')
            print('Actual deadline skipped only never-started Aux; untouched existing research rows',flush=True)

def stop_only(n):
    # An operator pause is serialized against the same canonical transaction.
    # It does not signal an already running job or change the native queue.
    with lock(Q/'control.lock'):
        p=O/'operator-stop'
        with p.open('x') as out:
            out.write('Operator stopped unattended further dispatch.\n');out.flush();os.fsync(out.fileno())
        z=os.open(O,os.O_DIRECTORY)
        try:os.fsync(z)
        finally:os.close(z)

def recovery_base(n):
    need(not (OLD/'operator-stop').exists(),'original owner stop is still in force')
    pin(OLD/'follow.py',OLD_CODE)
    pin(R1/'follow.py',R1_SRC)
    stop=doc(pin(R1/'observer-terminal.json',R1_END))
    ret=doc(pin(R1/'maintenance-retirement.json',R1_RETIRE))
    pin(R1/'operator-stop',R1_MARK)
    r1=dict(l.split('=',1) for l in run('systemctl','--user','show',R1_UNIT,
                       '-pMainPID','-pControlPID','-pActiveState','-pControlGroup').splitlines())
    need(stop.get('outcome')=='EXPLICIT_OPERATOR_STOP_NO_QUEUE_EDIT'
         and ret.get('outcome')=='ONLY_CPU_OBSERVER_MAINTENANCE_RETIREMENT_NO_QUEUE_WRITE'
         and ret.get('native_q_sha256')==Q200 and ret.get('marker_sha256')==R1_MARK
         and ret.get('no_research_task_signal') is True
         and (r1.get('MainPID'),r1.get('ControlPID'),r1.get('ActiveState'),r1.get('ControlGroup'))==('0','0','inactive','')
         and not (R1/'append-0.json').exists(),'r1 not durably maintenance-retired before any append')
    q=doc(pin(Q/'state.json',Q200))
    old=dict(l.split('=',1) for l in run('systemctl','--user','show',OLD_UNIT,
                  '-pActiveState','-pMainPID','-pControlPID','-pInvocationID','-pExecMainStatus').splitlines())
    need(old==dict(ActiveState='failed',MainPID='0',ControlPID='0',InvocationID='5fbf7ee395334430a9d39667a1d5f301',
                   ExecMainStatus='1'),'previous observer not the positively drained failed original')
    _,sub,hold=route(0,q,n)
    need(sub['outcome']==hold['outcome']=='COMPLETED' and sub['formal_terminal']['sha256']==H2_FINAL
         and hold['formal_terminal']['sha256']==H2_HOLD and not (OLD/'append-0.json').exists(),
         'not the exact native E10/hold safe boundary, or duplicate Aux')
    return q,sub,hold

def actual_preview(n):
    for i in range(3):n.validate(payload(i));n.validate(holdspec(i))
    with lock(Q/'control.lock'):
        q,sub,hold=recovery_base(n)
        w,_,_=route(0,q,n)
        with lock(R/'runs/ops/mmd-next-stage-20261209.gpu.lock'),lock(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'):
            proof=ensure_gpu_host(n,0)
    return dict(outcome='ACTUAL_NATIVE_R2_PREVIEW_NO_QUEUE_WRITE',gpu_zero=True,prior=sub,prior_hold=hold,
                base_sha=Q200,ids=[j['spec']['id'] for j in w['tasks'][-2:]],proof=proof,code_sha=sha(O/'follow.py'))

def observer(n,review_sha):
    need(APPROVED_PINS is not None,'updated cutoff and skip-aware frozen independent manifests required')
    rev=doc(pin(O/'independent-review.json',review_sha))
    need(rev.get('outcome')=='INDEPENDENT_PASS_NATIVE_OBSERVER_CPU_QUOTA_R2'
         and rev.get('source_sha256')==sha(O/'follow.py') and rev.get('base_q_sha256')==Q200
         and rev.get('cold_receipt_sha256')==sha(O/'cold-receipt.json')
         and rev.get('release_pins_sha256')==sha(O/'release-pins.json'),'independent r2 review is mandatory')
    need(OPEN<=now() and now()+STAGES[0][-2]<CLOSE,'outside original adequate day window')
    with lock(Q/'control.lock'):
        recovery_base(n)
    x=O/'observer-armed.json';need(not x.exists(),'already started')
    inv=os.environ.get('INVOCATION_ID','')
    need(len(inv)==32 and os.environ.get('FOLLOW_CPU_ONLY')=='1' and UNIT in Path('/proc/self/cgroup').read_text(),
         'not own bounded r1 observer service')
    for i in range(3):payload(i)
    n.write(x,dict(outcome='READY_R2_RECOVERY_AFTER_R1_DRAIN_AND_RELEASED_H2',invocation=inv,pid=os.getpid(),
                  window=[OPEN,TARGET,CLOSE],code_sha=sha(O/'follow.py'),review_sha256=review_sha))
    cgp=Path('/sys/fs/cgroup')/next(x.split(':',2)[2].lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    need((cgp/'cpu.max').read_text().strip()=='50000 100000' and os.sched_getaffinity(0)=={7},
         'not the exact one-physical-core fifty-percent observer envelope')
    timeouts=0
    def clear_driver_timeouts():
        nonlocal timeouts
        timeouts=0
    while now()<CLOSE+120:
        if not enabled():
            n.write(O/'observer-terminal.json',dict(outcome='EXPLICIT_OPERATOR_STOP_NO_QUEUE_EDIT'));return
        q=doc(Q/'state.json');k=len(q['tasks'])
        if q.get('pause_policy',{}).get('system'):
            n.write(O/'observer-terminal.json',dict(outcome='STOP_SYSTEM_PAUSE_NOT_TOUCHED',state=q['pause_policy'],fence=q.get('release_fence'),rows=k));return
        if k not in (200,202,204,206):raise ValueError('new outside scope, no execution permitted')
        elapsed_cpu=int(dict(row.split() for row in (cgp/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
        if elapsed_cpu>=OBSERVER_PREFLIGHT_CORE_CAP:
            n.write(O/'observer-terminal.json',dict(outcome='OBSERVER_CPU_ACCOUNTING_PROTECTION_HOLD',rows=k,cpu_s=elapsed_cpu));return
        can_skip=now()>=AUX_CUTOFF and (k==200 or (k==202 and q['tasks'][-2]['status']=='queued')) and not q.get('release_fence')
        if can_skip:
            try:record_aux_skip(n,clear_driver_timeouts)
            except DriverSnapshotTimeout as e:
                timeouts+=1
                print(f'{int(now())} deadline branch driver unreadable {timeouts}/{MAX_DRIVER_TIMEOUTS}',flush=True)
                if timeouts>=MAX_DRIVER_TIMEOUTS:
                    n.write(O/'observer-terminal.json',dict(outcome='DRIVER_UNREADABLE_ORIGINAL_GATES_HELD',case=0,rows=k,timeouts=timeouts,queue_write=False,error=str(e)));return
            except BlockingIOError:pass
            time.sleep(25);continue
        if not q.get('release_fence') and q.get('paused') and q['tasks'][-1]['status']=='done' and k>=200:
            i=(k-200)//2
            if i==3:
                n.write(O/'observer-terminal.json',dict(outcome='LAST_ADMIN_HOLD_RELEASED_NO_EXTRA_WORK',rows=k,final_hold=terminal(n,q['tasks'][-1],hold=True)));return
            if now()+STAGES[i][-2]>CLOSE:
                n.write(O/'observer-terminal.json',dict(outcome='NO_COMPLETE_UNIT_IN_HARD_OWNER_WINDOW',case=i,rows=k));return
            try:
                tax(n,'next',i,clear_driver_timeouts)
            except DriverSnapshotTimeout as e:
                timeouts+=1
                print(f'{int(now())} unreadable NVIDIA inventory {timeouts}/{MAX_DRIVER_TIMEOUTS} case={i}; no lease or queue write',flush=True)
                if timeouts>=MAX_DRIVER_TIMEOUTS:
                    n.write(O/'observer-terminal.json',dict(outcome='DRIVER_UNREADABLE_ORIGINAL_GATES_HELD',case=i,rows=k,
                        timeouts=timeouts,queue_write=False,error=str(e)));return
            except BlockingIOError as e:print(f'{int(now())} guarded native gate case={i}: {e}',flush=True)
        time.sleep(min(25,max(.2,AUX_CUTOFF-now())) if now()<AUX_CUTOFF else 25)
    n.write(O/'observer-terminal.json',dict(outcome='OWNER_WINDOW_OVER',rows=len(doc(Q/'state.json')['tasks'])))
if __name__=='__main__':
    n=native()
    if sys.argv[1]=='validate':
        print(json.dumps(actual_preview(n),sort_keys=True))
    elif sys.argv[1]=='hold':tax(n,'hold',int(sys.argv[2]))
    elif sys.argv[1]=='operator-stop':stop_only(n)
    elif sys.argv[1]=='watch':observer(n,sys.argv[2])
    else:raise ValueError('no generic resume/other operation')
