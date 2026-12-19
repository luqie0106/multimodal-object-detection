"""Native FIFO scoped producer for one reviewed 15:00 H2-X E10 continuation then owner pause."""
import datetime as dt, copy, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
R=Path.home()/'projects/mmd'
Q=R/'runs/ops/training-queue'
N=Q/'deploy-fault-isolation-20261219'
O=Q/'h2x-e10-15h-only-20261219a'
T=R/'runs/research/astra-h2x-step52-e10-20261219a'
A=T.name
H='h2x-step52-e10-post-gpu-manual-hold-20261219a'
AUTH='Sentinel_13eff4a5551c8191adfb26ca25ec96ef'
POLICY='owner_h2x_e10_only_in_15h_window_after_ecdet'
SUB='4a4f9689fc6e3f8a47b133ce579a636269776d6787830a49acecf392ea32167b'
SPEC='34c88c99b19bc36547ad659e0ae278e992f939c7e9877c5f502e2df59efdd48a'
REV='4759a75942bed59b547266af5f7bf5677395db4d3793da8739a1a5409b99fdb6'
SRC='55714f0589ebe28a9d986b652baa7b5fe2e2a67e'
G=1<<30
STOP={'done','failed','blocked','cancelled','skipped','interrupted'}
PINS={'queue.py':'51cf28acbe48942329974f8a24f0ea7d54fefb5f5efbf426831c1922a3609419',
      'release.py':'d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799',
      'outcome.py':'9ba373dfb65d2ac6d957011bfb3be81c4e6355a516b0e10dc3843c4fab9a0b15',
      'terminal_status.py':'e1ff91c1493b637dbbb88612e1519bef8ca0e58c994ed633f1a66dfe16662728'}
OLD_L='astra-codino-l-e24-continue-20261218a-order-r1'

def req(v,m):
    if not v:raise ValueError(m)
def doc(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,h):req(p.is_file() and sha(p)==h,'SHA mismatch '+str(p));return p
def one(q,s):
    x=[v for v in q['tasks'] if v['spec']['id']==s]
    req(len(x)==1,'nonunique '+s);return x[0]
def run(*argv):
    return subprocess.check_output(argv,text=True,timeout=6).strip()
def drained(u):
    z=dict(l.split('=',1) for l in run('systemctl','--user','show',u,'-pActiveState','-pMainPID','-pControlPID','-pControlGroup').splitlines())
    return z.get('ActiveState')=='inactive' and z.get('MainPID')==z.get('ControlPID')=='0' and not z.get('ControlGroup')
def spec_hold():
    return dict(id=H,directory=str(O/'hold/fifo'),cwd=str(R),gpu=False,authorized=True,authorization=AUTH,
        terminal_receipt=str(O/'hold/hold.json'),stages=[dict(name='administrative_hold_only',
          argv=['/usr/bin/python3','-Bu',str(O/'enroll.py'),'hold'])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
def original(n):
    q=doc(pin(Q/'state.json','7d4e52cdd49e56791ace0c0e202757ce7091f8fc0b947a1612648cf9bb121009'))
    req(len(q['tasks'])==198 and q['paused'] and q['pause_policy']==dict(manual=True,system=None) and
        not q.get('release_fence') and not any(z['status']=='running' for z in q['tasks']) and policy_absent(q),
        'prior manual pause and exact number of rows required')
    ex,old=q['tasks'][-2:]
    req(old['spec']['id']=='ecdet-x-context-r1-post-gpu-manual-hold-20261219a' and
        old['status']=='done' and old['task_outcome']=='COMPLETED' and old['release_proof']['safe'] is True and
        old['formal_terminal']['kind']=='fresh' and
        sha(Path(old['formal_terminal']['path']))==old['formal_terminal']['sha256'],
        'not the true prior post-expert barrier')
    req(one(q,OLD_L)['task_outcome']=='INTERRUPTED_BY_PAUSE' and
        one(q,'astra-codetr-b50-e20-rolling-20261219a')['status']=='queued','older longtrain not protected')
    req(ex['spec']['id']=='ecdet-x-context-paired-20261219a-r1' and ex['status'] in ('done','failed') and
        ex['task_outcome'] in ('COMPLETED','ENGINEERING_FAILURE') and ex['release_proof']['safe'] is True and
        ex['formal_terminal']['kind']=='fresh' and
        sha(Path(ex['formal_terminal']['path']))==ex['formal_terminal']['sha256'], 'expert did not truly terminate and release')
    z=doc(Path(ex['formal_terminal']['path']));u=z['cpu_service_properties']
    req(z['outcome'] in ('COMPLETE','ENGINEERING_STOP') and z['gpu_release_safe'] and
        u['ActiveState'] in ('failed','inactive') and u['MainPID']==u['ControlPID']=='0'
        and not u['ControlGroup'], 'ECDet foreign/living context or unproven service stop')
    X=R/'runs/research/ecdet-x-context-paired-20261219a-r1'
    if ex['task_outcome']=='COMPLETED':
        cpu=doc(X/'score-terminal.json')
        req(cpu['outcome']=='COMPLETE' and cpu['exit_code']==0 and
            cpu['gpu_seal']==z['seal_sha'] and sha(X/'score-result.json')==cpu['sha'] and
            drained('mmd-ecdet-x-context-paired-20261219a-r1-score.service'), 'expert scoring and true release required beforehand')
    else:
        req(z['outcome']=='ENGINEERING_STOP' and z['seal_sha'] is None and
            not (X/'export-seal.json').exists() and not (X/'score-start.json').exists(), 'expert remains genuinely scoreable')
    past=one(q,'astra-h2x-gpu-admit-20261219a')
    ep=Path(past['formal_terminal']['path'])
    hp=doc(pin(ep,'99d47f435e2ac556dbe89fec34c98e712aa3f2c6e13cf093b1665798adc3d76f'))
    req(past['status']=='done' and past['task_outcome']=='COMPLETED' and past['release_proof']['safe']
        and past['formal_terminal']['sha256']==sha(ep) and hp['verified_gpu_release'] and
        sha(ep.parent/'independent-step-000052.json')==hp['sealed']['independent-step-000052.json'],
        'H2 E10 needs the actual exact healthy previously admitted step52')
    req(not any(z['spec']['id'] in (A,H) for z in q['tasks']) and
        not (T/'fifo').exists() and not (T/'gpu-terminal.json').exists(),
        'cannot duplicate existing H2-X E10 artifacts')
    return q
def policy_absent(q):
    return POLICY not in q
def main(mode):
    req(mode in ('preview','activate','hold'),'scope')
    for name,h in PINS.items(): pin(N/name,h)
    sys.path.insert(0,str(N));import queue as n
    req(Path(n.__file__)==N/'queue.py' and Path(__file__).resolve()==O/'enroll.py','not isolated real native queue')
    src=doc(pin(T/'ready.json',SUB));a=doc(pin(T/'independent-review.json',REV));s=doc(pin(T/'fifo-spec.json',SPEC))
    req(a['outcome']=='INDEPENDENT_PASS_H2X_E10_PRECHECK' and src['absolute_target']==7000 and
        (src['source_commit'],a['source_commit'],a['ready_sha256'],a['fifo_spec_sha256'])==(SRC,SRC,SUB,SPEC)
        and s['authorization']==AUTH and s['id']==A and s['gpu'] is True and len(s['stages'])==1,
        'not exact owner and independent-science identity')
    pre=doc(pin(T/'cuda-hidden-precheck.json','c8db126c7ce7cab24b8e0c7df0f0295ecdf15e63aa8b0fa429973b956727826c'))
    cp=doc(pin(T/'cpu-restore.json','c19e9299dc275dee5d929fbed2ca984d9c049c12d71ae6429a040cba8e69eb2f'))
    req(pre['status']=='PASS_GPU_HIDDEN_REAL_CLI' and pre['source_commit']==SRC and not pre['gpu_used']
        and pre['real_first_step']==53 and pre['end_step']==7000 and pre['original_warmup']==200
        and pre['original_cosine_target']==35000 and pre['cpu_restore_sha256']==src['cpu_restore_sha256']
        and cp['optimizer_steps']==52 and cp['model_loaded'] and cp['optimizer_loaded'] and cp['rng_restored_cpu']
        and not cp['cuda_initialized'] and cp['checkpoint_sha256']=='77afd4047c9dce5322f5c7bb9b198ceb59e89d686bd8f2276d0dd7819cde15a3'
        and src['limits']==dict(gpu_seconds=4800,memory_bytes=8*G,swap_bytes=0,new_disk_bytes=3*G,target_optimizer_steps=7000)
        and src['window_beijing']==dict(start=1797663600.0,prefer=1797685200.0,stop=1797688800.0)
        and 'resume_argv' not in s['stages'][0] and 'protected_cpu_tail' not in s
        and s['complete_outcomes']==['BOUNDARY_HOLD'],'source no longer exact 80-minute same-step H2 owner scope')
    X=Q.parent/'fifo-isolation-live-proof-20261219a/proof'
    lab=doc(pin(X/'COMPLETE.json','da12a0278d5166e4cd598af040a23940c41e0a109fc328d5331ac1146ee9a131'))
    require_review=doc(pin(X/'independent-review.json','44cd74fcc8ab3d4ef9a478b813bd411376ccc5151193d5ce67d95d9a452fe4bd'))
    req(lab['outcome']=='REAL_NATIVE_QUEUE_SYSTEMD_LIFECYCLE_EXERCISE' and not lab['gpu']
        and lab['no_live_queue_write'] and lab['declared_tail_matrix']==sha(X/'real-declared-tail-matrix.json')
        and require_review['outcome']=='INDEPENDENT_ACTUAL_NATIVE_QUEUE_CPU_TAIL_PASS'
        and require_review['verified_lab_sha256']==sha(X/'COMPLETE.json'),
        'no independent true protected lifecycle before timed activation')
    with (Q/'control.lock').open('r+b') as k:
        fcntl.flock(k,fcntl.LOCK_EX|fcntl.LOCK_NB)
        h=spec_hold();n.validate(h);n.validate(s)
        if mode=='hold':
            q=doc(Q/'state.json');subject,hold=one(q,A),one(q,H);f=q.get('release_fence',{})
            req(subject['status'] in STOP and subject['release_proof']['safe'] is True and hold['status']=='running'
                and q[POLICY]['review']==REV and f.get('id')==H and f.get('token')==hold['run_token']==os.environ['MMD_QUEUE_RUN_TOKEN']
                and os.environ['MMD_PAUSE_FILE']==str(O/'hold/fifo/pause.request') and 'MMD_GPU_LOCK_FD' not in os.environ,
                'administrative hold requires actual prior release and native identity')
            (O/'hold/hold.json').touch(mode=0o600,exist_ok=False)
            n.write(O/'hold/hold.json',dict(outcome='COMPLETE',role='ADMIN_PAUSE_INSULATES_L_B_AUX',preceding=A,
              preceding_status=subject['status'],preceding_formal_terminal=subject.get('formal_terminal')))
            return
        if mode=='activate':
            now=dt.datetime.now(dt.timezone.utc)
            req(dt.datetime(2026,12,19,7,0,tzinfo=dt.timezone.utc)<=now<=dt.datetime(2026,12,19,7,10,tzinfo=dt.timezone.utc),
                'outside owner-authorized same-day 15:00 bounded H2 E10 departure')
        q=original(n)
        with (R/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as fd, (R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('r+b') as fx:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(fx,fcntl.LOCK_EX|fcntl.LOCK_NB)
            req(not run('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits') and
                int(run('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'))<=172,'driver non-idle')
            f=pin(R/'runs/ops/recovery-memory-v1-20261218a/admission.py','8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042')
            ins=importlib.util.spec_from_file_location('shared_host_exact',f)
            host=importlib.util.module_from_spec(ins);ins.loader.exec_module(host)
            obs=host.snapshot()
            req(host.plan(obs,memory_limit=8*G,minimum_memory=8*G,minimum_available=10*G,swap_limit=0,requested_swap=0),
                'actual original guard host admission plan not currently available')
            before=copy.deepcopy(q)
            for i,v in enumerate((s,h),29):
                q['tasks'].append(dict(spec=v,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=i,
                                       owner_h2x_e10_15h_isolated_approval=AUTH))
            q[POLICY]=dict(approval=AUTH,source=SRC,ready=SUB,review=REV,spec=SPEC)
            q['pause_policy']=dict(manual=False,system=None);n.sync_pause(q)
            req([v['spec']['id'] for v in n.logical_rows(q) if v['status'] not in STOP][:2]==[A,H] and
                n.eligible(q)[0]['spec']==s and q['tasks'][:198]==before['tasks'],'unsafe place or old row mutation')
            if mode=='activate':
                p=O/'hold/fifo';p.mkdir(mode=0o700,parents=True)
                with (p/'pause.request').open('x') as t:
                    t.write('Only H2-X E10 continuation authorized at 15:00; manually pause before any other job.\n')
                    t.flush();os.fsync(t.fileno())
                x=os.open(p,os.O_DIRECTORY)
                try:os.fsync(x)
                finally:os.close(x)
                n.write(O/'native-queue-before.json',before)
                n.write(Q/'state.json',q)
                req(doc(Q/'state.json')==q,'actual write did not read back')
            print(json.dumps(dict(mode=mode,subject=199,hold=200,label=A,authorization=AUTH,source=SRC,review=REV,host=obs)))
if __name__=='__main__':main(sys.argv[1])
