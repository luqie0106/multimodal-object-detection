"""Native FIFO scoped producer for one reviewed ECDet experiment then owner pause."""
import copy, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
R=Path.home()/'projects/mmd'
Q=R/'runs/ops/training-queue'
N=Q/'deploy-fault-isolation-20261219'
O=Q/'ecdet-x-context-only-20261219a'
T=R/'runs/research/ecdet-x-context-paired-20261219a'
L=R/'runs/research/astra-swinl-e6-h600-precision-20261219a-r1'
A=T.name
H='ecdet-x-context-only-post-gpu-manual-hold-20261219a'
AUTH='Sentinel_e7a7762dcd6c8191807674b0af9cf0a5'
POLICY='owner_ecdet_x_single_paired_only_after_l_precision'
SUB='19a9c538a7cda0449a8f646596b5cb84e9f0b4b8d7e815e39ee36bb2cb0c5e27'
SPEC='eaada431165ed35fd2b078363fe13ec23a7d6f09a00bdc0cb1de719a565faf80'
REV='1b48ef073988fecf8d352906aaf94b1976543c47204786a6b681e0096026b869'
SRC='bf44fe02fb1f2dc05cf0354c46fe357ec6764238'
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
    q=doc(Q/'state.json')
    req(len(q['tasks'])==192 and q['paused'] and q['pause_policy']==dict(manual=True,system=None) and
        not q.get('release_fence') and not any(z['status']=='running' for z in q['tasks']) and policy_absent(q),
        'prior manual pause and exact number of rows required')
    old=q['tasks'][-1]
    req(old['spec']['id']=='swinl-e6-precision-admin-manual-hold-20261219a-r1' and
        old['status']=='done' and old['task_outcome']=='COMPLETED' and old['release_proof']['safe'] is True and
        old['formal_terminal']['sha256']=='d8471b2a78bd3a3376bc69c6768cadd350033321d9e7268c05321325b5f74495' and
        sha(Path(old['formal_terminal']['path']))==old['formal_terminal']['sha256'],
        'not prior exact true owner hold')
    req(one(q,OLD_L)['task_outcome']=='INTERRUPTED_BY_PAUSE' and
        one(q,'astra-codetr-b50-e20-rolling-20261219a')['status']=='queued','older longtrain not protected')
    v=one(q,L.name)
    req(v['status']=='done' and v['task_outcome']=='COMPLETED' and v['release_proof']['safe'] is True and
        sha(L/'complete.json')==v['formal_terminal']['sha256'],'L GPU not truly sealed')
    t=doc(pin(L/'score-terminal.json','e37ca1f92493bf1052fcc856d7874d452b2863ce283645766b42a5a4a4fb31c4'))
    req(t['exit_code']==0 and t['outcome']=='COMPLETE' and t['gpu']==0 and
        sha(L/'score-result.json')==t['score_sha'] and
        drained('mmd-astra-swinl-e6-h600-precision-20261219a-r1-score.service'),
        'told L CPU terminal did not prove release')
    req(not any(z['spec']['id'] in (A,H) for z in q['tasks']) and
        not (T/'fifo').exists() and not (T/'gpu-terminal.json').exists(),
        'cannot duplicate existing expert artifacts')
    return q
def policy_absent(q):
    return POLICY not in q
def main(mode):
    req(mode in ('preview','activate','hold'),'scope')
    for name,h in PINS.items(): pin(N/name,h)
    sys.path.insert(0,str(N));import queue as n
    req(Path(n.__file__)==N/'queue.py' and Path(__file__).resolve()==O/'enroll.py','not isolated real native queue')
    src=doc(pin(T/'ready.json',SUB));a=doc(pin(T/'independent-review.json',REV));s=doc(pin(T/'fifo-spec.json',SPEC))
    req(a['outcome']=='INDEPENDENT_PASS_ECDET_PAIRED_NATIVE_PRECHECK' and a['preflight_only'] is True and
        (src['source'],a['source'],a['ready_sha256'],a['fifo_spec_sha256'])==(SRC,SRC,SUB,SPEC)
        and s['authorization']==AUTH and s['id']==A and s['gpu'] is True and len(s['stages'])==1,
        'not exact owner and independent-science identity')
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
            n.write(O/'hold/hold.json',dict(outcome='COMPLETE',role='ADMIN_PAUSE_INSULATES_L_B_H2',preceding=A,
              preceding_status=subject['status'],preceding_formal_terminal=subject.get('formal_terminal')))
            return
        q=original(n)
        with (R/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('r+b') as fd, (R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('r+b') as fx:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(fx,fcntl.LOCK_EX|fcntl.LOCK_NB)
            req(not run('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits') and
                int(run('nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'))<=172,'driver non-idle')
            f=pin(R/'runs/ops/recovery-memory-v1-20261218a/admission.py','8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042')
            ins=importlib.util.spec_from_file_location('shared_host_exact',f)
            host=importlib.util.module_from_spec(ins);ins.loader.exec_module(host)
            obs=host.snapshot()
            req(host.plan(obs,memory_limit=9*G,minimum_memory=9*G,minimum_available=10*G,swap_limit=0,requested_swap=0),
                'actual original guard host admission plan not currently available')
            before=copy.deepcopy(q)
            for i,v in enumerate((s,h),23):
                q['tasks'].append(dict(spec=v,status='queued',stage=0,added=time.time(),logical_slot=168,attempt_ordinal=i,
                                       owner_ecdet_isolated_approval=AUTH))
            q[POLICY]=dict(approval=AUTH,source=SRC,ready=SUB,review=REV,spec=SPEC)
            q['pause_policy']=dict(manual=False,system=None);n.sync_pause(q)
            req([v['spec']['id'] for v in n.logical_rows(q) if v['status'] not in STOP][:2]==[A,H] and
                n.eligible(q)[0]['spec']==s and q['tasks'][:192]==before['tasks'],'unsafe place or old row mutation')
            if mode=='activate':
                p=O/'hold/fifo';p.mkdir(mode=0o700,parents=True)
                with (p/'pause.request').open('x') as t:
                    t.write('Only expert pair authorized; manually pause before any other job.\n')
                    t.flush();os.fsync(t.fileno())
                x=os.open(p,os.O_DIRECTORY)
                try:os.fsync(x)
                finally:os.close(x)
                n.write(O/'native-queue-before.json',before)
                n.write(Q/'state.json',q)
                req(doc(Q/'state.json')==q,'actual write did not read back')
            print(json.dumps(dict(mode=mode,subject=193,hold=194,label=A,authorization=AUTH,source=SRC,review=REV,host=obs)))
if __name__=='__main__':main(sys.argv[1])
