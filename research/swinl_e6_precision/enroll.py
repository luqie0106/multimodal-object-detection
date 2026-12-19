"""One guarded native FIFO transaction; never resume unrelated queued tasks."""
from common import *
import argparse,copy,fcntl,subprocess
from dispatch import gpu

NATIVECTL=Q/'deploy-fault-isolation-20261219'
OPEN=Q/'e7-finish-approved-batch-20261219a'
LAST_HOLD='swinl-e6-precision-admin-manual-hold-20261219a'
L='astra-codino-l-e24-continue-20261218a-order-r1'
B='astra-codetr-b50-e20-rolling-20261219a'
STOPS={'failed','done','blocked','cancelled','skipped','interrupted'}
OP='owner_swinl_e6_precision_single_gpu_import_resume_v1'
HOLD='swinl-e6-precision-admin-manual-hold-20261219a-r1'
NATIVE_RELEASE_PY='d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799'

def one(q,ident):
    k=[x for x in q['tasks'] if x['spec']['id']==ident]
    req(len(k)==1,'native queue identity is not unique '+ident)
    return k[0]

def holdspec(tag,reviewtag):
    h=OUT/'hold'
    return dict(id=HOLD,directory=str(h/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,authorization=RECOVERY_AUTH,
        terminal_receipt=str(h/'hold.json'),stages=[dict(name='administrative_hold_only',
          argv=['/usr/bin/python3','-Bu',str(D/'enroll.py'),'hold',tag,reviewtag])],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))

def run(mode,tag,reviewtag):
    r=ready(tag)
    audit=rd(ck(OUT/'independent-review.json',reviewtag))
    approval=recovery_owner()
    cold=rd(ck(OUT/'actual-cli-no-cuda-import.json',audit['import_preflight_sha256']))
    req(cold['outcome']=='ACTUAL_L_E6_GPU_CLI_IMPORT_CLOSURE_VERIFIED_CUDA_HIDDEN'
       and cold['source']==r['source'] and cold['cuda_initialized'] is False and cold['model_forward'] is False,
       'real cold native CLI import proof missing')
    req(audit['outcome']=='INDEPENDENT_PASS_L_E6_IMPORT_R1_ADMISSION'
       and audit['ready_sha256']==tag and audit['source']==r['source']
       and audit['fifo_spec_sha256']==sha(OUT/'fifo-spec.json'),'exact independent source review missing')
    with (Q/'control.lock').open('r+b') as k:
        fcntl.flock(k,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=rd(QUEUE)
        old_release(q)
        if mode=='hold':
            s,h=one(q,RUN_ID),one(q,HOLD)
            req(s['status'] in STOPS and s['release_proof']['safe'] and h['status']=='running'
                and q[OP]['ready_sha256']==tag and q[OP]['review_sha256']==reviewtag
                and os.environ['MMD_PAUSE_FILE']==str(OUT/'hold/fifo/pause.request')
                and os.environ.get('MMD_GPU_LOCK_FD') is None,'no real separate admin hold authority')
            publish(OUT/'hold/hold.json',dict(outcome='COMPLETE',role='NATIVE_ADMIN_ONLY_FOR_L_E6',
                 preceding=s['status'],preceding_terminal=s['formal_terminal']['sha256'],owner=approval,gpu=False))
            return
        req(len(q['tasks'])==190 and q['paused'] and q['pause_policy']==dict(manual=True,system=None)
           and not q.get('release_fence') and not any(x['status']=='running' for x in q['tasks'])
           and not [x for x in q['tasks'] if x['spec']['id'] in (RUN_ID,HOLD)]
           and one(q,L)['task_outcome']=='INTERRUPTED_BY_PAUSE' and one(q,B)['status']=='queued'
           and one(q,LAST_HOLD)['status']=='done' and one(q,LAST_HOLD)['release_proof']['safe'],
           'prior native order or isolation differs; do not modify owner queue')
        with LEASE.open('r+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            a=gpu();req(not a['apps'] and max(a['used'])<=172,'GPU is not actually idle')
            # Use the original, already-deployed native validator/writer/order. Freeze
            # its exact source with independent review instead of adding a worker.
            for k0,v in audit['native_queue_files'].items():ck(NATIVECTL/k0,v)
            req(audit['native_queue_files']['release.py']==NATIVE_RELEASE_PY,'unexpected release code')
            sys.path.insert(0,str(NATIVECTL))
            import queue as n
            req(Path(n.__file__)==(NATIVECTL/'queue.py'),'unexpected worker source')
            spec=rd(OUT/'fifo-spec.json');h=holdspec(tag,reviewtag);n.validate(spec);n.validate(h)
            host=module(HOST,'same_debug_host')
            observed=host.snapshot()
            req(host.plan(observed,memory_limit=RAM,minimum_memory=RAM,minimum_available=10*G,swap_limit=0,requested_swap=0)
              and not resources(cg())['swap_now'],'original target host reservation has not safely settled')
            before=copy.deepcopy(q)
            for nr,s in enumerate((spec,h),21):
                q['tasks'].append(dict(spec=s,status='queued',stage=0,added=time.time(),logical_slot=168,
                                        attempt_ordinal=nr,owner_e6_precision_resume=approval))
            q[OP]=dict(ready_sha256=tag,review_sha256=reviewtag,owner=approval)
            q['pause_policy']=dict(manual=False,system=None);n.sync_pause(q)
            req([z['spec']['id'] for z in n.logical_rows(q) if z['status'] not in STOPS][:2]==[RUN_ID,HOLD]
              and n.eligible(q)[0]['spec']==spec,'only this admitted GPU stage + manual barrier can open')
            if mode=='preview':
                print(json.dumps(dict(outcome='NATIVE_READONLY_NEXT_SINGLE_GPU_THEN_MANUAL_HOLD',host=observed,
                                      task=191,hold=192,old_longtrain_untouched=True)))
                return
            p=OUT/'hold/fifo';p.mkdir(mode=0o700,parents=True)
            with (p/'pause.request').open('x') as f:
                f.write('Owner-approved singular L E6 H600 task ended; continue manual hold\n');f.flush();os.fsync(f.fileno())
            fd=os.open(p,os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
            publish(OUT/'native-queue-before.json',before)
            n.write(QUEUE,q)
            req(rd(QUEUE)==q,'native registration did not read back exact')
            print(json.dumps(dict(outcome='NATIVE_TASK_191_WITH_MANUAL_HOLD_192',scope=RUN_ID,
                                  source=audit['source'],reviewed=reviewtag)))
if __name__=='__main__':
    m,k,h=sys.argv[1:]
    req(m in ('preview','activate','hold'),'exact bounded operation')
    run(m,k,h)
