"""Generate the exact R2 source from R1. This command neither seals runtime approval nor starts work."""
import hashlib
import shutil
from pathlib import Path
import json,sys
from owner_epoch_integration import dispatch_wiring,wire_source

SOURCE='18361cff83bd1bb24ef1b528f1c2c2898aaab14f01564ede3555399acec71e2b'
PREFIX='astra-codino-l-e24-continue-20261218a-decoupled-r'
PREVIOUS='astra-codino-l-e24-continue-20261218a-order-r1'
BOUNDARY_AUTH='Sentinel_391a44af4cc081919e5c0918cad23e79'
PREP_AUTH='Sentinel_47898b6db79c8191aedd2854f9e226e9'
HERE=Path(__file__).resolve().parent

def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(src,dst,ordinal=2):
    assert type(ordinal) is int and 2<=ordinal<=999
    ID=PREFIX+str(ordinal)
    assert h(src/'release.json')==SOURCE
    record=json.loads((src/'release.json').read_bytes())
    assert record['id']==PREVIOUS and all(h(src/'code'/p)==s for p,s in record['files'].items())
    dst.mkdir()
    for p in record['files']:
        dest=dst/'code'/p;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/'code'/p,dest)
    for src_name in ('eval_policy.py','verify_full_milestone.py','owner_epoch_hold.py','owner_lctl.py'):
        shutil.copyfile(HERE/src_name,dst/'code'/src_name)
    q=dst/'code/dispatch.py';a=q.read_text().replace('import recovery as REC','import recovery as REC\nfrom eval_policy import ReleasedEvaluationError, dispatch_training_then_evals')
    a=a.replace(f"ID='{PREVIOUS}'",f"ID='{ID}'\nORDINAL={ordinal}\nPREVIOUS='{PREVIOUS}'\nPREVIOUS_SHA='{SOURCE}'\nBOUNDARY_AUTH='{BOUNDARY_AUTH}'\nPREP_AUTH='{PREP_AUTH}'")
    start=a.index("    assert a['recovery_auth']")
    stop=a.index("    assert a['scope']",start)
    a=a[:start]+'''    assert a['prepared_under']==PREP_AUTH and a['handoff_boundary_authorization']==BOUNDARY_AUTH
    assert a.get('owner_activation','').startswith('Sentinel_')
'''+a[stop:]
    old=a.index('def check_order(active):');end=a.index('def claim_cpu():',old)
    a=a[:old]+(HERE/'adoption.inc').read_text()+'\n\n'+a[end:]
    a=a.replace("a=identity_check(RUN/'release.json',expected); me=check_order(True)",
        "a=identity_check(RUN/'release.json',expected); me=check_continuation_order(read(QUEUE)); prior,retained=adoption(a)")
    a=a.replace("    train_s=elapsed_prior; cg_cpu=0.; stages=[]; milestones={}",
        """    prev=retained['previous_cumulative']
    elapsed_prior+=prev['charged_wall_s']
    train_s=prev['charged_train_and_publisher_gpu_lock_s']+max(0.,time.time()-me['started'])
    cg_cpu=prev['charged_cpu_s']+retained['independent_preparation_cpu_s']
    stages=[];milestones={}""")
    a=a.replace("not (RUN/'typed-retry-claimed.json').exists(),",
        "not any((p/'typed-retry-claimed.json').exists() for p in (RUN,prior)),")
    a=a.replace("        def ok(z):\n            p=read(block/'export/dual-bank-export.json')",
        """        failed=[]
        def verify_output(z):
            p=read(block/'export/dual-bank-export.json')""")
    a=a.replace("        t=phase(f'mmd-{ID}-e{e}-export.service',BUDGET['export_each_s'],argv,ok,mode='export')\n        if not t['completion_artifact_verified']:raise REC.Blocked('exact forward or paired bank seal missing')",
        """        def verify_no_throw(z):
            try:return verify_output(z)
            except Exception as exc:failed.append(repr(exc));return False
        t=phase(f'mmd-{ID}-e{e}-export.service',BUDGET['export_each_s'],argv,verify_no_throw,mode='export')
        if not t['completion_artifact_verified']:
            e0=stages[-1]
            if not REC.cleanup_ok(t) or e0['gpu_after'] is None or not t['accounting_complete']:
                raise REC.Blocked('evaluation cleanup/accounting unverified')
            raise ReleasedEvaluationError(e,dict(physically_released=True,accounting_complete=True,
                  invocation=t['invocation'],raw_exit=t['raw_exit_code'],gpu_after=e0['gpu_after'],
                  receipt_sha256=F.digest(RUN/(e0['unit'].removesuffix('.service')+'.receipt.json'))),
                  failed[-1] if failed else 'evaluating worker ended without authenticated complete candidates')""")
    start=a.index('    failure=None\n    try:\n        with old.shared.one_recovery_lease():')
    stop=a.index('    after=old.gpu_snapshot()',start)
    a=a[:start]+(HERE/'continuation_policy.inc').read_text()+a[stop:]
    a=a.replace("complete=failure is None and len(milestones)==3 and all('candidates' in x for x in milestones.values())",
        "complete=training_complete and failure is None and len(evals)==3")
    a=a.replace("outcome='GPU_EXTENSION_COMPLETE_LOCKED_SCORES_SEPARATE' if complete else 'EXTENSION_STOP',",
        """outcome=('TRAIN_COMPLETE_EVALUATIONS_SETTLED_SEPARATE' if complete else
                  'TRAIN_COMPLETE_EVALUATION_CHAIN_UNSAFE' if training_complete else 'EXTENSION_STOP'),
         training_complete_independent=training_complete,evaluations=evals,""")
    a=a.replace("    if cmd=='preflight':print(json.dumps(preflight(sha)));sys.exit(0)",
        """    if cmd=='preflight':
        a=identity_check(RUN/'release.json',sha)
        prior,seal=adoption(a)
        print(json.dumps(dict(outcome='BOUNDARY_HANDOFF_CPU_VERIFIED_NOT_GPU',old=PREVIOUS,epoch=seal['epoch'])))
        sys.exit(0)""")
    a=dispatch_wiring(a)
    wire_source(q)
    q.write_text(a)
    tail=dst/'code/score_tail.py'
    tail.write_text(tail.read_text().replace(PREVIOUS,ID))
    record.update(id=ID,ordinal=ordinal,epoch_control='mmd-owner-epoch-hold-v1',prepared_under=PREP_AUTH,handoff_boundary_authorization=BOUNDARY_AUTH,
        owner_activation='NOT_AUTHORIZED_TO_START',handoff_permit_sha256=None,
        files={str(p.relative_to(dst/'code')):h(p) for p in (dst/'code').rglob('*') if p.is_file()})
    (dst/'release.INCOMPLETE.json').write_text(json.dumps(record,indent=2)+'\n')
    print(dict(outcome='SOURCE_PREPARED_NOT_QUEUEABLE',code=h(q),pending='actual selected complete boundary, cumulative receipts and separate activation'))

if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 2)
