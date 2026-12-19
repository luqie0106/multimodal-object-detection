"""Narrow build-time wiring for the dormant L bundle (never a live patch)."""
from pathlib import Path

def replace_once(s,a,b):
    if s.count(a)!=1:raise ValueError('unexpected pinned source pattern: '+a[:150])
    return s.replace(a,b,1)

def patch_entry(p):
    s=p.read_text()
    s=replace_once(s,'RESTORE_HOOK=None','RESTORE_HOOK=None\nEPOCH_END_HOOK=None')
    s=replace_once(s,"    fit.save(args.out/'segment-terminal.json',dict(status='SEGMENT_TRAIN_COMPLETE',",'''
        # The already-saved epoch is the last possible mutation on a valid
        # hold. In particular, no next order, iterator or optimizer step.
        if EPOCH_END_HOOK is not None and EPOCH_END_HOOK(epoch,step):
            return 'OWNER_EPOCH_HOLD'
    fit.save(args.out/'segment-terminal.json',dict(status='SEGMENT_TRAIN_COMPLETE',''')
    s=replace_once(s,"        raise PermissionError('first extension must use the actual e6 file')","""
        if not (SEGS[args.segment][0]>7 and
                a.get('controlled_boundary_resume_sha256')==args.resume_sha256):
            raise PermissionError('first extension must use e6 or an explicitly authorized sealed epoch')""")
    p.write_text(s)

def patch_worker(p):
    s=p.read_text()
    s=replace_once(s,'from memory_evidence import snapshot','from memory_evidence import snapshot\nimport owner_epoch_hold as HOLD')
    s=replace_once(s,"    wk={'completed':(epoch_start-1)*700}","    wk={'completed':(ctx['begin']-1)*700,'seal':None}")
    s=replace_once(s,'        R.fsync_parent(marker.parent)\n    F.atomic_torch_save=save',
       '''        R.fsync_parent(marker.parent)
        wk['seal']=marker
    F.atomic_torch_save=save
    hold=None
    hold_input=ctx['owner_epoch_hold']
    def epoch_end(e,u):
        nonlocal hold
        assert wk['completed']==u==e*700 and wk['seal'] is not None
        path=Path(hold_input['request_path'])
        assert path.name=='owner-epoch-hold.json' and path.parent==D.parent
        try:
            cmd=HOLD.decision(path,task_id=hold_input['task_id'],recipe_sha256=identity.recipe_sha256,
                  run_token=hold_input['run_token'],source_epoch=hold_input['launch_source_epoch'],completed_epoch=e)
        except (OSError,ValueError) as error:
            denied=out/'owner-hold-request-rejected.json'
            if not denied.exists():
                R.publish(denied,dict(outcome='OWNER_HOLD_REQUEST_INVALID_OR_LATE_NO_CONTROL',
                      epoch=e,absolute_update=u,error=repr(error)))
            return False
        if cmd is None:return False
        hold=HOLD.seal_worker_hold(command=cmd,marker=wk['seal'],fit_path=out,epoch=e,claim=claim,
                identity=identity,invocation=inv,inspect=lambda f:inspect_checkpoint(f,ctx,torch),rec=R)
        R.publish(out/'owner-hold-authenticated.json',hold)
        return True
    C.EPOCH_END_HOOK=epoch_end''')
    s=replace_once(s,'        C.main(argparse.Namespace(','        disposition=C.main(argparse.Namespace(')
    s=replace_once(s,"        term=R.read(out/'segment-terminal.json')",'''        if disposition=='OWNER_EPOCH_HOLD':
            assert hold is not None
            return
        assert hold is None
        term=R.read(out/'segment-terminal.json')''')
    p.write_text(s)

def patch_recovery(p):
    s=p.read_text()
    s=replace_once(s,'def classify(identity,claim,terminal,failure,done):','import owner_epoch_hold as HOLD\n\ndef classify(identity,claim,terminal,failure,done):')
    s=replace_once(s,"    if raw==0:\n        if (result=='success' and binding(done,'mmd-worker-complete-v1')",
       """    if raw==0:
        if (result=='success' and HOLD.bind_child_hold(done,claim=claim,identity=identity,invocation=inv)
                and terminal.get('completion_artifact_verified') is True):
            return HOLD.OUTCOME
        if (result=='success' and binding(done,'mmd-worker-complete-v1')""")
    s=replace_once(s,"0 if outcome=='COMPLETE' else complete_exit",
                   "0 if outcome in ('COMPLETE',HOLD.OUTCOME) else complete_exit")
    s=replace_once(s,"                if kind=='COMPLETE':return close(kind,raw)",
                   "                if kind in ('COMPLETE',HOLD.OUTCOME):return close(kind,raw)")
    p.write_text(s)

def dispatch_wiring(s):
    s=replace_once(s,'import recovery as REC','import recovery as REC\nimport owner_epoch_hold as HOLD\nfrom owner_lctl import running_initial')
    s=replace_once(s,"                            release_sha256=expected,e6_sha256=E6SHA))",
       "                            release_sha256=expected,e6_sha256=E6SHA))\n    running_initial(a,RUN,expected,me['run_token'],REC.publish)")
    s=replace_once(s,"        begin,end=CT.SEGS[seg]; block=RUN/f'epoch-{end:02d}'; block.mkdir(mode=0o700)",
       """        lo,end=CT.SEGS[seg]; begin=max(lo,retained['epoch']+1)
        assert begin<=end
        block=RUN/f'epoch-{end:02d}'; block.mkdir(mode=0o700)""")
    s=replace_once(s,"                s=retry['witness']['cursor']['update']",'''                s=retry['witness']['cursor']['update']
                if HOLD.reached_before_typed_retry(RUN/'owner-epoch-hold.json',task_id=ID,
                     recipe_sha256=expected,run_token=me['run_token'],source_epoch=retained['epoch'],
                     selected_epoch=s//700):
                    raise REC.Blocked('owner goal is already sealed; no automatic restart into the next epoch')''')
    s=replace_once(s,"                    typed_retry_checkpoint_sha256=sh if retry else None))",
       """                    controlled_boundary_resume_sha256=sh if begin>lo and not retry else None,
                    typed_retry_checkpoint_sha256=sh if retry else None))""")
    s=replace_once(s,"                     rolling=str(rolling),failure=str(bad)))",
       """                     rolling=str(rolling),failure=str(bad),
                     owner_epoch_hold=dict(request_path=str(RUN/'owner-epoch-hold.json'),task_id=ID,
                         launch_source_epoch=retained['epoch'],run_token=me['run_token'])))""")
    s=replace_once(s,"            def finish(z):\n                sd=read(out/'segment-terminal.json')",
       """            def finish(z):
                given=out/'owner-hold-authenticated.json'
                if given.is_file():
                    a=read(given)
                    assert HOLD.bind_child_hold(a,claim=claim,identity=ident,invocation=z['InvocationID'])
                    active=HOLD.decision(RUN/'owner-epoch-hold.json',task_id=ID,recipe_sha256=expected,
                       run_token=me['run_token'],source_epoch=retained['epoch'],completed_epoch=a['epoch'])
                    assert active is not None and active==(a['request'],a['request_sha256'])
                    assert start_epoch<=a['epoch']<=end
                    ck=out/f"epoch-{a['epoch']:02d}-compact.ckpt"
                    mk=rolling/f"update-{a['absolute_update']:012d}.seal.json"
                    seal=read(mk)
                    assert str(ck)==a['checkpoint'] and ck.stat().st_size==a['checkpoint_bytes']
                    assert os.path.samefile(ck,rolling/seal['payload']) and a['witness']==seal['witness']
                    assert a['compact_sha256']==seal['sha256']==F.digest(ck)
                    return True
                sd=read(out/'segment-terminal.json')""")
    s=replace_once(s,"not any((p/'typed-retry-claimed.json').exists() for p in (RUN,prior)),",
                         "not retained['prior_typed_retry_claimed'] and not (RUN/'typed-retry-claimed.json').exists(),")
    s=replace_once(s,"           read_complete=lambda cl:safeget(per_attempt[cl['attempt']][0]/'complete-authenticated.json'),",
       """           read_complete=lambda cl:(safeget(per_attempt[cl['attempt']][0]/'owner-hold-authenticated.json')
                                    or safeget(per_attempt[cl['attempt']][0]/'complete-authenticated.json')),""")
    s=replace_once(s,"        if summary['outcome']!='COMPLETE':raise REC.Blocked(f'{seg} typed supervisor: {summary}')\n        successful=",
       """        if summary['outcome']==HOLD.OUTCOME:
            successful=per_attempt[max(per_attempt)][0]
            receipt=read(successful/'owner-hold-authenticated.json')
            assert summary['raw_exit_code']==summary['exit_code']==0 and receipt['no_next_update'] is True
            # No return into the next continuation loop, no H600 after hold.
            raise HOLD.CompletedHold(receipt)
        if summary['outcome']!='COMPLETE':
            if per_attempt:
                i=max(per_attempt);out=per_attempt[i][0]
                results=block/f'attempt-{i}.child.json'
                if out.is_dir() and stages and cpu_time()<BUDGET['cpu_s']-30 and remaining_wall()>20:
                    observed=(read(results) if results.is_file() else stages[-1]['actual_exit']) or {}
                    assert observed.get('unit')==stages[-1]['unit'] or not observed
                    if (REC.cleanup_ok(observed) and observed['accounting_complete'] is True
                        and stages[-1]['gpu_after'] is not None):
                        try:
                            if begin==7 and source_sha==E6SHA and not any(rolling.glob('update-*.seal.json')):
                                # The genuine E6 format predates the native extension schema.
                                from verify_e6_source import pinned_read
                                d,proof,size=pinned_read(source,E6SHA)
                                v=CT.legacy_validate(d,F.config(),CT.proposed())
                                assert v['update_completed']==4200 and proof==E6SHA
                                recovered=dict(disposition='VERIFIED_LAST_COMPLETE_NOT_RESTARTED',epoch=6,
                                    absolute_update=4200,checkpoint=str(source.resolve(strict=True)),
                                    compact_sha256=E6SHA,checkpoint_bytes=source.stat().st_size,
                                    witness=v,no_next_update_claim=False,no_auto_resume=True)
                            else:
                                recovered=HOLD.recoverable_epoch(base=(begin-1)*700,epoch=out,source=source,
                                    source_sha=source_sha,checkpoint_directory=rolling,identity=ident,
                                    inspect=lambda f:inspect_latest(f,outer),rec=REC)
                            remember_recoverable(recovered)
                        except Exception as error:
                            REC.publish(block/'ordinary-recovery-readback-stop.json',
                                        dict(error=repr(error),no_automatic_restart=True))
            raise REC.Blocked(f'{seg} typed supervisor: {summary}')
        successful=""")
    s=replace_once(s,"    stopfile=Path(os.environ['MMD_PAUSE_FILE'])",'''    last_complete_for_owner_recovery=None
    def remember_recoverable(x):
        nonlocal last_complete_for_owner_recovery
        if last_complete_for_owner_recovery is None or x['epoch']>last_complete_for_owner_recovery['epoch']:
            last_complete_for_owner_recovery=x
    stopfile=Path(os.environ['MMD_PAUSE_FILE'])''')
    s=replace_once(s,"        digest=proof['boundary_state_sha256']\n        (block/'train').symlink_to(successful)",
      """        digest=proof['boundary_state_sha256']
        verified=read(rolling/f'update-{end*700:012d}.seal.json')
        assert verified['sha256']==digest and verified['witness']['cursor']['update']==end*700
        remember_recoverable(dict(disposition='VERIFIED_LAST_COMPLETE_NOT_RESTARTED',epoch=end,
                absolute_update=end*700,checkpoint=str(path),compact_sha256=digest,
                checkpoint_bytes=verified['bytes'],witness=verified['witness'],
                no_next_update_claim=False,no_auto_resume=True))
        (block/'train').symlink_to(successful)""")
    s=replace_once(s,"    if safe and any('candidates' in x for x in milestones.values()):",
                          "    if safe and owner_boundary is None and any('candidates' in x for x in milestones.values()):")
    s=replace_once(s,"    report=dict(outcome=('TRAIN_COMPLETE_EVALUATIONS_SETTLED_SEPARATE' if complete else",
                          "    report=dict(outcome=(HOLD.OUTCOME if owner_boundary is not None else\n                  'TRAIN_COMPLETE_EVALUATIONS_SETTLED_SEPARATE' if complete else")
    s=replace_once(s,'         training_complete_independent=training_complete,evaluations=evals,',
       '''         training_complete_independent=training_complete,evaluations=evals,owner_boundary=owner_boundary,
         retained_milestones=retained_milestones,last_complete_for_owner_recovery=last_complete_for_owner_recovery,
         typed_retry_claimed_ever=retained['prior_typed_retry_claimed'] or (RUN/'typed-retry-claimed.json').exists(),''')
    s=replace_once(s,"    return 0 if safe and complete else 77","    return 0 if safe and (complete or owner_boundary is not None) else 77")
    return s

def wire_source(q):
    dst=q.parent
    for f,patch in ((dst/'base/continue_entry.py',patch_entry),(dst/'worker.py',patch_worker),
                    (dst/'recovery.py',patch_recovery)):
        patch(f)
