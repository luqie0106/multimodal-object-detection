"""Derive a dormant R4+ continuity bundle from the independently sealed R3 source."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from owner_epoch_integration import replace_once

R3='a8b0f93427eb6bf1465f72dec278eff8efd2875684fa49aed2b401086e95e0a6'
HERE=Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def patch(s):
    s=replace_once(s,'import owner_epoch_hold as HOLD',
                   'import owner_epoch_hold as HOLD\nimport milestone_provenance as MP')
    s=replace_once(s,'    def export_epoch(e,block,path,digest):',"""    def export_epoch(e,block,path,digest,train_proof,pin):
""".rstrip())
    s=replace_once(s,"            started_unix=wall0,train_proof=F.digest(block/'train/segment-terminal.json'),",
        """            started_unix=wall0,train_proof=train_proof['proof_sha256'],train_provenance_sha256=pin,
            train_proof_kind=train_proof['kind'],""")
    # The child has already established cleanup/accounting before final metadata IO.
    x="""        p=read(block/'export/dual-bank-export.json')
        REC.publish(block/'gpu-complete.json',dict(outcome='GPU_COMPLETE',safe_gpu_handoff=True,
            started_unix=wall0,train_proof=train_proof['proof_sha256'],train_provenance_sha256=pin,
            train_proof_kind=train_proof['kind'],
            export_proof=F.digest(block/'export/dual-bank-export.json'),native_sha256=p['native_top100_sha256'],
            raw_sha256=p['raw_top300_sha256'],epoch=e))
        return p"""
    s=replace_once(s,x,"""        try:
            p=read(block/'export/dual-bank-export.json')
            REC.publish(block/'gpu-complete.json',dict(outcome='GPU_COMPLETE',safe_gpu_handoff=True,
                started_unix=wall0,train_proof=train_proof['proof_sha256'],train_provenance_sha256=pin,
                train_proof_kind=train_proof['kind'],
                export_proof=F.digest(block/'export/dual-bank-export.json'),native_sha256=p['native_top100_sha256'],
                raw_sha256=p['raw_top300_sha256'],epoch=e))
        except (OSError,ValueError,KeyError) as err:
            raise ReleasedEvaluationError(e,dict(physically_released=True,accounting_complete=True,
                invocation=t['invocation'],raw_exit=t['raw_exit_code'],gpu_after=stages[-1]['gpu_after'],
                candidates_already_sealed=True,mode='AFTER_EXPORT_NATIVE_RELEASE'),repr(err)) from err
        return p""")
    a=s.index('    def read_existing_epoch(e):')
    b=s.index('    def verify_full(',a)
    s=s[:a]+"""    def read_checkpoint(path,expected_sha,identity):
        ident=REC.Identity(**identity)
        opened=REC.pinned_bytes(path,lambda f:inspect_latest(f,dict(identity=identity,parent_e6_sha256=E6SHA)),ident)
        assert opened['sha256']==expected_sha
        return opened['witness']

    def read_existing_epoch(e):
        old_block=archived_epoch(e)
        path,d,receipt,provenance=MP.resolve_existing_epoch(work=RUN.parent,block=old_block,epoch=e,
            checked=retained['checked_history'].get(str(e)),adopted=retained,prior=prior,
            digest=F.digest,read=read,open_checkpoint=read_checkpoint,parent_e6=E6SHA)
        block=RUN/f'epoch-{e:02d}';block.mkdir(mode=0o700)
        # This symlink is a convenience in the NEW run only. Native origin and authenticated
        # producer disposition drive proof selection; never create/edit any old train entry.
        (block/'train').symlink_to(path.parent)
        REC.publish(block/'training-provenance.json',provenance)
        return block,path,d,receipt,provenance

    def record_new_provenance(e,block,cp,d):
        _,_,_,proof=MP.authenticate(work=RUN.parent,block=block,epoch=e,path=cp,digest=F.digest,read=read,
             open_checkpoint=read_checkpoint,parent_e6=E6SHA,expected_sha=d)
        REC.publish(block/'training-provenance.json',proof)
        return proof

""" +s[b:]
    s=replace_once(s,"    failure=None;trainings={};evals={};training_complete=False;owner_boundary=None",
        """    failure=None;trainings={};evals={};provenances={};unverified_prior={};training_complete=False;owner_boundary=None""")
    s=replace_once(s,"""                block,path,d,train_receipt=read_existing_epoch(e)
                milestones[e]={'training':train_receipt,'published':publish_and_verify(e,block,path,d)}
                trainings[e]=(block,path,d)""",
        """                try:block,path,d,train_receipt,proof=read_existing_epoch(e)
                except (OSError,ValueError,KeyError,AssertionError,REC.Blocked) as err:
                    # No CPU/GPU child was started in this lookup; the actual fitted
                    # cold source has ALREADY been reopened and authority checked.
                    now=old.gpu_snapshot()
                    if not old.healthy_again(idle,now):raise REC.Blocked('unknown release during inherited milestone lookup') from err
                    if e==retained['epoch']:raise  # Do not allow mismatch on the actual adopted cold source.
                    unverified_prior[e]=dict(outcome='INHERITED_EVAL_PROVENANCE_REJECTED_NO_INFERENCE',epoch=e,
                          reason=repr(err),physically_released=True,no_gpu_process_started=True)
                    evals[e]=unverified_prior[e]
                    continue
                milestones[e]={'training':train_receipt,'published':publish_and_verify(e,block,path,d)}
                trainings[e]=(block,path,d);provenances[e]=proof""")
    s=replace_once(s,"                        milestones[e]={'training':x}\n                        try:milestones[e]['published']=publish_and_verify(e,b,cp,d)",
        """                        milestones[e]={'training':x}
                        try:
                            provenances[e]=record_new_provenance(e,b,cp,d)
                            milestones[e]['published']=publish_and_verify(e,b,cp,d)""")
    s=replace_once(s,"                trainings[end]=(block,source,digest)\n                milestones[end]['published']",
        """                trainings[end]=(block,source,digest)
                provenances[end]=record_new_provenance(end,block,source,digest)
                milestones[end]['published']""")
    s=replace_once(s,"""                training_complete=set(artifacts)=={10,20,24}
                assert training_complete
                REC.publish(RUN/'training-complete.json',dict(outcome='E24_COMPLETE_REMAINING_EVALS_SEPARATE',
                    milestones={str(e):F.digest(b/'independent-weights-verification.json') for e,(b,_,_) in artifacts.items()}))""",
        """                # E24 can have run and sealed even if an older, non-adopted diagnostic
                # milestone is unusable. Report coverage, do not claim an unverified epoch.
                training_complete=24 in artifacts and set(artifacts)|set(unverified_prior)=={10,20,24}
                assert training_complete
                REC.publish(RUN/'training-complete.json',dict(outcome='E24_COMPLETE_REMAINING_EVALS_SEPARATE',
                    milestones={str(e):F.digest(b/'independent-weights-verification.json') for e,(b,_,_) in artifacts.items()},
                    older_milestones_unverified=unverified_prior))""")
    s=replace_once(s,"""                inherited=old_eval(e,block,d)
                if inherited is not None:v=inherited""",
        """                try:
                    proof=provenances[e]
                    pr=block/'training-provenance.json';pin=F.digest(pr)
                    if read(pr)!=proof:raise MP.BadProvenance('changed locally sealed training record')
                    MP.verified_capsule(proof,work=RUN.parent,block=Path(proof['origin_block']),epoch=e,
                         checkpoint=path,compact_sha=d,digest=F.digest,read=read)
                    inherited=old_eval(e,block,d)
                except (OSError,ValueError,KeyError,AssertionError,REC.Blocked) as err:
                    current=old.gpu_snapshot()
                    if not old.healthy_again(idle,current):
                        raise REC.Blocked('evaluation lineage/physical release unverified') from err
                    raise ReleasedEvaluationError(e,dict(physically_released=True,accounting_complete=True,
                        mode='BEFORE_ANY_EVALUATION_PROCESS',gpu_after=current),repr(err)) from err
                if inherited is not None:v=inherited""")
    s=replace_once(s,"                    v=export_epoch(e,block,path,d)","                    v=export_epoch(e,block,path,d,proof,pin)")
    s=replace_once(s,"                REC.publish(trainings[e][0]/'evaluation-failed-released.json',v)",
        """                try:REC.publish(trainings[e][0]/'evaluation-failed-released.json',v)
                except OSError as err:v['recorded_only_in_outer_receipt']=repr(err)""")
    s=replace_once(s,"""        ev=b if (b/'gpu-complete.json').is_file() else archived_eval(e)
        if any((ev/k).exists() for k in ('gpu-complete.json','export-permit.json','export')):
            link=dict(block=str(ev),gpu_complete_sha256=F.digest(ev/'gpu-complete.json') if (ev/'gpu-complete.json').is_file() else None)
        else:link=None""",
        """        try:link=MP.retained_export_origin(b,lambda:archived_eval(e),F.digest)
        except (OSError,ValueError,KeyError,AssertionError) as err:
            # This outer accounting/report still must exist if old metadata is bad.
            link=None
            if e in evals:evals[e]['unresolved_origin_in_outer_report']=repr(err)""")
    s=replace_once(s,"                           handoff_sha256=F.digest(f) if f.is_file() else None,evaluation_origin=link)",
        """                           handoff_sha256=F.digest(f) if f.is_file() else None,evaluation_origin=link,
                           provenance=provenances.get(e))""")
    s=replace_once(s,"         training_complete_independent=training_complete,evaluations=evals,owner_boundary=owner_boundary,",
        """         training_complete_independent=training_complete,evaluations=evals,owner_boundary=owner_boundary,
         older_milestones_unverified=unverified_prior,""")
    return s

def build(src,dst,ordinal):
    assert type(ordinal) is int and 4<=ordinal<=999
    assert digest(src/'release.INCOMPLETE.json')==R3
    m=json.loads((src/'release.INCOMPLETE.json').read_bytes())
    assert m['ordinal']==3 and m['owner_activation']=='NOT_AUTHORIZED_TO_START'
    assert m['handoff_permit_sha256'] is None and not (src/'release.json').exists()
    assert all(digest(src/'code'/n)==h for n,h in m['files'].items())
    old_id=m['id'];new_id=old_id.removesuffix('3')+str(ordinal)
    assert dst.name==new_id and not dst.exists()
    dst.mkdir(mode=0o700)
    for n in m['files']:
        d=dst/'code'/n;d.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/'code'/n,d)
    shutil.copyfile(HERE/'milestone_provenance.py',dst/'code/milestone_provenance.py')
    p=dst/'code/dispatch.py';p.write_text(patch(p.read_text()).replace(old_id,new_id).replace('ORDINAL=3',f'ORDINAL={ordinal}'))
    t=dst/'code/score_tail.py';t.write_text(t.read_text().replace(old_id,new_id))
    for f in (dst/'code').rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
    m.update(id=new_id,ordinal=ordinal,base_implementation_git_sha=m.pop('fixed_implementation_git_sha'),
             provenance_code='swinl-milestone-provenance-v1',parent_dormant_release_sha256=R3,
             files={str(p.relative_to(dst/'code')):digest(p) for p in sorted((dst/'code').rglob('*')) if p.is_file()})
    (dst/'release.INCOMPLETE.json').write_text(json.dumps(m,indent=2)+'\n')
    print(dict(outcome='DORMANT_SOURCE_ONLY_NO_ACTIVATION',id=new_id,release_preview=digest(dst/'release.INCOMPLETE.json'),
               dispatch=m['files']['dispatch.py']))

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
