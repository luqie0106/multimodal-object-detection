"""No real E7 data. Validate exact-schema handoff and reject mismatched or unsafe tripwires."""
from pathlib import Path
import copy,json,tempfile
from boundary import canonical,sha,verify

def emit(p,z):p.write_text(json.dumps(z,allow_nan=False))
def smoke(root):
    a=root/'authority.json';e=root/'gate.json'
    w=root/'watch';w.mkdir()
    rel=root/'runs/research/l-fixture/release.json';rel.parent.mkdir(parents=True);emit(rel,{})
    c=w/'preserved-e7-compact.ckpt';c.write_bytes(b'synthetic')
    p=w/'permit.json';src=w/'verify_e7_after_pause.py';src.write_text('# synthetic verifier identity')
    emit(p,dict(owner_authorization='only-fixture-e7',target='l-fixture',epoch=7,update=4900,
      recipe_sha256=sha(rel),independent_reader_sha256=sha(src),maximum_discarded_unsealed_updates=20))
    emit(a,dict(prior_task='l-fixture',approval='only-fixture-e7',epoch=7,absolute_updates=4900,
      watch_dir='watch',old_release_sha256=sha(rel),native_stop_permit_sha256=sha(p),fitter_invocation='1'*32))
    v=dict(approval='only-fixture-e7',epoch=7,step=4900,next_epoch=8,checkpoint=str(c),
      sha256=sha(c),bytes=c.stat().st_size,inode=c.stat().st_ino)
    term=w/'terminal.json'
    emit(term,dict(outcome='E7_COMPACT_VERIFIED_NATIVE_PAUSE_REQUESTED_PENDING_DRAIN',no_auto_resume=True,verification=v))
    good=dict(outcome='E7_OWNER_STOP_AND_INDEPENDENT_CPU_TORCH_REOPEN_VERIFIED',
       native_open_no_cuda=True,no_auto_resume=True,found_complete_E8_checkpoint=False,old_run_release_sha256=sha(rel),
       expected_fitter_invocation='1'*32,optimizer_slots_verified=356,
       sha256=sha(c),bytes=c.stat().st_size,inode=c.stat().st_ino,checkpoint=str(c),
       checkpoint_validation=dict(sha256=sha(c),bytes=c.stat().st_size,witness=dict(
           cursor=dict(update=4900,next_epoch=8,next_microbatch=0),pending_accumulation=0,
           state_sha256={k:'a'*64 for k in ('model','optimizer','scheduler','sampler','rng')})),
       final_drained=dict(actual_queue_release=True,driver_idle_mib=12,
           fitter=dict(MainPID='0',ControlPID='0',InvocationID='1'*32,ActiveState='inactive',SubState='dead')),
       last_durable_progress_update=4903,unsealed_E8_completed_updates_seen_in_log=3)
    q={'tasks':[{'spec':{'id':'l-fixture'},'status':'interrupted','pid':None,'release_proof':{'safe':True,'gpu':{'compute_apps':[]}}}]}
    n=w/'e7-independent-cpu-readback.json'
    def metadata(receipt):
        emit(n,receipt);emit(e,dict(boundary_authority_sha256=sha(a),native_watcher_terminal_sha256=sha(term),
            independent_readback_sha256=sha(n),fifo_release_proof_sha256=canonical(q['tasks'][0]['release_proof'])))
    metadata(good);assert verify(root,a,e,q)['absolute_updates']==4900
    for kind in ('E8 instead of E7','later sealed','active fitter','missing safety proof','too many lost steps','stale hash'):
        bad=copy.deepcopy(good);z=copy.deepcopy(q)
        if kind=='E8 instead of E7':bad['checkpoint_validation']['witness']['cursor']['update']=5600
        if kind=='later sealed':bad['found_complete_E8_checkpoint']=True
        if kind=='active fitter':bad['final_drained']['fitter']['MainPID']='3'
        if kind=='missing safety proof':z['tasks'][0]['release_proof']['safe']=False
        if kind=='too many lost steps':bad['unsealed_E8_completed_updates_seen_in_log']=20
        metadata(bad)
        if kind=='stale hash':emit(n,bad|{'forged':True})
        try:verify(root,a,e,z);raise AssertionError('accepted mismatch: '+kind)
        except ValueError:pass
    print('PASS same-schema E7 path, E8/fitter/later-seal/stale/SHA/unsafe-release/lost-step rejections; no live state writes')

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='edge320-boundary-test-') as d:smoke(Path(d))
