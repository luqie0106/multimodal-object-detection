"""Test generated R4 production functions with real Linux/Torch CPU checkpoint IO only."""
import ast
from dataclasses import asdict
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

PREVIEW=Path(os.environ['L_PROVENANCE_PREVIEW']).resolve()
sys.path[:0]=[str(PREVIEW/'code'),str(PREVIEW/'code/base')]
import dispatch as D
import milestone_provenance as M
import owner_epoch_hold as H
import recovery as R
import worker as W
from eval_policy import ReleasedEvaluationError,dispatch_training_then_evals
import formal as F
import continue_entry as C

BASE='b'*64
INV='3'*32

def actual_function(name,env):
    """Run exact generated inner body, not a duplicate implementation."""
    astpath=PREVIEW/'code/dispatch.py'
    d=next(n for n in ast.parse(astpath.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='do_run')
    n=next(n for n in ast.walk(d) if isinstance(n,ast.FunctionDef) and n.name==name)
    g=dict(D.__dict__,**env)
    exec(compile(ast.Module(body=[n],type_ignores=[]),str(astpath),'exec'),g)
    return g[name]

class Actual(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch
        torch.set_num_threads(1);assert not torch.cuda.is_initialized()
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.work=Path(self.tmp.name).resolve()
        self.prev=self.work/'astra-codino-l-e24-continue-20261218a-decoupled-r3';self.prev.mkdir()
        self.new=self.work/'astra-codino-l-e24-continue-20261218a-decoupled-r4';self.new.mkdir()
        R.publish(self.prev/'release.json',dict(id=self.prev.name,fixture_only=True))
        self.recipe=F.digest(self.prev/'release.json')
        self.probes=[]

    def new_fit(self,e,kind,*,fault_safe=True):
        torch=self.torch
        b=self.prev/f'epoch-{e:02d}';a=b/'fit-attempt-0';a.mkdir(parents=True)
        r=b/'recovery-rolling';r.mkdir()
        p=a/f'epoch-{e:02d}-compact.ckpt'
        i=R.Identity(f'{self.prev.name}-e{e}',self.recipe,e*700);unit='test-fixture.service'
        q=asdict(i);cl=dict(run=q,attempt=0,nonce='7'*32,unit=unit)
        pars=[torch.nn.Parameter(torch.ones(1)*x/356) for x in range(356)]
        cfg=F.config()
        lr=C.phase_lr(e*700-1,C.proposed())
        opt=torch.optim.AdamW(pars,lr=lr,weight_decay=cfg['weight_decay'],fused=True)
        for v in pars:v.grad=torch.ones_like(v)
        opt.step()
        for v in opt.state.values():v['step'].fill_(e*700)
        payload=dict(kind='extension_epoch_training_state',epoch=e,update=e*700,parent_e6_sha256=BASE,
             extension_plan_sha256=F.digest(C.NEW),official_sha256=cfg['weights_sha256'],
             trainable_model_state={f'toy{j}':v.detach() for j,v in enumerate(pars)},optimizer=opt.state_dict(),
             torch_rng=torch.get_rng_state(),cuda_rng=torch.tensor([12,34],dtype=torch.uint8),
             python_rng=random.getstate(),numpy_rng=W.E.capture_numpy())
        mk=R.seal_checkpoint(r,i,lambda f:torch.save(payload,f),
                   lambda f:W.inspect_checkpoint(f,dict(identity=q,parent_e6_sha256=BASE),torch))
        s=R.read(mk);os.link(r/s['payload'],p)
        released=dict(raw_exit_code=0,result='success',invocation=INV,unit=unit,invocation_matched=True,
             cgroup_oom_kill=False,terminal=True,kill_mode='control-group',cgroup_empty_verified=True,
             owned_remaining_pids=0,main_pid=0,control_pid=0,accounting_complete=True,completion_artifact_verified=True)
        R.publish(b/'attempt-0.claim.json',cl)
        R.publish(b/'attempt-0.child.json',released)
        if kind==M.SEGMENT:
            R.publish(a/M.PROOF_NAMES[kind],dict(status=kind,epoch=e,absolute_updates=e*700,boundary_state_sha256=s['sha256']))
            R.publish(a/'complete-authenticated.json',dict(schema='mmd-worker-complete-v1',run=q,nonce=cl['nonce'],attempt=0,
              invocation=INV,completed_update=e*700,artifact_sha256=s['sha256']))
            R.publish(b/'terminal.json',dict(run=q,raw_exit_code=0,exit_code=0,outcome='COMPLETE'))
            (b/'train').symlink_to(a)
        if kind==H.OUTCOME:
            req=dict(scope=H.SCOPE,owner_authorization='Sentinel_'+'8'*32,task_id=self.prev.name,
                recipe_sha256=self.recipe,run_token='9'*32,request_nonce='6'*32,target_epoch=e)
            rq=self.prev/'owner-epoch-hold.json';R.publish(rq,req)
            received=H.seal_worker_hold(command=(req,F.digest(rq)),marker=mk,fit_path=a,epoch=e,claim=cl,identity=i,
                invocation=INV,inspect=lambda f:W.inspect_checkpoint(f,dict(identity=q,parent_e6_sha256=BASE),torch),rec=R)
            R.publish(a/M.PROOF_NAMES[kind],received)
            R.publish(b/'terminal.json',dict(run=q,raw_exit_code=0,exit_code=0,outcome=kind))
            (b/'train').symlink_to(a)
        if kind==M.FAULT:
            actual=H.recoverable_epoch(base=(e-1)*700,epoch=a,source=p,source_sha=s['sha256'],
                 checkpoint_directory=r,identity=i,inspect=lambda f:W.inspect_checkpoint(f,dict(identity=q,parent_e6_sha256=BASE),torch),rec=R)
            R.publish(self.prev/'complete.json',dict(outcome='EXTENSION_STOP',verified_gpu_release=fault_safe,
                post_gpu={'compute_apps':[]},source_e6_sha256=BASE,release_sha256=self.recipe,last_complete_for_owner_recovery=actual))
            assert not (b/'train').exists()
        return b,p,s

    def open(self,p,sha,ident):
        z=R.pinned_bytes(p,lambda f:W.inspect_checkpoint(f,dict(identity=ident,parent_e6_sha256=BASE),self.torch),R.Identity(**ident))
        assert z['sha256']==sha
        self.probes.append(z['witness']['cursor']['update'])
        return z['witness']

    def read_actual(self,e,b,p,se,kind,checked=None):
        meta={'checked_history':{str(e):checked} if checked else {}}
        if kind==M.FAULT:
            meta.update(source_disposition=kind,epoch=e,old_terminal_sha256=F.digest(self.prev/'complete.json'),
                         compact_checkpoint=str(p),compact_sha256=se['sha256'])
        reader=actual_function('read_existing_epoch',dict(RUN=self.new,archived_epoch=lambda _:b,retained=meta,
                                  prior=self.prev,read_checkpoint=self.open,E6SHA=BASE))
        return reader(e)

    def export_actual(self,e,b,p,d,proof,*,broken=False,unreleased=False):
        calls=[]
        stages=[]
        def phase(unit,s,argv,read_result,**kwargs):
            if unreleased:raise R.Blocked('isolated unverifiable physical release')
            a=argv(s);calls.append(a)
            o=b/'export';o.mkdir()
            top=o/'native-top100.jsonl';top.write_text('[]\n')
            raw=o/'raw-top300.jsonl';raw.write_text('[]\n')
            R.publish(o/'dual-bank-export.json',dict(checkpoint_sha256=d,images=600,model_forwards=600,
                           native_top100_sha256=F.digest(top),raw_top300_sha256=F.digest(raw)))
            assert read_result({})
            if broken:(o/'dual-bank-export.json').unlink()
            stages.append(dict(gpu_after={'compute_apps':[]},unit=unit))
            return dict(completion_artifact_verified=True,invocation=INV,raw_exit_code=0)
        img=self.new/'h600-images-only.json'
        if not img.exists():img.write_text('fixture only, no H600 opened')
        ex=actual_function('export_epoch',dict(RUN=self.new,phase=phase,stages=stages,wall0=1, E6SHA=BASE))
        t=b/'training-provenance.json'
        ex(e,b,p,d,proof,F.digest(t))
        self.assertEqual(len(calls),1)
        return R.read(b/'gpu-complete.json')

    def test_exact_normal_export(self):
        b,p,s=self.new_fit(10,M.SEGMENT)
        n,p,d,_,pro=self.read_actual(10,b,p,s,M.SEGMENT)
        self.assertEqual(self.export_actual(10,n,p,d,pro)['train_proof_kind'],M.SEGMENT)
        self.assertEqual(self.probes,[7000])

    def hold(self,e):
        b,p,s=self.new_fit(e,H.OUTCOME)
        self.assertFalse((p.parent/'segment-terminal.json').exists())
        n,p,d,_,pro=self.read_actual(e,b,p,s,H.OUTCOME)
        g=self.export_actual(e,n,p,d,pro)
        self.assertEqual((g['train_proof_kind'],g['train_proof']),(H.OUTCOME,F.digest(p.parent/'owner-hold-authenticated.json')))
        self.assertEqual(self.probes,[e*700])
    def test_hold_E10_export_has_real_hold_proof(self):self.hold(10)
    def test_hold_E20_export_has_real_hold_proof(self):self.hold(20)

    def fault(self,e):
        b,p,s=self.new_fit(e,M.FAULT)
        n,p,d,_,pro=self.read_actual(e,b,p,s,M.FAULT)
        self.assertFalse((b/'train').exists())
        self.assertTrue((n/'train').is_symlink())
        self.assertEqual(self.export_actual(e,n,p,d,pro)['train_proof_kind'],M.FAULT)
        self.assertEqual(pro['proof_sha256'],F.digest(self.prev/'complete.json'))
        # Another cold handoff can carry exact provenance instead of probing a symlink chain.
        _,_,_,again=M.resolve_existing_epoch(work=self.work,block=n,epoch=e,
          checked=dict(provenance=pro,checkpoint=str(p),compact_sha256=d),adopted={},prior=self.new,
          digest=F.digest,read=R.read,open_checkpoint=self.open,parent_e6=BASE)
        self.assertEqual(pro,again)
    def test_fault_E10_before_symlink(self):self.fault(10)
    def test_fault_E20_before_symlink(self):self.fault(20)

    def test_unsafe_fault_not_promoted(self):
        b,p,s=self.new_fit(10,M.FAULT,fault_safe=False)
        with self.assertRaisesRegex(M.BadProvenance,'safe authenticated release'):self.read_actual(10,b,p,s,M.FAULT)

    def test_same_sha_cannot_hide_RNG_or_clock_mismatch(self):
        b,p,s=self.new_fit(10,H.OUTCOME)
        mark=b/'recovery-rolling/update-000000007000.seal.json'
        v=R.read(mark);v['witness']['state_sha256']['rng']='0'*64
        old=mark.read_bytes();mark.unlink();R.publish(mark,v)
        with self.assertRaisesRegex(M.BadProvenance,'exact epoch marker'):
            self.read_actual(10,b,p,s,H.OUTCOME)
        mark.write_bytes(old)
        # A forged hold/marker pair agrees on metadata but native Torch independent read still vetoes it.
        req=p.parent/'owner-hold-authenticated.json';h=R.read(req)
        mark.unlink();R.publish(mark,v);h['witness']=v['witness'];req.unlink();R.publish(req,h)
        with self.assertRaisesRegex(M.BadProvenance,'independent optimizer'):
            self.read_actual(10,b,p,s,H.OUTCOME)

    def test_safe_metadata_failure_continues_but_unknown_release_stops(self):
        b,p,s=self.new_fit(10,M.SEGMENT)
        n,p,d,_,pro=self.read_actual(10,b,p,s,M.SEGMENT)
        art={10:(n,p,d,pro),20:20,24:24}
        seq=[]
        def evaluate(e,x):
            seq.append(e)
            if e==10:return self.export_actual(e,*x,broken=True)
            return {'continued':e}
        _,r=dispatch_training_then_evals((),art,None,evaluate)
        self.assertEqual(seq,[10,20,24])
        self.assertEqual(r[10]['outcome'],'EVALUATION_FAILED_RELEASED_NO_RETRY')
        pinned=M.retained_export_origin(n,lambda: self.fail('unsealed local attempt lost'),F.digest)
        self.assertEqual(pinned,dict(block=str(n),gpu_complete_sha256=None))
        seq.clear()
        def unsafe(e,x):
            seq.append(e)
            return self.export_actual(e,*x,unreleased=True)
        # Use separate scratch path: it cannot reuse the intentionally occupied prior export-permit.
        (n/'export-permit.json').unlink()
        with self.assertRaisesRegex(R.Blocked,'physical release'):
            dispatch_training_then_evals((),art,None,unsafe)
        self.assertEqual(seq,[10])

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    unittest.main(verbosity=2)
