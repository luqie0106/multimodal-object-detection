import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from eval_policy import ReleasedEvaluationError,dispatch_training_then_evals
from verify_full_milestone import read_verify

class Orchestration(unittest.TestCase):
 def test_safe_export_failure_after_all_fit_and_full_verification(self):
  order=[];draw=[]
  def finish(e):
   order.append(('train',e));order.append(('independent_full_ckpt_pth',e));return e
  def eval(e,ck):
   self.assertEqual(ck,e);order.append(('eval',e))
   if e==10:raise ReleasedEvaluationError(e,dict(physically_released=True,accounting_complete=True),'synthetic exporter 1')
   return {'complete':True}
  a,b=dispatch_training_then_evals((20,24),{10:10},finish,eval,save_failure=draw.append)
  self.assertEqual(order,[('train',20),('independent_full_ckpt_pth',20),('train',24),('independent_full_ckpt_pth',24),
                         ('eval',10),('eval',20),('eval',24)])
  self.assertEqual(b[10]['outcome'],'EVALUATION_FAILED_RELEASED_NO_RETRY')
  self.assertEqual(len(draw),1)
 def test_unreleased_does_not_become_safe_partial(self):
  with self.assertRaises(ValueError):
   ReleasedEvaluationError(10,dict(physically_released=False,accounting_complete=True),'blocked')
  with self.assertRaises(RuntimeError):
   dispatch_training_then_evals((),{10:10},lambda x:x,lambda *_:self.fail('new stage') if False else bad())
 def test_archived_success_or_attempt_never_repeats(self):
  old={10:dict(outcome='PAST_UNSEALED_NO_REPEAT'),20:dict(outcome='VERIFIED_PAST')}
  dispatch_training_then_evals((),{10:1,20:1},lambda x:x,lambda *_:self.fail('duplicate export'),archived_evals=old)
def bad():raise RuntimeError('unknown release')

class RealCPUFiles(unittest.TestCase):
 def test_actual_writers_and_independent_same_bytes_open(self):
  import torch
  from materialize_milestone import publish
  assert not torch.cuda.is_initialized()
  h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  with tempfile.TemporaryDirectory() as folder:
   d=Path(folder);p=d/'epoch10.ckpt';q=d/'epoch10.pth';c=d/'epoch-10-compact.ckpt'
   state={'backbone.test':torch.zeros(2),'head.test':torch.tensor([0.,1.])}
   compact=dict(kind='extension_epoch_training_state',epoch=10,update=7000,parent_e6_sha256='b'*64,
     extension_plan_sha256='c'*64,official_sha256='d'*64,
     trainable_model_state={k:v for k,v in state.items() if not k.startswith('backbone.')})
   publish(torch,c,compact)
   ck=dict(kind='swinl_full_milestone_training_state',epoch=10,update=7000,source_checkpoint_sha256=h(c),parent_e6_sha256='b'*64,
           extension_plan_sha256='c'*64,official_sha256='d'*64,
           history=dict(original_e6_digest='b'*64,source_numpy_rng_present=True),
           scheduler=dict(absolute_update=7000,stored_group_lr=5e-6),sampler=dict(next_epoch=11,next_microbatch=0),
           grad_scaler=None,ema=None,pending_accumulation=0,python_rng=(1,),torch_rng=torch.get_rng_state(),
           cuda_rng=torch.tensor([0],dtype=torch.uint8),numpy_rng={},model_state=state,
           optimizer=dict(param_groups=[dict(params=[0,1],lr=5e-6)],state={k:dict(step=torch.tensor(7000.)) for k in (0,1)}))
   publish(torch,p,ck)
   rec=d/'progress.jsonl'
   def marker():
    rec.write_text(json.dumps(dict(kind='CPU_MILESTONE_PUBLISH_COMPLETE',source_sha256=h(c),epoch=10,
       ckpt_sha256=h(p),ckpt_bytes=p.stat().st_size,pth_sha256=h(q) if q.exists() else '0'*64,pth_bytes=q.stat().st_size if q.exists() else 1)))
   def verify():return read_verify(d,10,'b'*64,c,h(c),production=False)
   marker();self.assertRaises(FileNotFoundError,verify)
   publish(torch,q,{'state_dict':state});marker();r=verify()
   self.assertEqual(r['outcome'],'INDEPENDENT_MILESTONE_BYTES_AND_CPU_OPEN_VERIFIED')
   self.assertTrue(r['full_vs_inference_bits_equal'] and r['full_vs_compact_active_bits_equal'])
   self.assertEqual((r['model_tensors'],r['active_tensors']),(2,1))
   self.assertEqual(len({r['files']['ckpt']['inode'],r['files']['pth']['inode'],r['compact']['inode']}),3)
   x=q.read_bytes();q.write_bytes(x[:-1]+bytes([x[-1]^32]));self.assertRaisesRegex(ValueError,'SHA256 mismatch',verify)
   # A writer with internally consistent sizes/digests but wrong same-shaped model must fail.
   q.unlink()
   publish(torch,q,{'state_dict':state|{'head.test':torch.tensor([-0.,1.])}});marker()
   self.assertRaisesRegex(ValueError,'checkpoint vs inference tensor bytes differ',verify)
   q.unlink();publish(torch,q,{'state_dict':state})
   c.unlink();publish(torch,c,compact|{'trainable_model_state':{'head.test':torch.tensor([0.,4.])}})
   p.unlink();publish(torch,p,ck|{'source_checkpoint_sha256':h(c)});marker()
   self.assertRaisesRegex(ValueError,'compact active tensor bytes differ',verify)
  self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':unittest.main()
