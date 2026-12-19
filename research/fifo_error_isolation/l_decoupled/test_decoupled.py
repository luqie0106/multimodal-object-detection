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
  # The deployed R1 materialize_milestone is imported from the pinned TX directory.
  from materialize_milestone import publish
  assert not torch.cuda.is_initialized()
  h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  with tempfile.TemporaryDirectory() as folder:
   d=Path(folder);p=d/'epoch10.ckpt';q=d/'epoch10.pth'
   state={'backbone.test':torch.zeros(2),'head.test':torch.ones(2)}
   ck=dict(kind='swinl_full_milestone_training_state',epoch=10,update=7000,source_checkpoint_sha256='a'*64,parent_e6_sha256='b'*64,
           history=dict(original_e6_digest='b'*64,source_numpy_rng_present=True),
           scheduler=dict(absolute_update=7000,stored_group_lr=5e-6),sampler=dict(next_epoch=11,next_microbatch=0),
           grad_scaler=None,ema=None,pending_accumulation=0,python_rng=(1,),torch_rng=torch.get_rng_state(),
           cuda_rng=torch.tensor([0],dtype=torch.uint8),numpy_rng={},model_state=state,
           optimizer=dict(param_groups=[dict(params=[0,1],lr=5e-6)],state={k:dict(step=torch.tensor(7000.)) for k in (0,1)}))
   publish(torch,p,ck)
   rec=d/'progress.jsonl';rec.write_text(json.dumps(dict(kind='CPU_MILESTONE_PUBLISH_COMPLETE',source_sha256='a'*64,epoch=10,
                 ckpt_sha256=h(p),ckpt_bytes=p.stat().st_size,pth_sha256='0'*64,pth_bytes=1)))
   self.assertRaises(FileNotFoundError,read_verify,d,10,'b'*64,'a'*64,production=False)
   publish(torch,q,{'state_dict':state})
   current=json.loads(rec.read_text());current.update(pth_sha256=h(q),pth_bytes=q.stat().st_size)
   rec.write_text(json.dumps(current))
   r=read_verify(d,10,'b'*64,'a'*64,production=False)
   self.assertEqual(r['outcome'],'INDEPENDENT_MILESTONE_BYTES_AND_CPU_OPEN_VERIFIED')
   self.assertNotEqual(r['files']['ckpt']['inode'],r['files']['pth']['inode'])
   x=q.read_bytes();q.write_bytes(x[:-1]+bytes([x[-1]^32]))
   self.assertRaises(ValueError,read_verify,d,10,'b'*64,'a'*64,production=False)
  self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':unittest.main()
