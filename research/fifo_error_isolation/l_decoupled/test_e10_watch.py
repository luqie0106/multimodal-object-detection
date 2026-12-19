import copy
import json
import os
from pathlib import Path
import select
import tempfile
import unittest
import e10_boundary_watch as W

class WatchContract(unittest.TestCase):
 def setUp(self):
  self.id=dict(run=W.OLD+'-e10',recipe_sha256=W.RELEASE,updates=7000)
  self.a=dict(schema='mmd-worker-complete-v1',run=self.id,attempt=0,nonce='f',invocation='a'*32,completed_update=7000,artifact_sha256='b'*64)
  self.p=dict(terminal=True,cgroup_empty_verified=True,owned_remaining_pids=0,main_pid=0,control_pid=0,
              raw_exit_code=0,completion_artifact_verified=True,invocation='a'*32)
  self.t=dict(status='SEGMENT_TRAIN_COMPLETE',epoch=10,absolute_updates=7000,boundary_state_sha256='b'*64)
  self.claim=dict(run=self.id,attempt=0,nonce='f')
 def test_sealed_actual_schema_and_bad_step(self):
  s=dict(schema='mmd-safe-recovery-checkpoint-v1',payload='update-000000007000.ckpt',sha256='b'*64,bytes=123,
    witness=dict(identity=self.id,cursor=dict(update=7000,next_epoch=11,next_microbatch=0),pending_accumulation=0,
                 state_sha256={k:'f'*64 for k in ('model','optimizer','scheduler','sampler','rng')}))
  self.assertEqual(W.validate_seal(s)[1],'b'*64)
  s['witness']['cursor']['update']=6999
  with self.assertRaises(AssertionError):W.validate_seal(s)
 def test_verifies_actual_child_exit_and_invocation(self):
  self.assertEqual(W.verify_train(self.t,self.a,self.claim,self.p),'b'*64)
  for k,b in [('invocation','c'*32),('raw_exit_code',1),('cgroup_empty_verified',False)]:
   with self.assertRaises(AssertionError): W.verify_train(self.t,self.a,self.claim,self.p|{k:b})
 def test_marker_can_precede_final_hardlink(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);p=r/'rolling.ckpt';p.write_bytes(b'true final data')
   self.assertIsNone(W.compact_already_linked(r,p))
   c=r/'fit-attempt-0'/'epoch-10-compact.ckpt';c.parent.mkdir();os.link(p,c)
   self.assertEqual(W.compact_already_linked(r,p),c)
 def test_closed_if_next_segment_exists(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);W.check_active(r);(r/'epoch-20').mkdir()
   self.assertRaises(RuntimeError,W.check_active,r)
 def test_pause_current_requires_correct_owner_after_pause(self):
  with tempfile.TemporaryDirectory() as p:
   v=Path(p)/'q.json'; a=dict(spec=dict(id=W.OLD),status='running')
   v.write_text(json.dumps(dict(tasks=[a])))
   calls=[]
   def act(x):calls.append(x);return x
   W.controls(v,W.OLD,lambda:None,act)
   self.assertEqual(calls,['pause','pause-current'])
   calls.clear()
   def raced(x):
    calls.append(x);v.write_text(json.dumps(dict(tasks=[dict(spec=dict(id='other'),status='running')])));return x
   self.assertIsNone(W.controls(v,W.OLD,lambda:None,raced)['pause_current'])
   self.assertEqual(calls,['pause'])
 def test_live_file_event_and_stable_inode(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);f=W.event_fd([p])
   try:
    v=p/'payload';v.write_bytes(b'bytes')
    self.assertTrue(select.select([f],[],[],.7)[0])
    self.assertGreater(len(os.read(f,8192)),0)
    self.assertEqual(len(W.file_hash(v)[0]),64)
   finally:os.close(f)
if __name__=='__main__':unittest.main()
