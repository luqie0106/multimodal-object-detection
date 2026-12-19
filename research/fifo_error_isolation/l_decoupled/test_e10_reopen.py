from pathlib import Path
import copy,hashlib
import os,sys
import tempfile,unittest
import e10_boundary_watch_v3 as W
from verify_e10_after_pause import held_and_drained

class ReleaseContract(unittest.TestCase):
 def test_actual_pause_shape(self):
  q=dict(paused=True,pause_policy={'manual':True,'system':None},tasks=[{
    'status':'failed','pid':None,'spec':{'id':W.OLD},'task_outcome':'INTERRUPTED_BY_PAUSE',
    'release_proof':{'safe':True,'gpu':{'compute_apps':[]}}}])
  self.assertTrue(held_and_drained(q)['actual_queue_release'])
  for v in [q|{'release_fence':{'id':W.OLD}},q|{'paused':False},
            q|{'pause_policy':{'manual':True,'system':'unverified'}}]:
   with self.assertRaises(AssertionError):held_and_drained(v)
  v=copy.deepcopy(q);v['tasks'][0]['release_proof']['safe']=False
  with self.assertRaises(AssertionError):held_and_drained(v)

 def test_real_byte_readback_inspector_rejects_bad_payload(self):
  import torch,recovery
  assert not torch.cuda.is_initialized()
  i=recovery.Identity(run=W.OLD+'-e10',recipe_sha256=W.RELEASE,updates=7000)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'synthetic.ckpt'
   torch.save(dict(update=torch.tensor(7000),rng=torch.get_rng_state()),p)
   def inspect(f):
    z=torch.load(f'/proc/self/fd/{f.fileno()}',map_location='cpu',mmap=True,weights_only=True)
    return dict(identity=i.__dict__,cursor=dict(update=z['update'].item(),next_epoch=11,next_microbatch=0),
      pending_accumulation=0,state_sha256={k:'a'*64 for k in recovery.CORE_FIELDS},lrs=[1e-6],next_lrs=[1e-6])
   b=recovery.pinned_bytes(p,inspect,i)
   self.assertEqual(b['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
   self.assertEqual(b['witness']['cursor']['update'],7000)
   p.write_bytes(b'not a torch archive')
   with self.assertRaises(Exception):recovery.pinned_bytes(p,inspect,i)
  self.assertFalse(torch.cuda.is_initialized())
if __name__=='__main__':unittest.main()
