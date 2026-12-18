"""Exercise the exact LR, dependency, observer, atomic state and typed helpers on CPU."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from dataclasses import asdict
import random

import dispatch as D
import worker as W
import recovery as R

class Timeline(unittest.TestCase):
    def test_exact_approved_lr(self):
        p=D.CT.proposed(); f=lambda u:D.CT.phase_lr(u-1,p)
        self.assertEqual(f(4201),1e-6);self.assertEqual(f(4400),5e-6)
        self.assertEqual(f(4401),5e-6);self.assertEqual(f(16800),1e-6)
        self.assertAlmostEqual(f(4300),1e-6 + 4e-6*99/199,delta=1e-17)
        a=[f(i) for i in range(4401,16801)]
        self.assertTrue(all(x>y for x,y in zip(a,a[1:])))
        for ix in [7000,14000]:
            self.assertLess(abs(f(ix+1)-f(ix)),1e-9)
            self.assertLess(f(ix+1),f(ix))
    def test_predecessors_are_queue_observations_not_hidden_science_gates(self):
        def row(id,s,ec):return dict(spec={'id':id},status=s,exit_code=ec)
        a,b=[row(i,'done',0) for n,i in D.PRED]
        ours=row(D.ID,'running',None)
        D.review_approved([a,b],ours,True)
        b.update(status='queued',exit_code=None)
        D.review_approved([a,b],[],False)
        with self.assertRaises(AssertionError):D.review_approved([a,b],ours,True)
        b.update(status='failed',exit_code=1)
        with self.assertRaises(AssertionError):D.review_approved([a,b],ours,True)
    def test_reserve_line_observes_not_hard_memory_error(self):
        C=SimpleNamespace(memory_allocated=lambda:7<<30,memory_reserved=lambda:8<<30,
             max_memory_allocated=lambda:7<<30,max_memory_reserved=lambda:8<<30)
        self.assertEqual(W.note_memory(SimpleNamespace(cuda=C),{}),8<<30)
        self.assertTrue(W.WATCH['last_reserved_warning'])
        def broken():raise OSError('simulated real CUDA driver fatal')
        C.max_memory_reserved=broken
        with self.assertRaises(OSError):W.note_memory(SimpleNamespace(cuda=C),{})
    def test_pts_checkpoint_verified_same_witness(self):
        import torch
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
        p=D.CT.proposed(); b=D.F.config()
        kind=dict(kind='extension_epoch_training_state',epoch=7,update=4900,
              parent_e6_sha256=D.E6SHA,extension_plan_sha256=D.F.digest(D.CT.NEW),
              official_sha256=b['weights_sha256'])
        ctx=dict(parent_e6_sha256=D.E6SHA,identity=dict(run='cpu-tests',recipe_sha256='f'*64,updates=7000))
        g=dict(lr=D.CT.phase_lr(4899,p),fused=True,params=list(range(356)),betas=(.9,.999),
               eps=1e-8,weight_decay=b['weight_decay'],amsgrad=False,maximize=False)
        opt=dict(param_groups=[g],state={i:dict(step=torch.tensor(4900.),exp_avg=torch.zeros(1),
                   exp_avg_sq=torch.ones(1)) for i in range(356)})
        d=dict(kind,optimizer=opt,trainable_model_state={str(i):torch.ones(1) for i in range(356)},
               torch_rng=torch.get_rng_state(),cuda_rng=torch.zeros(13,dtype=torch.uint8),
               python_rng=random.Random(46).getstate(),numpy_rng=W.E.capture_numpy())
        w=W.witness(d,ctx,torch);self.assertEqual(w['cursor']['update'],4900)
        with tempfile.TemporaryDirectory() as x:
            p=Path(x);i=R.Identity(**ctx['identity'])
            m=R.seal_checkpoint(p,i,lambda f:torch.save(d,f),lambda f:W.inspect_checkpoint(f,ctx,torch))
            self.assertTrue(m.exists());r=R.latest(p,i,5000,lambda f:W.inspect_checkpoint(f,ctx,torch))
            self.assertEqual(r['witness'],w)
            self.assertTrue(R.verify_restored(r,W.witness(d,ctx,torch),i))
            d['optimizer']['state'][3]['exp_avg'][0]=1.
            with self.assertRaises(R.Blocked):R.verify_restored(r,W.witness(d,ctx,torch),i)
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main(verbosity=2)
