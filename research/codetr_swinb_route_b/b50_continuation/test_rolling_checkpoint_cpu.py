"""CPU-only regression of the actual future B epoch saver and reader."""
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import b50_continue as b
import resume_state as rs


class RollingTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.out=self.base/'runs/research/test-run-1';self.out.mkdir(parents=True)
        self.past=self.base/'historical-code'
        (self.past/'code').mkdir(parents=True)
        (self.past/'code/formal_transfer.py').write_text('# synthetic CPU fixture, no original assets\n')
        for key,v in {'B':self.past,'ROOT':self.base}.items():
            x=patch.object(b,key,v);x.start();self.addCleanup(x.stop)
        self.model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,1))
        for p in self.model[0].parameters():p.requires_grad_(False)
        self.anchor={k:v.detach().clone() for k,v in self.model[0].state_dict().items()}
        self.opt=torch.optim.AdamW(self.model[1].parameters(),lr=.0002)
        self.opt.param_groups[0]['initial_lr']=.0002
        self.rows=[{'id':i} for i in range(1400)]
        self.ids={k:'a'*64 for k in rs.REQUIRED}
        self.cap=dict(deadline=time.monotonic()+120,disk_cap=4<<20)

    def upstream(self,epoch):
        self.opt.zero_grad(set_to_none=True)
        self.opt.param_groups[0]['lr']=self.opt.param_groups[0]['initial_lr']*b.fraction(epoch*700-1)
        self.model(torch.ones((1,2))).sum().backward()
        self.opt.step()
        for d in self.opt.state.values():d['step'].fill_(epoch*700)  # synthetic clock only
        self.opt.zero_grad(set_to_none=True)

    def save(self,epoch,prior=None,*,full=False,rs_impl=rs):
        self.upstream(epoch)
        return b.save_rolling(self.out,epoch,self.model,self.opt,self.ids,rs_impl,self.rows,
                'a'*64,self.cap,full=full,expected=prior,cuda=False)

    def read(self,epoch):
        p=self.out/'latest.ckpt'
        x=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        z=b.validate_rolling(x,self.ids,epoch,self.rows,b.sha(self.past/'code/formal_transfer.py'),require_cuda=False)
        self.assertEqual(z['ema'],'DISABLED_ORIGINAL')
        return x

    def test_real_epoch_11_then_12_overwrite_and_restore_full_contract(self):
        one=self.save(11)
        self.assertEqual(self.read(11)['clock']['global_updates'],7700)
        two=self.save(12,one)
        self.assertNotEqual(one['sha256'],two['sha256'])
        self.assertEqual([k.name for k in self.out.iterdir()],['latest.ckpt'])
        before=self.read(12)
        self.assertEqual(before['clock'],b.clock(12))
        self.assertEqual(before['scheduler']['next_global_update'],8400)
        self.assertEqual(before['scheduler']['last_group_lrs'],[.0002*b.fraction(8399)])
        self.assertEqual(set(before['rng']),{'numpy','cuda','cpu','python'})
        self.assertEqual(before['sampler']['epoch_order_sha'],b.order_digest(self.rows,13))
        after=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,1))
        after[0].load_state_dict(self.anchor)
        for p in after[0].parameters():p.requires_grad_(False)
        fresh=torch.optim.AdamW(after[1].parameters(),lr=.015)
        rs.restore_values(after,fresh,before,self.ids,lambda *args:None)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(after.parameters(),self.model.parameters())))
        self.assertEqual(fresh.param_groups[0]['lr'],.0002*b.fraction(8399))
        self.assertEqual({int(v['step']) for v in fresh.state.values()},{8400})
        self.assertTrue(all(torch.equal(x['exp_avg'],y['exp_avg']) for x,y in zip(fresh.state.values(),self.opt.state.values())))
        self.assertEqual(two['sha256'],b.sha(self.out/'latest.ckpt'))
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_partial_block_reader_uses_sealed_pin_and_original_absolute_clock(self):
        one=self.save(11)
        r=self.base/'runs/research/new-empty-output'
        # Safe stop owns the actual block directory, whose only model state is fit/latest.ckpt.
        block=self.base/'runs/research/finished-block';block.mkdir()
        src=block/'fit';self.out.replace(src)
        rel=block/'fit-release.json'
        rel.write_text('{"outcome":"ENGINEERING_OR_RESOURCE_STOP","gpu_released":true,"exit_code":1,"epoch":20}')
        p=dict(prior_epoch=11,prior_kind='sealed_rolling_resume',prior_checkpoint=str(src/'latest.ckpt'),
               prior_checkpoint_sha256=one['sha256'],prior_rolling_release_sha256=b.sha(rel),output=str(r))
        validate=b.validate_rolling
        def no_live_cuda(x,i,e,rows,t,**_):return validate(x,i,e,rows,t,require_cuda=False)
        with patch.object(b,'validate_rolling',no_live_cuda):
            state,i,legacy=b.latest_payload(p,None,None,self.ids,self.rows,rs)
            self.assertFalse(legacy)
            self.assertEqual(i,self.ids)
            self.assertEqual(state['clock']['epoch'],12)
            self.assertEqual(state['clock']['global_updates'],7700)
            wrong=dict(p,prior_checkpoint_sha256='0'*64)
            with self.assertRaises(ValueError):b.latest_payload(wrong,None,None,self.ids,self.rows,rs)
            rel.write_text('{"outcome":"ENGINEERING_OR_RESOURCE_STOP","gpu_released":false,"exit_code":1,"epoch":20}')
            wrong=dict(p,prior_rolling_release_sha256=b.sha(rel))
            with self.assertRaisesRegex(ValueError,'stopped systemd'):b.latest_payload(wrong,None,None,self.ids,self.rows,rs)

    def test_failed_write_cannot_replace_epoch_11(self):
        old=self.save(11)
        real=torch.save
        def corrupt(obj,f):
            self.assertGreater(f.write(b'intentionally partial'),0)
            raise OSError('injected disk failure')
        with patch.object(torch,'save',corrupt),self.assertRaisesRegex(OSError,'injected disk failure'):self.save(12,old)
        self.assertEqual(b.sha(self.out/'latest.ckpt'),old['sha256'])
        self.assertEqual(self.read(11)['completed_epoch'],11)
        self.assertEqual(len(list(self.out.glob('.latest-12-*.part'))),1)
        with self.assertRaises(FileExistsError):self.save(12,old)  # existing failed staging evidence remains

    def test_invalid_deserialized_state_leaves_old_checkpoint(self):
        old=self.save(11)
        def broken(*a,**kw):
            x=rs.pack(*a,**kw);x['optimizer']['state']={};return x
        with self.assertRaisesRegex(ValueError,'no real AdamW moments'):
            self.save(12,old,rs_impl=SimpleNamespace(pack=broken))
        self.assertEqual(b.sha(self.out/'latest.ckpt'),old['sha256'])

    def test_terminal_archive_real_hardlink_and_immutable(self):
        old=self.save(11)
        final=self.save(12,old,full=True)
        expected=self.read(12)['model_full']
        b.save_pair(self.out,12,self.model,self.opt,self.ids,None,rs,self.rows,'a'*64,{},self.cap,rolling=final)
        d=self.out/'epoch-12'
        ck=d/'resume-full.ckpt'; inf=d/'native.pth'
        self.assertTrue(os.path.samefile(ck,self.out/'latest.ckpt'))
        self.assertEqual(b.sha(ck),final['sha256'])
        self.assertGreater(b.disk_bytes(self.out),ck.stat().st_size)
        self.assertLess(b.disk_bytes(self.out),ck.stat().st_size*2+inf.stat().st_size)
        written=torch.load(inf,weights_only=True,map_location='cpu',mmap=True)
        self.assertTrue(all(torch.equal(t,written[k]) for k,t in expected.items()))
        with self.assertRaises(FileExistsError):
            b.save_pair(self.out,12,self.model,self.opt,self.ids,None,rs,self.rows,'a'*64,{},self.cap,rolling=final)
        with self.assertRaises(FileExistsError):self.save(13,final)
        self.assertEqual(b.sha(ck),final['sha256'])

    def test_disk_budget_prevents_touching_prior_latest(self):
        old=self.save(11)
        self.cap['disk_cap']=b.disk_bytes(self.out)+1_048_576+50
        with self.assertRaises(Exception):self.save(12,old)
        self.assertEqual(b.sha(self.out/'latest.ckpt'),old['sha256'])
        self.assertLessEqual(b.disk_bytes(self.out),self.cap['disk_cap'])

    def test_directory_fsync_error_atomic_exchange_rolls_back(self):
        old=self.save(11)
        tmp=self.out/'.latest-injected.part';tmp.write_bytes(b'new')
        fd=os.open(self.out,os.O_RDONLY|os.O_DIRECTORY)
        real=os.fsync
        count=0
        def failed(x):
            nonlocal count
            count+=1
            if count==1:raise OSError('injected directory fsync failure')
            return real(x)
        try:
            with patch.object(os,'fsync',failed),self.assertRaisesRegex(OSError,'injected directory'):
                b._publish_latest(fd,tmp.name,True)
        finally:os.close(fd)
        self.assertEqual(b.sha(self.out/'latest.ckpt'),old['sha256'])
        self.assertEqual(tmp.read_bytes(),b'new')

    def test_old_latest_inode_mutation_and_overlapping_writer_refuse(self):
        old=self.save(11)
        fd=os.open(self.out,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):self.save(12,old)
        finally:os.close(fd)
        p=self.out/'latest.ckpt'
        p.rename(self.base/'protected-orig')
        p.write_bytes(b'foreign inode')
        with self.assertRaisesRegex(ValueError,'inode'):self.save(12,old)
        self.assertEqual(p.read_bytes(),b'foreign inode')


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
