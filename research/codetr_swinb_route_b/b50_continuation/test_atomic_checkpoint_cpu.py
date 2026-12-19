"""CPU-only filesystem/serialization regression. No project data or live worker."""
import ast
import hashlib
import os
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import fcntl
import json

import torch

import b50_continue as b

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class BTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.out=self.root/'fit';self.out.mkdir()
        branch=self.root/'historical-reference-fixture'
        (branch/'code').mkdir(parents=True)
        (branch/'code'/'formal_transfer.py').write_bytes(b'Test fixture only')
        h=patch.object(b,'B',branch); h.start();self.addCleanup(h.stop)
        self.model=torch.nn.Linear(2,1)
        self.model(torch.tensor([[1.,2.]])).sum().backward()
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=0.0000123)
        self.opt.step();self.opt.zero_grad(set_to_none=True)
        for st in self.opt.state.values():st['step'].fill_(14000) # simulated boundary, not a training claim
        self.clock={'deadline':time.monotonic()+120,'disk_cap':16<<20}
        self.rows=[{'id':i} for i in range(1400)]
        import resume_state as rs
        self.identity={k:'a'*64 for k in rs.REQUIRED}
        def fixture_pack(m,opt,ids,clock,samp,policy,*,cuda):
            self.assertTrue(cuda)    # actual GPU caller requests CUDA preservation as before
            return rs.pack(m,opt,ids,clock,samp,policy,cuda=False)
        self.serializer=SimpleNamespace(pack=fixture_pack)
        for e in range(11,21):
            (self.out/f'epoch-{e:02d}-log.json').write_text(json.dumps({'epoch':e,'global_updates':e*700}))
        (self.out/'restored.json').write_text('{}')
        (self.out/'progress.json').write_text('{"update":14000}')

    def save(self):
        return b.save_pair(self.out,20,self.model,self.opt,self.identity,None,self.serializer,
                           self.rows,'a'*64,{'fixture':True},self.clock)

    def pending(self):
        return list(self.out.glob('.epoch-20.pending-*'))

    def test_real_cpu_pair_with_all_original_logs(self):
        orig={x.name:x.read_bytes() for x in self.out.iterdir()}
        doc=self.save()
        final=self.out/'epoch-20'
        self.assertEqual(set(p.name for p in final.iterdir()),{'resume-full.ckpt','native.pth','manifest.json'})
        self.assertEqual(doc,json.loads((final/'manifest.json').read_text()))
        self.assertEqual(doc['ckpt_sha256'],digest(final/'resume-full.ckpt'))
        self.assertEqual(doc['pth_sha256'],digest(final/'native.pth'))
        self.assertEqual(doc['ckpt_bytes'],(final/'resume-full.ckpt').stat().st_size)
        ck=torch.load(final/'resume-full.ckpt',map_location='cpu',weights_only=True)
        nh=torch.load(final/'native.pth',map_location='cpu',weights_only=True)
        self.assertEqual(ck['clock']['global_updates'],14000)
        self.assertEqual(ck['clock']['next_microbatch'],0)
        self.assertEqual(set(ck['rng']),{'cpu','cuda','python','numpy'})
        self.assertTrue(all(torch.equal(nh[k],t) for k,t in ck['model_full'].items()))
        self.assertEqual({int(v['step']) for v in ck['optimizer']['state'].values()},{14000})
        self.assertEqual(ck['scheduler']['last_group_lrs'],[self.opt.param_groups[0]['lr']])
        for k,v in orig.items():self.assertEqual((self.out/k).read_bytes(),v)
        snapshots={p:p.read_bytes() for p in final.iterdir()}
        with self.assertRaises(FileExistsError):self.save()
        self.assertEqual({p:p.read_bytes() for p in final.iterdir()},snapshots)
        self.assertFalse(torch.cuda.is_initialized())

    def test_non_diagnostics_block_reuse_before_pending(self):
        for name in ('epoch-20','epoch-19','epoch-20-compact.ckpt','epoch-07.pth',
                     '.epoch-20.pending-previous','checkpoint.pth','resume-full.ckpt','complete.json','manifest.json'):
            with self.subTest(name=name):
                p=self.out/name
                p.mkdir() if 'pending' in name or name in ('epoch-20','epoch-19') else p.write_bytes(b'existing')
                with self.assertRaises(FileExistsError):self.save()
                if p.is_dir():self.assertEqual(list(p.iterdir()),[]);p.rmdir()
                else:self.assertEqual(p.read_bytes(),b'existing');p.unlink()
                self.assertFalse(self.pending())

    def test_directory_or_symlink_named_log_is_not_diagnostic(self):
        for kind in ('directory','symlink'):
            p=self.out/'epoch-12-log.json';p.unlink()
            if kind=='directory':p.mkdir()
            else:p.symlink_to(self.root/'missing')
            with self.assertRaises(FileExistsError):self.save()
            self.assertFalse(self.pending())
            p.rmdir() if kind=='directory' else p.unlink()
            p.write_bytes(b'{}')

    def test_linux_publish_never_replaces_new_empty_directory(self):
        orig=b._publish_checkpoint
        def late(fd,src,dst):
            os.mkdir(dst,dir_fd=fd)
            self.new_dest=(self.out/dst).stat().st_ino
            return orig(fd,src,dst)
        with patch.object(b,'_publish_checkpoint',late), self.assertRaises(FileExistsError):self.save()
        final=self.out/'epoch-20'
        self.assertEqual(final.stat().st_ino,self.new_dest)
        self.assertEqual(list(final.iterdir()),[])
        self.assertEqual(len(self.pending()),1)
        self.assertTrue((self.pending()[0]/'manifest.json').is_file())
        self.assertFalse((self.out/'complete.json').exists())

    def test_directory_guard_blocks_two_writers_without_a_file_claim(self):
        fd=os.open(self.out,os.O_RDONLY|os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):self.save()
            self.assertFalse(self.pending())
        finally:os.close(fd)

    def test_write_failure_leaves_only_pending_and_refuses_auto_retry(self):
        real=torch.save
        def broken(obj,f):
            if f.name.endswith('native.pth'):
                f.write(b'partial fake model')
                raise OSError('injected write failure')
            real(obj,f)
        with patch.object(torch,'save',broken),self.assertRaisesRegex(OSError,'injected write failure'):
            self.save()
        self.assertFalse((self.out/'epoch-20').exists())
        self.assertFalse((self.out/'complete.json').exists())
        self.assertFalse((self.pending()[0]/'manifest.json').exists())
        self.assertTrue((self.pending()[0]/'resume-full.ckpt').is_file())
        with self.assertRaises(FileExistsError):self.save()

    def test_budget_failure_before_and_after_write_does_not_publish(self):
        self.clock['deadline']=0
        with self.assertRaisesRegex(TimeoutError,'too near cap'):self.save()
        self.assertFalse(self.pending())
        self.clock.update(deadline=time.monotonic()+120,disk_cap=1)
        with self.assertRaisesRegex(TimeoutError,'resource envelope'):self.save()
        self.assertEqual(len(self.pending()),1)
        self.assertFalse((self.out/'epoch-20').exists())
        self.assertFalse((self.pending()[0]/'manifest.json').exists())

    def test_no_renameat2_is_fail_closed(self):
        with patch.object(b.ctypes,'CDLL',return_value=SimpleNamespace()),self.assertRaisesRegex(OSError,'RENAME_NOREPLACE'):
            self.save()
        self.assertEqual(len(self.pending()),1)
        self.assertFalse((self.out/'epoch-20').exists())

    def test_complete_receipt_is_non_overwriting_but_progress_updates(self):
        p=self.out/'complete.json';p.symlink_to(self.root/'missing')
        with self.assertRaises(FileExistsError):b.tick(p,dict(success=True))
        self.assertTrue(p.is_symlink())
        b.tick(self.out/'progress.json',dict(update=1),replace=True)
        self.assertEqual(json.loads((self.out/'progress.json').read_text()),dict(update=1))

class LTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        env=os.environ['L_FROZEN_SOURCE_FIXTURE']
        d=Path(env)
        self.pins={
            'worker.py':'d544f372908b396b0b9ddb89e0d599daef304435d468bb7c2931012b786aaef8',
            'recovery.py':'54076744687ec20785c227c8a618f62c7e8c3b95e9906eb8b35525e09ffb4a6a',
            'dispatch.py':'0975b96efc1c46035c7b29797adda92cc2bbf0ab52901759100cd7537907e5a4',
            'materialize_milestone.py':'cb9c489412f50571aed0216b42cfe17bd4e17f73fc25504b376b4a8c9fa59f69',
        }
        for n,h in self.pins.items():self.assertEqual(digest(d/n),h)
        from importlib.util import spec_from_file_location,module_from_spec
        spec=spec_from_file_location('l_recovery_exact_for_cpu_test',d/'recovery.py')
        self.R=module_from_spec(spec);sys.modules[spec.name]=self.R;spec.loader.exec_module(self.R)
        self.block=self.root/'block';self.block.mkdir()
        self.finished=self.block/'published';self.finished.mkdir()
        self.rolling=self.block/'rolling';self.rolling.mkdir()
        self.identity=self.R.Identity('isolated-L-CPU-probe','b'*64,14000)
        self.payload={'update':7000,'epoch':10,'tensor':torch.arange(2)}
        teacher=self.extract(d/'worker.py','teach','save',dict(R=self.R,Path=Path,
              ctx={'rolling':str(self.rolling)},wk={'completed':7000},identity=self.identity,os=os,
              inspect_checkpoint=self.inspect))
        self.save=teacher
        self.publish=self.extract(d/'materialize_milestone.py',None,'publish',dict(os=os))
        self.accept=self.extract(d/'dispatch.py','publish_epoch','ok',
            dict(block=self.block,digest='c'*64,e=10,json=json))
        expr=next(x.value for x in ast.walk(ast.parse((d/'dispatch.py').read_text()))
                    if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='verified' for t in x.targets))
        self.settled_check=compile(ast.Expression(expr),str(d/'dispatch.py'),'eval')

    @staticmethod
    def extract(p,parent,name,ns):
        tree=ast.parse(p.read_text(),filename=str(p))
        if parent is not None:tree=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==parent)
        f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        exec(compile(ast.Module(body=[f],type_ignores=[]),str(p),'exec'),ns)
        return ns[name]

    def inspect(self,f,ctx,torch):
        # Small deterministic CPU fixture, not L training/native RNG claims.
        rec=torch.load(f,map_location='cpu',weights_only=True)
        self.assertTrue(torch.equal(rec['tensor'],self.payload['tensor']))
        return dict(identity=asdict(self.identity),cursor=dict(update=rec['update'],next_epoch=11,next_microbatch=0),
          pending_accumulation=0,state_sha256={k:'d'*64 for k in self.R.CORE_FIELDS},lrs=[1e-6],next_lrs=[1e-6])

    def test_actual_worker_inner_save_does_not_scan_logs_or_clobber(self):
        (self.block/'epoch-10-log.json').write_text('{}')
        end=self.block/'epoch-10-compact.ckpt'
        self.save(torch,end,self.payload)
        raw=end.read_bytes();self.assertTrue(torch.equal(torch.load(end,weights_only=True)['tensor'],self.payload['tensor']))
        self.assertEqual(len(list(self.rolling.glob('*.seal.json'))),1)
        with self.assertRaises(FileExistsError):self.save(torch,end,self.payload)
        self.assertEqual(end.read_bytes(),raw)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_epoch_end_link_refuses_preoccupied_destination(self):
        end=self.block/'epoch-10-compact.ckpt'
        end.write_bytes(b'preserve existing')
        with self.assertRaises(FileExistsError):self.save(torch,end,self.payload)
        self.assertEqual(end.read_bytes(),b'preserve existing')

    def test_actual_publisher_and_dispatch_reject_incomplete_normal_failure(self):
        dest=self.finished/'epoch10.ckpt'
        self.publish(torch,dest,self.payload)
        orig=dest.read_bytes()
        with self.assertRaises(FileExistsError):self.publish(torch,dest,self.payload)
        self.assertEqual(dest.read_bytes(),orig)
        # Genuine failed materialization does not make a success receipt, and
        # the dispatcher also checks the real systemd status first.
        self.assertFalse(eval(self.settled_check,dict(err=None,settled={'ExecMainStatus':'1'},check=self.accept)))
        with self.assertRaises(FileNotFoundError):self.accept({})
        progress=self.finished/'progress.jsonl'
        progress.write_text('{"kind":"NOT_COMPLETE"}\n')
        with self.assertRaises(KeyError):self.accept({})
        progress.write_text(json.dumps(dict(kind='NOT_COMPLETE',source_sha256='c'*64,epoch=10,
           ckpt_sha256='1'*64,pth_sha256='2'*64))+'\n')
        self.assertFalse(self.accept({}))

    def test_record_existing_weakness_forged_l_receipt_is_only_marker_check(self):
        p=self.finished/'progress.jsonl'
        p.write_text(json.dumps(dict(kind='CPU_MILESTONE_PUBLISH_COMPLETE',source_sha256='c'*64,epoch=10,
           ckpt_sha256='fake string',pth_sha256='fake string'))+'\n')
        # Documented current limitation, NOT a requested L code change.
        self.assertTrue(self.accept({}))
        self.assertEqual({p.name for p in self.finished.iterdir()},{'progress.jsonl'})

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
