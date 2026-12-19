"""CPU fixture around the real #205 epoch writer, reader and cold restore."""
import ctypes
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import torch
import b50_continue as b
import b_epoch_readback as R
from b_day_window import FROZEN_WINDOW,decision,ts
import test_owner_epoch_hold as O
import test_rolling_checkpoint_cpu as C
import test_day_window as D


def actual_darwin_rename(fd,staged,final,flag):
    # Test filesystem adapter only. Exercise macOS's true atomic NOREPLACE and
    # EXCHANGE on the local disk; leave the Linux production syscall untouched.
    f=ctypes.CDLL(None,use_errno=True).renameatx_np
    f.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint)
    f.restype=ctypes.c_int
    if f(fd,os.fsencode(staged),fd,os.fsencode(final),{1:0x4,2:0x2}[flag]):
        e=ctypes.get_errno();raise OSError(e,os.strerror(e),final)

class RealSidecarTests(unittest.TestCase):
    setUp=O.OwnerEpochTests.setUp
    dumps=O.OwnerEpochTests.dumps
    job=O.OwnerEpochTests.job
    close=O.OwnerEpochTests.close

    def boot(self,name='a',prior=10):
        ctl,p,out=self.job(prior,name,day_window=FROZEN_WINDOW)
        rec=decision(p,prior+1,phase_remaining=7329.607555615003,now=1797671307.8290493)
        b.tick(out/'restored.json',dict(prior_epoch=prior,global_update=prior*700))
        b.tick(out/'progress.json',dict(epoch=prior+1,update=prior*700+1),replace=True)
        seen={}
        b._write_day_admission(out,rec,seen)
        self.assertEqual(sorted(x.name for x in out.iterdir()),
                         ['first-epoch-admission.json','progress.json','restored.json'])
        return ctl,p,out,seen

    def next_admission(self,p,out,owned,after,latest):
        b.tick(out/f'epoch-{after:02d}-log.json',dict(epoch=after,global_updates=after*700,latest_sha256=latest['sha256']))
        rec=decision(p,after+1,observed=620.,phase_remaining=6600,now=ts(17))
        b._write_day_admission(out,rec,owned,completed_epoch=after)

    def writer(self,ctl,p,out,owned,epoch,older=None,*,full=False,external=True,fail=None):
        b._before_day_epoch(out,owned,previous=older)
        for v in self.opt.state.values():v['step'].fill_(epoch*700-1)
        O.step(self.model,self.opt,epoch*700-1)
        if external:
            base=self.home/'reader-fixture-parent.pt'
            if not base.exists():torch.save(dict(initial=self.initial,model=self.base_meta),base)
        def independent(x,w):
            if fail is not None:return fail(x,w)
            if external:
                g=self.home/f'independent-{owned["first-epoch-admission.json"][1]}-e{epoch:02d}.json'
                q=g.with_suffix('.contract')
                q.write_text(json.dumps(dict(base=str(base),receipt=str(g),staged=str(x),witness=w,permit=p,
                                               transform=self.transform)))
                subprocess.run([sys.executable,'-Bu',__file__,'read-one',str(q)],check=True,timeout=20)
                rv=json.loads(g.read_text())
            else:
                rv=R.verify_checkpoint(torch,x,w,p,self.initial,self.base_meta,self.rows,self.transform,require_cuda=False)
            rv['fit_invocation']='lab-cpu-'+p['run_token']
            b.tick(ctl.dir/'verified'/f'epoch-{epoch:02d}.json',rv)
            return rv
        return b.save_rolling(out,epoch,self.model,self.opt,self.ident,O.rs,self.rows,
                 p['prior_checkpoint_sha256'],self.check,full=full,expected=older,cuda=False,
                 independent=independent,day_admission=owned)

    def test_exact_initial_three_files_then_real_two_independent_reads(self):
        ctl,p,out,owned=self.boot()
        with self.assertRaisesRegex(FileExistsError,'first-epoch-admission'):
            # Old caller without attestation reproduces the true #205 refusal.
            b._before_day_epoch(out,{})
        a=self.writer(ctl,p,out,owned,11)
        self.assertEqual(a['independent']['absolute_update'],7700)
        self.next_admission(p,out,owned,11,a)
        c=self.writer(ctl,p,out,owned,12,a)
        self.assertEqual(c['independent']['absolute_update'],8400)
        self.assertEqual(b.sha(out/'latest.ckpt'),c['sha256'])
        self.assertNotEqual(a['sha256'],c['sha256'])

    def test_tampered_or_foreign_same_name_sidecar_and_no_wide_whitelist(self):
        ctl,p,out,owned=self.boot()
        a=self.writer(ctl,p,out,owned,11,external=False)
        name=out/'epoch-11-next-admission.json'
        # Exact name alone is not enough.
        name.write_text('{"from":"stray process"}')
        with self.assertRaisesRegex(FileExistsError,'next-admission'):
            b._before_day_epoch(out,owned,previous=a)
        name.unlink()
        self.next_admission(p,out,owned,11,a)
        # Same bytes, different inode -> fail closed before the next update.
        cp=name.read_bytes();tmp=out/'tmp-replacement';tmp.write_bytes(cp);tmp.replace(name)
        with self.assertRaisesRegex(FileExistsError,'replaced'):
            self.writer(ctl,p,out,owned,12,a,external=False)
        self.assertEqual(b.sha(out/'latest.ckpt'),a['sha256'])

    def test_unrelated_checkpoint_pending_and_symlink_are_rejected(self):
        ctl,p,out,owned=self.boot()
        a=self.writer(ctl,p,out,owned,11,external=False)
        for n in ('extra.json','epoch-12','resume-full.ckpt','.latest-12-unowned.part'):
            q=out/n
            if n=='epoch-12':q.mkdir()
            else:q.write_bytes(b'prior artifact')
            with self.assertRaises(FileExistsError):b._before_day_epoch(out,owned,previous=a)
            q.rmdir() if q.is_dir() else q.unlink()
        pin=out/'first-epoch-admission.json';pin.unlink()
        with self.assertRaises(FileNotFoundError):b._before_day_epoch(out,owned,previous=a)
        fake=self.home/'symlink-target';fake.write_bytes(b'{}');pin.symlink_to(fake)
        with self.assertRaises(OSError):b._before_day_epoch(out,owned,previous=a)
        self.assertEqual(a['sha256'],b.sha(out/'latest.ckpt'))

    def test_new_metadata_collision_during_reader_leaves_old_reopen_and_next_update(self):
        ctl,p,out,owned=self.boot()
        a=self.writer(ctl,p,out,owned,11,external=False)
        self.next_admission(p,out,owned,11,a)
        def blocked(x,w):
            v=R.verify_checkpoint(torch,x,w,p,self.initial,self.base_meta,self.rows,self.transform,require_cuda=False)
            (out/'unowned-during-reader.json').write_text('{}')
            return v
        with self.assertRaisesRegex(FileExistsError,'unowned-during'):
            self.writer(ctl,p,out,owned,12,a,external=False,fail=blocked)
        self.assertEqual(a['sha256'],b.sha(out/'latest.ckpt'))
        from_=self.close(ctl,p,out,a,'ENGINEERING_OR_RESOURCE_STOP')
        _,p2,_,_=self.boot('resume',11)
        r=self.home/'cold-resume-receipt.json'
        contract=self.home/'cold-fixture.json'
        contract.write_text(json.dumps(dict(base=str(self.base.parent),root=str(self.home),ident=self.ident,
                                         permit=p2,source=from_,receipt=str(r))))
        subprocess.run([sys.executable,'-Bu',O.__file__,'cold-read',str(contract)],check=True,timeout=20)
        z=json.loads(r.read_text())
        self.assertEqual(z['prior'],a['sha256'])
        self.assertEqual(z['step']['update'],7701)
        self.assertEqual(z['ages'],[7701.,7701.])
        self.assertEqual(z['next'],b.order_digest(self.rows,12))

    def test_day_admission_applies_to_terminal_pair_and_never_overwrites(self):
        ctl,p,out,owned=self.boot('final',19)
        r=self.writer(ctl,p,out,owned,20,full=True,external=False)
        d=b.save_pair(out,20,self.model,self.opt,self.ident,None,O.rs,self.rows,p['prior_checkpoint_sha256'],{},self.check,
                      rolling=r,day_admission=owned)
        ix=out/'epoch-20'/'resume-full.ckpt'
        self.assertTrue(os.path.samefile(ix,out/'latest.ckpt'))
        self.assertEqual(b.sha(ix),d['ckpt_sha256'])
        with self.assertRaises(FileExistsError):
            b.save_pair(out,20,self.model,self.opt,self.ident,None,O.rs,self.rows,p['prior_checkpoint_sha256'],{},self.check,
                        rolling=r,day_admission=owned)
        self.assertEqual(b.sha(ix),d['ckpt_sha256'])


def read_one(p):
    d=json.loads(Path(p).read_text())
    root=torch.load(d['base'],map_location='cpu',weights_only=True)
    ret=R.verify_checkpoint(torch,Path(d['staged']),d['witness'],d['permit'],root['initial'],root['model'],
                           [{'id':i} for i in range(1400)],d['transform'],require_cuda=False)
    b.tick(Path(d['receipt']),ret)

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1)
    if len(sys.argv)==3 and sys.argv[1]=='read-one':
        read_one(sys.argv[2]);raise SystemExit(0)
    from contextlib import nullcontext
    a=patch.object(b,'_rename_flags',actual_darwin_rename) if sys.platform=='darwin' else nullcontext()
    with a:
        t=unittest.TestLoader()
        u=unittest.TestSuite([t.loadTestsFromTestCase(RealSidecarTests),t.loadTestsFromModule(O),
                              t.loadTestsFromModule(C),t.loadTestsFromModule(D)])
        outcome=unittest.TextTestRunner(verbosity=2).run(u)
    raise SystemExit(not outcome.wasSuccessful())
