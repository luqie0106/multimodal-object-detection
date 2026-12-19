"""Cold fixture exercises actual Torch IO/AdamW and independent reader, not W training."""
import json, os, subprocess, tempfile, time, unittest
from pathlib import Path
from unittest import mock

import torch
import fit
import rolling as R
from geometry import HW, sha

class RollingCold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        cls.sizes=[56,109,131,229,6,5]

    def make_payload(self,n):
        params={f'w{i}':torch.nn.Parameter(torch.arange(35,dtype=torch.float32)/50) for i in range(536)}
        names=list(params)
        groups=[]
        for count,lr in zip(self.sizes,R.SCOPE['lr_group_max']):
            k=sum(map(len,groups));groups.append(names[k:k+count])
        opt=torch.optim.AdamW([dict(params=[params[k] for k in keys],lr=lr)
                               for keys,lr in zip(groups,R.SCOPE['lr_group_max'])],foreach=False)
        for p in params.values():p.grad=torch.full_like(p,.2)
        opt.step()
        for o in opt.state.values():o['step'].fill_(n)
        state={k:p.detach().clone() for k,p in params.items()}
        return dict(model=state,ema=dict(module=state,updates=n),adamw=opt.state_dict(),
                    next_update=n,images=n,canvas=list(HW),parent_sha256=R.SCOPE['parent_sha256'],
                    config_sha256='test-fixture-config-not-W',contract_sha256=sha(R.BASE/'contract.json'),
                    base_lr=R.SCOPE['lr_group_max'],sampler_seed=46,next_epoch=n//1400,param_groups=groups,
                    rng=dict(python=(),numpy={},torch_cpu=torch.get_rng_state(),
                             torch_cuda=[torch.zeros(1,dtype=torch.uint8)]))

    def test_process_read_timeout_and_same_boundary_reentry(self):
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'checkpoints';dest.mkdir()
            e1,e2=self.make_payload(1400),self.make_payload(2800)
            base=R.seal(torch,dest,e1,'a'*32)
            pointer=(dest/'latest.json').read_bytes()
            with mock.patch.object(R.subprocess,'run',side_effect=subprocess.TimeoutExpired('reader',1)):
                with self.assertRaises(subprocess.TimeoutExpired):R.seal(torch,dest,e2,'b'*32)
            self.assertEqual((dest/'latest.json').read_bytes(),pointer)
            c=dest/(R.attempt_stem(2800,'b'*32)+'.candidate')
            self.assertTrue(c.is_file())
            self.assertEqual(R.check(dest/base['path'])['sha256'],base['sha256'])
            # A leftover pointer temp likewise never controls recovery.
            (dest/'latest.json.pending-dead-same-step').write_text('{cut')
            good=R.seal(torch,dest,e2,'c'*32)
            self.assertEqual(R.check(dest/good['path'])['next_update'],2800)
            self.assertEqual(json.loads((dest/'latest.json').read_bytes())['attempt'],'c'*32)
            self.assertTrue(c.is_file())

    def test_verified_candidate_pointer_failure_prior_intact(self):
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/'checkpoints';dest.mkdir()
            e1,e2=self.make_payload(1400),self.make_payload(2800)
            base=R.seal(torch,dest,e1,'d'*32)
            real=R.publish
            def broken(path,z,replace=False):
                if replace:
                    (dest/'latest.json.pending-sim-crash').write_text('{cut')
                    raise OSError('injected failure before atomic replacement')
                return real(path,z,replace)
            with mock.patch.object(R,'publish',side_effect=broken):
                with self.assertRaises(OSError):R.seal(torch,dest,e2,'e'*32)
            orphan=dest/(R.attempt_stem(2800,'e'*32)+'.pth')
            self.assertTrue(orphan.is_file())
            self.assertEqual(json.loads((dest/'latest.json').read_bytes())['sha256'],base['sha256'])
            self.assertEqual(R.check(dest/base['path'])['sha256'],base['sha256'])
            next_=R.seal(torch,dest,e2,'f'*32)
            self.assertNotEqual(next_['path'],orphan.name)
            self.assertEqual(R.check(dest/next_['path'])['next_update'],2800)
            self.assertTrue(orphan.is_file())

    def test_disk_ceiling_and_nonfinite_permit_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'old.candidate').write_bytes(b'x'*17)
            with self.assertRaises(OSError):R.check_room(root,cap=R.DISK_MARGIN+17+49,estimate=50)
            self.assertEqual(R.check_room(root,cap=R.DISK_MARGIN+17+50,estimate=50),17)
        for val in (float('nan'),float('inf'),-float('inf'),True,'999'):
            with self.subTest(val=val), self.assertRaises(ValueError):
                fit.finite_wall_deadline({'wall_deadline_utc_s':val})
        self.assertGreater(fit.finite_wall_deadline({'wall_deadline_utc_s':time.time()+60}),time.time())

    def test_tied_group_sizes_cannot_hide_permuted_adam_member(self):
        d=self.make_payload(1400)
        groups=[g[:] for g in d['param_groups']]
        groups[0][0],groups[0][1]=groups[0][1],groups[0][0]
        live=mock.Mock()
        with self.assertRaises(AssertionError):fit.restore_adamw(live,groups,d)
        live.load_state_dict.assert_not_called()
        fit.restore_adamw(live,d['param_groups'],d)
        live.load_state_dict.assert_called_once_with(d['adamw'])

if __name__=='__main__':
    unittest.main(verbosity=2)
