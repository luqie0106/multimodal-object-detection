"""Local CPU/filesystem regression; no torch or live project writes."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent))
import runtime as R
import continuation as C


class ColdSafety(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='h2x-e25-cold-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name,value in (('ART',self.root),('OUT',self.root),('ACT',None)):
            m=mock.patch.object(R,name,value);m.start();self.addCleanup(m.stop)

    def prepare(self,epoch,blob):
        ck=R.ART/f'epoch-{epoch:02d}.pending'
        ck.write_bytes(blob)
        dg=R.sha(ck)
        r=R.ART/f'epoch-{epoch:02d}.reader.json'
        R.publish(r,dict(status='PASS',checkpoint_sha256=dg,pid=os.getpid()+1,
            optimizer_steps=epoch*700,bytes=len(blob),cuda_initialized=False))
        return ck,r,dg

    def test_checkpoint_latest_only_after_independent_readback(self):
        a,r,d=self.prepare(11,b'certified first')
        C.promote_verified(a,r,7700,d)
        prev=(R.ART/'latest.ckpt').stat().st_ino
        a,r,d=self.prepare(12,b'next pending')
        with self.assertRaises(RuntimeError):C.promote_verified(a,r,8400,'f'*64)
        self.assertEqual((R.ART/'latest.ckpt').stat().st_ino,prev)
        self.assertEqual((R.ART/'latest.ckpt').read_bytes(),b'certified first')
        self.assertNotIn('epoch-12.ckpt',[p.name for p in R.ART.glob('*.ckpt')])

    def test_failed_pointer_replace_preserves_prior_and_validated_epoch(self):
        a,r,d=self.prepare(11,b'durable old');C.promote_verified(a,r,7700,d)
        a,r,d=self.prepare(12,b'durable sealed')
        with mock.patch.object(C.os,'replace',side_effect=OSError('fixture power loss')):
            with self.assertRaises(OSError):C.promote_verified(a,r,8400,d)
        self.assertEqual((R.ART/'latest.ckpt').read_bytes(),b'durable old')
        self.assertEqual((R.ART/'epoch-12.ckpt').read_bytes(),b'durable sealed')
        self.assertEqual([x['optimizer_steps'] for x in R.evidence()],[7700,8400])

    def test_three_commits_roll_only_own_prior_boundaries(self):
        (R.ART/'epoch-10.ckpt').write_bytes(b'fixed parent fixture')
        for ep in (11,12,13):
            a,r,d=self.prepare(ep,bytes([ep]));C.promote_verified(a,r,ep*700,d)
        self.assertEqual((R.ART/'latest.ckpt').stat().st_ino,(R.ART/'epoch-13.ckpt').stat().st_ino)
        self.assertTrue((R.ART/'epoch-10.ckpt').is_file())
        self.assertTrue((R.ART/'epoch-12.ckpt').is_file())
        self.assertFalse((R.ART/'epoch-11.ckpt').is_file())
        self.assertTrue((R.ART/'epoch-11.reader.json').is_file())

    def test_actual_h600_and_e10_scheduler_receipt(self):
        p=HERE/'e10-final-reader.json';t=HERE/'e10-terminal.json'
        self.assertEqual(R.sha(p),R.PREVIOUS_READER)
        self.assertEqual(R.sha(t),R.PREVIOUS_TERM)
        a=json.loads(p.read_text());z=json.loads(t.read_text())
        self.assertEqual(a['optimizer_steps'],R.START_STEP)
        self.assertEqual(a['optimizer_slots'],543)
        self.assertEqual(a['checkpoint_sha256'],R.INIT_SHA)
        self.assertEqual(z['export_terminal']['raw_sha256'],R.PREVIOUS_BANK)
        self.assertEqual(a['sampler'],C.A.sampler(None,R.START_STEP))
        self.assertEqual(a['next_lr'],[v*C.A.lr_scale(R.START_STEP) for v in a['scheduler']['base_lrs']])
        self.assertEqual(C.A.COSINE_TARGET,35000)
        self.assertAlmostEqual(sum(C.A.lr_scale(x)*.0003 for x in range(R.START_STEP,R.TARGET)),
                               2.453549862,9)

    def test_elapsed_and_absolute_window_each_cap_remaining(self):
        with mock.patch.object(R,'ACT',{'window_unix':{'stop':1200}}), \
             mock.patch.object(R,'dead',return_value=520), \
             mock.patch.object(R.time,'monotonic',return_value=400), \
             mock.patch.object(R.time,'time',return_value=1000) as wall:
            self.assertEqual(R.remaining(),120)
            wall.return_value=1167
            self.assertEqual(R.remaining(),9)
            wall.return_value=1201
            self.assertLess(R.remaining(),0)

    def test_cold_only_has_no_gpu_spec_and_old_release_invalid(self):
        with self.assertRaises(RuntimeError):R.spec('a'*64)
        with self.assertRaises(FileNotFoundError):R.activate('a'*64,'b'*64)
        f=R.OUT/'owner-release.json'
        R.publish(f,dict(approval='Sentinel_13eff4a5551c8191adfb26ca25ec96ef',ready_sha256='a'*64,
            initial_sha256=R.INIT_SHA,target_optimizer_steps=R.TARGET,gpu_seconds=8100,
            window_unix=dict(start=1,prefer=2,stop=3)))
        with self.assertRaises(RuntimeError):R.activate('a'*64,R.sha(f))
        self.assertIsNone(R.ACT)


if __name__=='__main__':unittest.main(verbosity=2)
