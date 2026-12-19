import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checkpoint_contract import KEYS, WITNESS, atomic_latest, check_manifest, sha


def write_state(fd,e):
    fd.write(json.dumps({'epoch':e,'raw':{'w':[1,2]},'opt':{'moment':[.2,.3]}}).encode())


class TestCheckpointReference(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self,e,m=False,verify=lambda p:json.loads(p.read_bytes())):
        return atomic_latest(self.d,e,m,lambda f:write_state(f,e),verify)

    def test_latest_updates_milestone_keeps_original_bytes(self):
        x=self.put(1,True)
        h=sha(x)
        important=self.d/'epoch-001.ckpt'
        old_inode=x.stat().st_ino
        self.put(2)
        self.assertNotEqual(x.stat().st_ino,old_inode)
        self.assertEqual(sha(important),h)
        self.assertEqual(json.loads(x.read_bytes())['epoch'],2)

    def test_partial_write_exception_keeps_previous(self):
        x=self.put(1)
        old=sha(x)
        def emit(f):
            f.write(b'incomplete')
            raise OSError('synthetic ENOSPC')
        with self.assertRaises(OSError):
            atomic_latest(self.d,2,False,emit,lambda p:None)
        self.assertEqual(sha(x),old)
        self.assertEqual(list(self.d.glob('*.partial')),[])

    def test_parser_rejects_false_state_before_replace(self):
        x=self.put(1)
        old=sha(x)
        with self.assertRaises(ValueError):
            atomic_latest(self.d,2,False,lambda f:f.write(b'invalid'),lambda p:json.loads(p.read_bytes()))
        self.assertEqual(sha(x),old)

    def test_abrupt_exit_after_fsync_before_replace_keeps_previous(self):
        x=self.put(1)
        old=sha(x)
        program="""from checkpoint_contract import atomic_latest
from pathlib import Path
import os,sys
atomic_latest(Path(sys.argv[1]), 2, False, lambda f:f.write(b'valid-but-not-published'), lambda p:os._exit(41))
"""
        p=subprocess.run([sys.executable,'-Bc',program,str(self.d)],check=False)
        self.assertEqual(p.returncode,41)
        self.assertEqual(sha(x),old)
        self.assertEqual([p.name for p in self.d.glob('*.ckpt')],['latest.ckpt'])
        self.assertEqual(len(list(self.d.glob('*.partial'))),1)

    def test_milestone_collision_keeps_previous(self):
        x=self.put(1,True)
        old=sha(x)
        with self.assertRaises(FileExistsError):
            self.put(1,True)
        self.assertEqual(sha(x),old)
        self.assertEqual(sha(self.d/'epoch-001.ckpt'),old)

    def synthetic_witness(self):
        # Deliberately synthetic: never usable as a real gate input.
        for file in ('spec.json','fit.py','cfg.json','latest.ckpt'):
            (self.d/file).write_text(file)
        def record(file):
            return {'path':file,'sha256':sha(self.d/file)}
        f={k:'a'*64 for k in KEYS}
        c=dict(epoch=1,optimizer_updates=12,scheduler_cursor=12,next_epoch=2,next_microbatch=0)
        return dict(schema=WITNESS,task_id='x',synthetic=True,kind='detector_training',
            queue_spec=record('spec.json'),sources=[record('fit.py')],configuration=[record('cfg.json')],
            save=dict(cadence='completed_epoch',same_filesystem_atomic=True,file_fsync=True,directory_fsync=True,
             marked_epochs=[1],last_preserved_on_fault=True,milestone_no_overwrite=True,fingerprint=f,pid=123,
             checkpoint_manifest=record('latest.ckpt'),counters=c,accumulation_boundary_resolved=True,
             expected_next_lr_by_group={'head':.03}),
            cold_restore=dict(separate_process=True,pid=124,same_trainer_entry=True,fingerprint=f,
                 restored_counters=c,observed_first_lr_by_group={'head':.03},successful_probe_optimizer_delta=1,
                 inference_export_separate=True,source_parent_unchanged=True,checkpoint_sha256=record('latest.ckpt')['sha256']))

    def test_synthetic_not_accepted_as_actual(self):
        with self.assertRaises(ValueError):
            check_manifest(self.d,self.synthetic_witness(),'x')

    def test_missing_optim_or_resume_mismatch_rejected(self):
        fake=self.synthetic_witness()
        fake['synthetic']=False # in-memory structural contract control, not evidence
        self.assertEqual(check_manifest(self.d,fake,'x')['outcome'],'STRUCTURAL_ADMISSION_WITNESS_VERIFIED')
        fake['cold_restore']['observed_first_lr_by_group']['head']=.031
        with self.assertRaisesRegex(ValueError,'learning rate'):
            check_manifest(self.d,fake,'x')
        del fake['save']['fingerprint']['optimizer']
        with self.assertRaisesRegex(ValueError,'incomplete'):
            check_manifest(self.d,fake,'x')

    def test_bound_changed_source_rejected(self):
        fake=self.synthetic_witness();fake['synthetic']=False
        (self.d/'fit.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'bound local file'):
            check_manifest(self.d,fake,'x')


if __name__=='__main__':unittest.main(verbosity=2)
