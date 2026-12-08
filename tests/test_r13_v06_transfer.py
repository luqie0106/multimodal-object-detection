"""CPU boundary checks for the deferred V06 exporter; never initialize CUDA."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r13_v06_transfer as target


class TransferBoundaryTests(unittest.TestCase):
    def test_export_uses_dedicated_root_and_restores_on_failure(self):
        import r4b_collect_candidates as c
        _,expected=target.production()
        before=dict(c.WEIGHTS);root_before=c.candidate_root
        a=SimpleNamespace(r0_checkpoint=Path('r0.pt'),b2long_checkpoint=Path('b2.pt'),
            r1_checkpoint=Path('r1.pt'),rt_run='full',dataset=Path('train'),
            rt_training_exit=Path('exit'),output=Path('/tmp/r13-test-export'),stop_file=None)
        def collect(scope,name,dataset,output,device,stop_file,recipe):
            self.assertEqual(scope,'holdout')
            self.assertEqual(c.candidate_root(output,recipe),a.output/'candidates')
            self.assertEqual(c.WEIGHTS['r1_full'][1],expected['r1_full'])
            raise RuntimeError('planned boundary stop before CUDA')
        with patch('r8_f3.checked_full',side_effect=lambda p,f:(expected[f],'marker')), \
             patch('r7_f2_runtime.completed_checkpoint',return_value=(expected['r1_full'],'marker')), \
             patch('r10_joint_submission.rt_checkpoint',return_value={'checkpoint_sha256':expected['RTfull']}), \
             patch.object(c,'collect_channel',side_effect=collect):
            with self.assertRaisesRegex(RuntimeError,'planned boundary'):
                target.export(a)
        self.assertEqual(c.WEIGHTS,before)
        self.assertIs(c.candidate_root,root_before)

    def test_replay_rejects_test_scope_before_reading_candidates(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);report=root/'report.json';report.write_text(json.dumps({'scope':'test'}))
            mapping={c:{'cache':'never-read.json.gz','report':str(report)} for c in [*target.FULL,'RTfull']}
            path=root/'map.json';path.write_text(json.dumps(mapping))
            with patch.object(target,'load',return_value={'members':{c:[] for c in ['a1024','a1152','a1024_flip','b1152','b1024_flip']}}), \
                 patch.object(target,'read_rows',side_effect=AssertionError('candidate bytes must not be read')):
                with self.assertRaisesRegex(ValueError,'Wrong scope'):
                    target.replay(path,root/'out')


if __name__=='__main__':unittest.main()
