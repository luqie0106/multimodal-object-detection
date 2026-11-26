import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import r8_e0
import r8_yolo26_eval as y26
from e05_competition_eval import Box, CLASSES
from r4b_collect_candidates import digest


class Yolo26EvalTests(unittest.TestCase):
    def test_report_requires_exact_holdout_inference_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'candidates.json.gz'
            cache.write_bytes(b'candidate-cache-for-provenance-test')
            report = root / 'report.json'
            stems = ['h001', 'h002']
            report.write_text(json.dumps({
                'protocol': y26.PROTOCOL, 'candidate_name': 'trial-a', 'scope': 'holdout',
                'preview': False, 'images': 2, 'image_stems': stems,
                'classes': list(CLASSES), 'candidate_sha256': digest(cache),
                'checkpoint_sha256': 'a' * 64, 'nms': True, 'head': 'one2many',
                'prediction_options': y26.OPTIONS,
                'mapping_audit': {'passed': True, 'image_count': 2, 'box_count': 3},
            }))
            identity = y26.validate_report(cache, report, stems, 'trial-a', 'a' * 64)
            self.assertEqual(identity['head'], 'one2many')
            report_data = json.loads(report.read_text())
            report_data['preview'] = True
            report.write_text(json.dumps(report_data))
            with self.assertRaises(ValueError):
                y26.validate_report(cache, report, stems, 'trial-a', 'a' * 64)

    def test_inspect_marker_and_command_are_cpu_owned_and_identity_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            run = repo / 'runs/rgbdt/trial-a'
            run.mkdir(parents=True)
            (run / 'r8_yolo26_complete.json').write_text(json.dumps(
                {'run': 'trial-a', 'initial_weights_sha256': 'b' * 64,
                 'planned_epochs': 100, 'completed_epochs': 100,
                 'checkpoint_sha256': 'c' * 64}))
            seen = {}

            marker = json.loads((run / 'r8_yolo26_complete.json').read_text())

            def runner(cmd, **kwargs):
                seen['cmd'] = cmd
                seen['kwargs'] = kwargs
                return SimpleNamespace(returncode=0,
                                       stdout='R8_YOLO26_CHECKPOINT ' + json.dumps(marker), stderr='')

            result = y26.inspect_run('trial-a', 'b' * 64, repo=repo, runner=runner)
            self.assertIn('inspect', result['inspect_command'])
            self.assertIn('--weights-sha256', seen['cmd'])
            self.assertIn('--complete', seen['cmd'])
            self.assertEqual(seen['kwargs']['cwd'], repo)

    def test_reused_e0_scorer_and_four_fusion_cases(self):
        truth = {'x': [Box(0, (.5, .5, .2, .2), 1.)]}
        rows = {'x': [Box(0, (.5, .5, .2, .2), .9)]}
        cases = r8_e0.fusion_cases(['x'], ['r0_1024'], [1], {'r0_1024': rows}, rows)
        self.assertEqual(set(cases), {'F1', *r8_e0.VARIANTS})
        score = r8_e0.metrics(truth, cases['F1'])
        # This calls the production competition scorer through E0.metrics.
        self.assertGreater(score['mAP50-95'], 0.)


if __name__ == '__main__':
    unittest.main()
