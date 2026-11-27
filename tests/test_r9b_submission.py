import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from e05_competition_eval import Box
from postproc_eval import fuse, submit
from r9_cpu.wbf_trace import trace, to_box, cluster_score
import r9b_submission as app
from r9b_fusion import fuse_rows
from tests.test_r8_rt_submission import RTSubmissionTests


class R9BTests(unittest.TestCase):
    def test_recipe_freezes_f2_members_nms_and_weight(self):
        for filename, expected in [('mmd_r9b_default.json', 1), ('mmd_r9b_enhanced.json', 4)]:
            a = SimpleNamespace(recipe=Path(filename))
            self.assertEqual(app.recipe(a)['rt_weight'], expected)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.json'
            d = json.loads(Path('mmd_r9b_default.json').read_bytes())
            for key, value in [('rt_weight', 2), ('rt_nms_iou', .75), ('rt_pre_fusion_top_k', 100)]:
                changed = dict(d); changed[key] = value
                p.write_text(json.dumps(changed))
                with self.assertRaises(ValueError): app.recipe(SimpleNamespace(recipe=p))

    def test_checkpoint_must_remain_rt1400_not_full_or_other_epoch(self):
        a = SimpleNamespace(recipe=Path('mmd_r9b_default.json'))
        with patch.object(app.old, 'rt_checkpoint', return_value={'checkpoint_sha256': 'different'}):
            with self.assertRaisesRegex(ValueError, 'original RT-1400'): app.checked(a)

    def test_nms_removes_same_class_queries_before_fusion_and_does_not_cap(self):
        a = Box(0, (.5, .5, .2, .2), .9)
        b = Box(1, a.xywh, .8)
        with patch('r9b_fusion.fuse', wraps=fuse) as f:
            fuse_rows([[a]], [1], [a, a, b], rt_weight=4)
        self.assertEqual(len(f.call_args.args[0][-1]), 2)
        self.assertEqual(f.call_args.args[2], [1, 4])
        rows = [Box(0, (.001 + i * .009, .5, .001, .001), .8) for i in range(110)]
        with patch('r9b_fusion.fuse', wraps=fuse) as f:
            result = fuse_rows([[]], [1], rows)
        self.assertEqual(len(f.call_args.args[0][-1]), 110)
        self.assertLessEqual(len(result), 100)

    def test_trace_raw_geometry_and_score_equal_library_on_synthetic_clusters(self):
        a = Box(0, (.5, .5, .2, .2), .9)
        b = Box(0, (.505, .5, .2, .2), .8)
        clusters, weights = trace([[a], [b]], [1, 1])
        rows = clusters[0]['rows']
        geometry = (rows[:, 1, None] * rows[:, 4:]).sum(0) / rows[:, 1].sum()
        value = to_box(0, geometry, cluster_score(rows, weights))
        control = submit(fuse([[a], [b]], .75), 0)[0]
        self.assertTrue(np.allclose(value.xywh, control.xywh, atol=1e-6))
        self.assertAlmostEqual(value.confidence, control.confidence, places=6)

    def test_synthetic_1000_pack_verify_project_and_tamper(self):
        # All images/IDs/candidates below are synthetic; no real Test1000 reads.
        with TemporaryDirectory() as tmp:
            a, checked = RTSubmissionTests().fixture(Path(tmp))
            a.recipe = Path('mmd_r9b_default.json').resolve()
            checked['checkpoint_sha256'] = app.RT_SHA
            p = a.rt_cache / 'report.json'
            report = json.loads(p.read_bytes()); report['checkpoint_sha256'] = app.RT_SHA
            p.write_text(json.dumps(report))
            with patch.object(app.old, 'rt_checkpoint', return_value=checked):
                app.preflight(a)
                # Existing validated raw cache must never instantiate a model.
                with patch('r7_rtdetr.collect', side_effect=AssertionError('Unexpected inference')):
                    app.collect(a)
                app.pack(a)
                result = app.verify(a)
                self.assertEqual(result['images'], 1000)
                self.assertEqual(result['recipe']['baseline'], 'F2-replace')
                app.project(a)
                app.project(a)
                self.assertTrue((a.result_dir / 'project_version.zip').is_file())
                original_dir = a.result_dir
                a.recipe = Path('mmd_r9b_enhanced.json').resolve()
                a.result_dir = Path(tmp) / 'enhanced'
                app.pack(a)
                self.assertEqual(app.verify(a)['recipe']['rt_weight'], 4)
                a.recipe = Path('mmd_r9b_default.json').resolve()
                a.result_dir = original_dir
                data = json.loads((a.result_dir / 'submission_manifest.json').read_bytes())
                data['recipe']['rt_weight'] = 4
                (a.result_dir / 'submission_manifest.json').write_text(json.dumps(data))
                with self.assertRaises(ValueError): app.verify(a)

    def test_launcher_keeps_gpu_branch_and_cpu_recovery_separate(self):
        source = Path('run_mmd_r9b_submit_windows.ps1').read_text()
        self.assertIn("if($Kind -eq 'Start'){Stage 'collect'}", source)
        self.assertIn("'^MMD[-_]'", source)
        self.assertIn("'Local\\MMD-R5A-GPU'", source)
        self.assertIn('-StdoutPath "$log/stdout.log" -StderrPath "$log/stderr.log"', source)
        self.assertIn('Set-Content "$job/exit_code.txt"', source)
        self.assertIn('New-ScheduledTaskAction', source)


if __name__ == '__main__':
    unittest.main()
