import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e05_competition_eval import Box
import r10_joint_submission as app


class JointTests(unittest.TestCase):
    def test_original_views_feed_fusion_and_manifest_tamper_fails(self):
        """A pre-fused F3 top100 must never replace its twelve raw views."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / 'F3'; base_dir.mkdir()
            (base_dir / 'submission_manifest.json').write_text('{}')
            a = SimpleNamespace(result_dir=root / 'joint', f3_result=base_dir,
                                rt_kind='1400', rt_run='frozen', stop_file=None)
            stems = [f'image{i:04}' for i in range(1000)]
            rows = [{'channel': f'view{i}', 'weight': 1} for i in range(12)]
            box = Box(0, (.5, .5, .1, .1), .9)
            banks = {r['channel']: {s: [box] for s in stems} for r in rows}
            rt = {s: [box, box] for s in stems}
            identity = {'protocol': 'synthetic', 'images': 1000, 'policy': dict(app.POLICY)}
            base = ({'archive_sha256': 'base'}, banks, stems, stems, 'image_hash')
            with (patch.object(app, 'rt_checkpoint', return_value={}),
                  patch.object(app, 'baseline', return_value=base),
                  patch.object(app, 'candidates', return_value=({}, rt)),
                  patch.object(app.f3, 'registration', return_value={'variants': {'F3': {'members': rows}}}),
                  patch.object(app, 'identity', return_value=identity),
                  patch.object(app, 'fuse_rows', return_value=[box]) as fused):
                app.pack(a)
                self.assertEqual(len(fused.call_args.args[0]), 12)
                self.assertEqual(fused.call_args.kwargs, {'rt_weight': 4, 'nms_iou': .7})
                self.assertEqual(app.verify(a)['boxes'], 1000)
                p = a.result_dir / 'submission_manifest.json'
                manifest = json.loads(p.read_bytes()); manifest['policy']['rt_weight'] = 8
                p.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'policy'):
                    app.verify(a)

    def test_existing_cache_reuses_without_cuda(self):
        with TemporaryDirectory() as tmp:
            a = SimpleNamespace(rt_cache=Path(tmp))
            with (patch.object(app, 'preflight', return_value={}),
                  patch.object(app, 'baseline', return_value=({}, {}, [], [], 'hash')),
                  patch.object(app, 'candidates', return_value=({}, {})) as checked):
                app.collect(a)
                checked.assert_called_once()

    def test_rt1400_run_identity_rejects_full(self):
        a = SimpleNamespace(rt_kind='1400', rt_run='mmd-r10-rtdetr-full-other')
        with self.assertRaisesRegex(ValueError, 'frozen'):
            app.rt_checkpoint(a)

    def test_project_archive_contains_local_runtime_and_full_recipe(self):
        with TemporaryDirectory() as tmp:
            a = SimpleNamespace(result_dir=Path(tmp), rt_kind='full')
            for name in ('submission_manifest.json', 'test_ids.json'):
                (a.result_dir / name).write_text('{}')
            with patch.object(app, 'verify', return_value={}):
                app.project(a)
            from zipfile import ZipFile
            with ZipFile(a.result_dir / 'project_version.zip') as z:
                prefix = app.version(a) + '/'
                self.assertIn(prefix + 'mmd_r10_rtdetr_full.json', z.namelist())
                self.assertIn(prefix + 'ultralytics/models/rtdetr/train.py', z.namelist())


if __name__ == '__main__':
    unittest.main()
