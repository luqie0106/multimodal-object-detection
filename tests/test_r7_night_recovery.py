import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r7_f2_runtime as f2
import r7_night_recovery as recovery


class Tensor:
    def __init__(self, dtype='float32', finite=True):
        self.dtype, self.finite = dtype, finite

    def is_floating_point(self):
        return True


class RecoveryTests(unittest.TestCase):
    def test_completed_r1_rejects_bad_precision_nonfinite_or_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'job-20261125-223518'
            stage = source / 'r1-full/train-attempt-1'
            stage.mkdir(parents=True)
            for p in (source / 'r1-full/exit_code.txt', stage / 'exit_code.txt'):
                p.write_text('0')
            checkpoint = root / 'mmd-r7-r1-full-20261125-223518-r1-train/weights/last.pt'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'checkpoint')
            state = Tensor()
            saved = {'epoch':149, 'optimizer_updates':19091, 'updates':19104,
                     'ema':SimpleNamespace(state_dict=lambda: {'w':state}),
                     'optimizer':{'state':{0:{'exp_avg_sq':state}}}}
            torch = SimpleNamespace(load=lambda *a, **kw:saved, float32='float32',
                                    is_tensor=lambda x:isinstance(x, Tensor),
                                    isfinite=lambda x:SimpleNamespace(all=lambda:SimpleNamespace(item=lambda:x.finite)))
            with patch.object(f2, 'completed_checkpoint', return_value=('hash', 'marker')), patch.dict('sys.modules', {'torch':torch}):
                self.assertTrue(recovery.verify_r1(checkpoint, source)['finite'])
                state.dtype = 'float16'
                with self.assertRaisesRegex(ValueError, 'FP32'):
                    recovery.verify_r1(checkpoint, source)
                state.dtype, state.finite = 'float32', False
                with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                    recovery.verify_r1(checkpoint, source)
                state.finite = True
                (stage / 'exit_code.txt').write_text('1')
                with self.assertRaisesRegex(ValueError, 'did not succeed'):
                    recovery.verify_r1(checkpoint, source)

    def test_project_archive_contains_recovery_verifier_without_model_tensors(self):
        from hashlib import sha256
        from zipfile import ZipFile
        import r7_f2_code_package as package
        from r7_f2_recipe import registration
        specs = registration()['variants']['F2-replace']['members']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'results.zip').write_bytes(b'synthetic archive bytes')
            manifest = {'variant':'F2-replace', 'scope':'Test1000', 'images':1000,
                        'weights':[x['weight'] for x in specs],
                        'members':[{'channel':x.get('cache_id',x['channel'])} for x in specs],
                        'archive_sha256':sha256((root/'results.zip').read_bytes()).hexdigest()}
            (root/'submission_manifest.json').write_text(json.dumps(manifest))
            output = root/'code.zip'
            package.build(root, package.F1_ARCHIVE, output)
            with ZipFile(output) as archive:
                names = archive.namelist()
                self.assertTrue(any(n.endswith('/r7_night_recovery.py') for n in names))
                self.assertFalse(any(n.endswith('.pt') for n in names))
                prefix, _ = package.verify_package(output)
                extracted = root / 'extracted'
                archive.extractall(extracted)
            import subprocess
            import sys
            clean_root = extracted / prefix
            for script in ('r7_f2_code_package.py', 'r7_f2_runtime.py', 'r4b_submission.py',
                           'r7_night_recovery.py', 'train_bt.py'):
                result = subprocess.run([sys.executable, '-E', script, '--help'], cwd=clean_root,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([sys.executable, '-E', 'r7_f2_code_package.py',
                                     '--result-dir', str(root), '--output', str(root/'roundtrip.zip')],
                                    cwd=clean_root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            package.verify_package(root/'roundtrip.zip')

    def test_project_archive_rejects_missing_transitive_project_dependency(self):
        import r7_f2_code_package as package
        files = {p.name: p.read_bytes() for p in package.ROOT.glob('*.py')}
        del files['r5a_f1_replacement.py']
        with self.assertRaisesRegex(ValueError, 'r5a_f1_replacement.py'):
            package.check_local_dependencies(files)

    def test_joint_score_reuses_prior_and_replaces_exact_frozen_slot(self):
        import r4b_collect_candidates as collector
        import r5a_f1_replacement as historical
        import r7_11m_complement as complement
        import postproc_eval as post
        import e05_competition_eval as scorer
        from r7_f2_recipe import registration
        plan = registration()
        stems = [f'image{i}' for i in range(600)]
        images = [Path(s + '.png') for s in stems]
        new = {f2.candidate_id(row):{s:[f2.candidate_id(row)] for s in stems}
               for row in f2.new_channels(plan)}
        old = {row['channel']:{s:[row['channel']] for s in stems}
               for row in plan['variants']['F2-add']['members'] if row['source'] != 'r1_full'}
        rt = {s:['RTDETR'] for s in stems}
        seen = []
        def fuse(rows, iou, weights):
            self.assertEqual(iou, .75)
            flattened = sum(rows, [])
            self.assertIn('RTDETR', flattened)
            self.assertNotIn('r0_1024', flattened)
            seen.append(weights)
            return []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rt_output = root / 'rt'; rt_output.mkdir()
            identity = {'protocol':'r7-rtdetr-candidates-v1', 'scope':'holdout', 'preview':False,
                        'images':600, 'image_stems':stems, 'classes':list(scorer.CLASSES), 'candidate_sha256':'digest'}
            (rt_output / 'report.json').write_text(json.dumps(identity))
            prior = root / 'f2-h600-diagnostic'; prior.mkdir()
            (prior / 'h600_diagnostic_only.json').write_text(json.dumps({'checkpoint_sha256':'checkpoint', 'image_list_sha256':'images'}))
            output = root / 'joint.json'
            with patch.object(f2, 'completed_checkpoint', return_value=('checkpoint','marker')), \
                 patch.object(f2, 'load_new_members', return_value=({},new)), \
                 patch.object(collector, 'inputs', return_value=(images,'images')), \
                 patch.object(collector, 'digest', return_value='digest'), \
                 patch.object(historical, 'frozen_state', return_value=(None,[],None,{})), \
                 patch.object(historical, 'historical_inputs', return_value=(old,{})), \
                 patch.object(complement, 'load_rows', return_value=rt), \
                 patch.object(scorer, 'read_labels', return_value=([],None)), \
                 patch.object(scorer, 'score_competition', return_value={'mAP50-95':0}), \
                 patch.object(post, 'fuse', side_effect=fuse), patch.object(post, 'submit', return_value=[]):
                recovery.joint_score(root/'last.pt', root, root/'cache', rt_output, output)
                self.assertEqual(len(seen),1200)
                self.assertEqual(len(json.loads(output.read_bytes())['variants']),2)
                identity['preview'] = True
                (rt_output / 'report.json').write_text(json.dumps(identity))
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    recovery.joint_score(root/'last.pt', root, root/'cache', rt_output, root/'bad.json')


if __name__ == '__main__':
    unittest.main()
