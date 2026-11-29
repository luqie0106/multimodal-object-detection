"""Pure C2 gates/identity/hooks; no torch, parent unpickling or CUDA workload."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import r18_c2 as c2
import r17_astra_deim as r17
import r11_deim_runtime as runtime
from r15_score import V09_METRICS


def score_fixture(add=.30, replace=.25, ap75=.01, ap90=.01, raw=.52, nonrare=.01):
    baseline = {**V09_METRICS,
                'per_class': {c: {k: .5 for k in c2.KEYS} for c in c2.CLASSES}}
    result = {'protocol': 'mmd-r15-score-v1', 'slot': 'deim', 'scope': 'Train1400/H600',
              'images': 600, 'training_images': 1400, 'preview': False, 'health_only': False,
              'rank_eligible': True, 'checkpoint_selection_bias': False,
              'v09_reproduction': {'passed': True}, 'results': {'V09': {'metrics': baseline},
              'candidate_raw': {'metrics': {'mAP50-95': raw}}}}
    for name, gain in zip(c2.CASES, (add, replace)):
        metrics = deepcopy(baseline)
        metrics['mAP50-95'] += gain / 100
        metrics['AP75'] += ap75 / 100
        metrics['AP90'] += ap90 / 100
        for cls in c2.CLASSES:
            metrics['per_class'][cls]['mAP50-95'] += (.2 if cls in ('ball', 'tricycle') else nonrare) / 100
        result['results'][name] = {'metrics': metrics, 'images': 600, 'health_only': False,
                                  'rank_eligible': True,
                                  'delta_v09_pp': {k: 100 * (metrics[k] - baseline[k]) for k in c2.KEYS}}
    return result


def parent_fixture():
    cfg = r17.base(c2.recipe())
    identity = {'protocol': 'mmd-r15-deimv2-run-v1',
                'run': f'mmd-r15-{c2.TASK}-{c2.JOB_ID}-queue', 'recipe': cfg,
                'recipe_sha256': '1' * 64, 'source_sha256': {'r15_deimv2.py': '2' * 64},
                'data_manifest_sha256': '3' * 64}
    report = {'identity': identity, 'checkpoint_epoch': 100, 'checkpoint_selection_bias': False,
              'h600_training_overlap': False, 'preview': False, 'training_images': 1400,
              'images': 600, 'candidate_family': 'deim'}
    effective = {'epoches': 100, 'eval_spatial_size': [1024, 1024], 'use_ema': True,
                 'num_classes': 12, 'remap_mscoco_category': False,
                 **{k: {'dataset': {'transforms': {'ops': [{'type': 'Resize', 'size': [1024, 1024]}]}}}
                    for k in ('train_dataloader', 'val_dataloader')}}
    effective['train_dataloader']['collate_fn'] = {'base_size': 1024, 'base_size_repeat': None}
    checkpoint = {'r15_identity': deepcopy(identity), 'last_epoch': 99,
                  'ema': {'module': {'decoder.anchors': object(), 'decoder.valid_mask': object(),
                                     'head.weight': object()}, 'updates': 8800}}
    return cfg, report, effective, checkpoint


class DecisionTests(unittest.TestCase):
    def test_clear_pass_uses_pp_and_historical_raw_floor(self):
        result = c2.decide(score_fixture(), .51)
        self.assertTrue(result['auto_eligible'])
        self.assertEqual(result['chosen_case'], 'V09_add_candidate')
        self.assertAlmostEqual(result['gain_pp'], .3)
        self.assertAlmostEqual(result['nonrare_mean_delta_pp'], .01)
        self.assertEqual(result['raw_floor'], .51)

    def test_exact_threshold_and_zero_strict_deltas_are_allowed(self):
        self.assertTrue(c2.decide(score_fixture(add=.20, replace=.10, ap75=0, ap90=0))['auto_eligible'])

    def test_gray_does_not_auto(self):
        result = c2.decide(score_fixture(add=.19, replace=.15))
        self.assertEqual(result['status'], 'gray')
        self.assertFalse(result['auto_eligible'])

    def test_nonpositive_gain_does_not_auto(self):
        for delta in (0, -.1):
            with self.subTest(delta=delta):
                result = c2.decide(score_fixture(add=delta, replace=-.2))
                self.assertEqual(result['status'], 'reject')
                self.assertFalse(result['auto_eligible'])

    def test_strict_discordance_cannot_select_lower_gain_case(self):
        score = score_fixture(ap90=-.01)
        lower = score['results']['V09_replace_slot']
        lower['metrics']['AP90'] = V09_METRICS['AP90'] + .001
        lower['delta_v09_pp']['AP90'] = .1
        result = c2.decide(score)
        self.assertEqual(result['chosen_case'], 'V09_add_candidate')
        self.assertEqual(result['status'], 'gray')
        self.assertFalse(result['auto_eligible'])

    def test_replace_can_be_chosen_and_ties_use_add(self):
        self.assertEqual(c2.decide(score_fixture(add=.3, replace=.4))['chosen_case'], 'V09_replace_slot')
        self.assertEqual(c2.decide(score_fixture(add=.3, replace=.3))['chosen_case'], 'V09_add_candidate')

    def test_raw_fallback_is_explicit_and_not_lowered_after_failure(self):
        result = c2.decide(score_fixture(raw=.499))
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['raw_floor_kind'], 'absolute_fallback')
        self.assertEqual(result['raw_floor'], .50)
        result = c2.decide(score_fixture(raw=.505), .51)
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['raw_floor'], .51)

    def test_rare_only_gain_cannot_pass(self):
        for mean in (0., -.01):
            self.assertFalse(c2.decide(score_fixture(nonrare=mean))['auto_eligible'])

    def test_tampered_delta_missing_class_nonfinite_and_preview_rejected(self):
        variants = []
        s = score_fixture(); s['results'][c2.CASES[0]]['delta_v09_pp']['mAP50-95'] = 30.; variants.append(s)
        s = score_fixture(); del s['results'][c2.CASES[0]]['metrics']['per_class']['person']; variants.append(s)
        s = score_fixture(raw=float('nan')); variants.append(s)
        s = score_fixture(); s['preview'] = True; variants.append(s)
        for score in variants:
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    c2.decide(score)

    def test_cli_gray_reject_incomplete_are_nonzero(self):
        for status, expected in (('pass', 0), ('gray', 10), ('reject', 11), ('incomplete', 12)):
            with patch.object(c2, 'gate', return_value={'status': status}), patch('builtins.print'):
                self.assertEqual(c2.main(['gate', '--upstream', 'job', '--output', 'gate.json']), expected)

    def test_missing_handoff_writes_truthful_unadmitted_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'gate.json'
            result = c2.gate(Path(tmp) / 'upstream', output)
            self.assertEqual(result['status'], 'incomplete')
            self.assertFalse(result['auto_eligible'])
            self.assertFalse(result['cuda_admitted'])
            self.assertEqual(result['parent_transfer'], 'not_run')
            self.assertEqual(c2.read(output)['thresholds'], c2.THRESHOLDS)
            with self.assertRaises(FileExistsError):
                c2.gate(Path(tmp) / 'upstream', output)


class ParentIdentityTests(unittest.TestCase):
    def test_actual_parent_identity_matches_all_fields(self):
        cfg, report, effective, ck = parent_fixture()
        ident = c2.parent_contract(report, effective, cfg)
        c2.validate_parent_checkpoint(ck, ident)
        for field, value in (('run', 'another-run'), ('recipe_sha256', '4' * 64),
                             ('data_manifest_sha256', '4' * 64)):
            bad = deepcopy(ck)
            bad['r15_identity'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Actual parent checkpoint identity'):
                c2.validate_parent_checkpoint(bad, ident)

    def test_1024_claim_does_not_override_real_parent_effective_config(self):
        cfg, report, effective, _ = parent_fixture()
        for field in ('eval', 'resize', 'collate'):
            bad = deepcopy(effective)
            if field == 'eval':
                bad['eval_spatial_size'] = [1280, 1280]
            elif field == 'resize':
                bad['val_dataloader']['dataset']['transforms']['ops'][0]['size'] = [1280, 1280]
            else:
                bad['train_dataloader']['collate_fn']['base_size'] = 1280
            with self.subTest(field=field), self.assertRaises(ValueError):
                c2.parent_contract(report, bad, cfg)

    def test_parent_epoch_or_ema_absent_is_not_admitted(self):
        _, report, _, checkpoint = parent_fixture()
        for field in ('epoch', 'ema'):
            bad = deepcopy(checkpoint)
            if field == 'epoch':
                bad['last_epoch'] = 98
            else:
                bad['ema']['module'] = {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                c2.validate_parent_checkpoint(bad, report['identity'])

    def test_parent_read_not_reached_when_handoff_recheck_fails(self):
        with (patch.object(c2, 'check_gpu_approval'),
              patch.object(c2, 'checked_gate', side_effect=ValueError('recheck failed')),
              patch.object(c2, 'cpu_constraints') as cpu):
            with self.assertRaisesRegex(ValueError, 'recheck failed'):
                c2.parent_check(Path('unused'), 'approval', 'handoff', 'gate')
            cpu.assert_not_called()

    def test_fit_requires_parent_check_before_entering_legacy_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate_path, handoff_path = root / 'gate.json', root / 'handoff.json'
            c2.write_new(gate_path, {'parent_check_path': str(root / 'c2-parent/parent_check.json')})
            c2.write_new(handoff_path, {'classification': 'B'})
            with patch.object(c2, 'check_gpu_approval'), patch.object(r17, 'fit') as fit:
                with self.assertRaises(FileNotFoundError):
                    c2.fit(root / 'run', 'approval', handoff_path, gate_path, until_epoch=1)
                fit.assert_not_called()


class HandoffRecheckTests(unittest.TestCase):
    def test_real_independent_verifier_b_then_changed_artifact_rejected(self):
        from test_r18_handoff import fixture, live
        import r18_handoff as handoff
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / ('job-' + c2.JOB_ID)
            fixture(job)
            accepted = handoff.inspect(job, live())
            self.assertTrue(accepted['accepted'], accepted['reasons'])
            path = root / 'handoff.json'
            c2.write_new(path, accepted)
            self.assertEqual(c2.recheck_handoff(job, path)['classification'], 'B')
            (job / c2.TASK / 'checkpoints/last.pth').write_bytes(b'changed checkpoint')
            with self.assertRaises(ValueError):
                c2.recheck_handoff(job, path)

    def test_only_independently_accepted_c_is_rechecked(self):
        from test_r18_handoff import fixture, live, get, write
        import r18_handoff as handoff
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / ('job-' + c2.JOB_ID)
            fixture(job)
            task = job / c2.TASK
            index = get(task, 'artifact_index.json')
            index['files']['best\\acceptance.json'] = index['files']['best/acceptance.json']
            write(task, 'artifact_index.json', index)
            accepted = handoff.inspect(job, live(), root / 'recovery.json', True)
            self.assertTrue(accepted['accepted'], accepted['reasons'])
            path = root / 'handoff.json'
            c2.write_new(path, accepted)
            self.assertEqual(c2.recheck_handoff(job, path)['classification'], 'C')
            (root / 'recovery.json').unlink()
            with self.assertRaises(FileNotFoundError):
                c2.recheck_handoff(job, path)


class RuntimeBoundaryTests(unittest.TestCase):
    def test_import_has_no_torch_or_cuda_environment_side_effect(self):
        code = ('import os,sys; before=dict(os.environ); import r18_c2; '
                'assert "torch" not in sys.modules; assert dict(os.environ)==before')
        completed = subprocess.run([sys.executable, '-B', '-c', code], cwd=c2.ROOT,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_lease_and_recovery_approval_are_required(self):
        with (patch('r18_control.check_approval', return_value={'allow_known_archive_recovery': False}),
              patch.object(c2, 'read', return_value={'classification': 'C'})):
            with patch.dict(os.environ, {'MMD_R18_GPU_LEASE': ''}):
                with self.assertRaisesRegex(ValueError, 'lease'):
                    c2.check_gpu_approval('approval', 'c2_smoke', 'handoff')
            with patch.dict(os.environ, {'MMD_R18_GPU_LEASE': 'owned'}):
                with self.assertRaisesRegex(ValueError, 'recovery'):
                    c2.check_gpu_approval('approval', 'c2_smoke', 'handoff')

    def test_epoch_stop_hook_is_scoped_and_exits_before_next_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stop = folder / 'stop.requested'
            bound = {k: {'path': str(folder / k), 'sha256': '1' * 64}
                     for k in ('gate', 'handoff', 'parent_check', 'source')}
            g = {'recipe': c2.recipe(), 'parent': {'sha256': '2' * 64},
                 'evidence': {'artifact_index.json': {'sha256': '3' * 64}}}
            calls = []
            def base_epoch(*args, **kwargs):
                calls.append('epoch completed')
                stop.write_text('stop')
            def factory(*args, **kwargs):
                return base_epoch, 'original compiled epoch source'
            originals = (r17.upstream_ready, r17.require_approval, r17.identity)
            with (patch.object(c2, 'checked_gate', return_value=g),
                  patch.object(c2, 'verified', side_effect=lambda r: Path(r['path'])),
                  patch.object(runtime, 'epoch_function', factory)):
                with c2.lifecycle(bound, stop_file=stop, output=folder):
                    epoch, _ = runtime.epoch_function(None)
                    epoch()
                    # Emulate the unchanged R17 loop's post-epoch checkpoint/log writes.
                    (folder / 'last.pth').write_bytes(b'saved-epoch')
                    (folder / 'epochs.jsonl').write_text('{"epoch":1}\n')
                    with self.assertRaises(SystemExit) as raised:
                        epoch()
                    self.assertEqual(raised.exception.code, 75)
                    self.assertEqual(calls, ['epoch completed'])
                    self.assertEqual((folder / 'last.pth').read_bytes(), b'saved-epoch')
                    self.assertTrue((folder / 'stopped.json').is_file())
                self.assertIs(runtime.epoch_function, factory)
            self.assertEqual((r17.upstream_ready, r17.require_approval, r17.identity), originals)


if __name__ == '__main__':
    unittest.main()
