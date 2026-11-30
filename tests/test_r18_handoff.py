"""CPU-only handoff fixtures mirror R15's two-pass archive and score schemas."""
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import r18_handoff as gate


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else (json.dumps(value, indent=2) + '\n').encode()
    path.write_bytes(raw)
    return gate.record(raw)['sha256']


def get(root, name):
    return json.loads((root / name).read_bytes())


def sha(root, name):
    return gate.record((root / name).read_bytes())['sha256']


def live(**changes):
    return {'sampled_utc': datetime.now(timezone.utc).isoformat(),
        'process_query_ok': True, 'gpu_query_ok': True, 'upstream_task_running': False,
        'upstream_processes': [], 'gpu_compute_pids': [], 'gpu_mutex_free': True,
        'duplicate_downstream': False, **changes}


def refresh_index(root, task):
    folder = root / task
    existing = get(folder, 'artifact_index.json') if (folder / 'artifact_index.json').exists() else {}
    existing['files'] = {p.relative_to(folder).as_posix(): gate.record(p.read_bytes())
        for p in folder.rglob('*') if p.is_file() and p.name != 'artifact_index.json'}
    write(folder, 'artifact_index.json', existing)


def fixture(root):
    """Small checkpoint/native bytes; full 600-image metadata and five cases.

    Tensors are deliberately opaque: the gate hashes them and validates the
    genuine runtime inspection/acceptance contract, never imports torch.
    """
    tasks = [
        {'id': 'rf-large-1400', 'slot': 'rf', 'config': 'mmd_r15_rf_large.json', 'runtime': 'r15_rf.py'},
        {'id': 'deimv2-large-1400', 'slot': 'deim', 'config': 'mmd_r15_deimv2.json', 'runtime': 'r15_deimv2.py'}]
    plan = {'schema': 'mmd-r15-queue-v1', 'tasks': tasks}
    configs = {}
    sources = {'mmd_r14_v09.json': b'{"protocol":"mmd-r14-v09-frozen-v1"}\n',
               'docs/MMD_R14_assets.json': b'{"h600": {}}\n'}
    for spec in tasks:
        task = spec['id']
        cfg = {'id': task, 'schema': 'mmd-r15-rf-v1' if spec['slot'] == 'rf' else 'mmd-r15-deimv2-v1',
               'epochs': 100, 'training_images': 1400, 'save_epochs': [25, 50, 75, 100],
               'train': {'checkpoint_interval': 25}}
        configs[task] = cfg
        sources[spec['config']] = (json.dumps(cfg, indent=2) + '\n').encode()
        sources[spec['runtime']] = b'# archived runtime fixture\n'
    launch = {'job_id': gate.JOB_ID, 'kind': 'Queue', 'admission_job': '',
              'source': {n: gate.record(v)['sha256'].upper() for n, v in sources.items()}}
    stages = {}
    for task in gate.TASKS:
        for suffix in gate.STAGES:
            label = task + '-' + suffix
            stages[label] = {'success': True, 'code': 0, 'cleanup': True,
                            'logs': f'runs/val/mmd-r15-jobs/job-{gate.JOB_ID}/logs/{label}-20261129-003316'}
    write(root, 'plan.json', plan)
    write(root, 'launch.json', launch)
    write(root, 'stages.json', stages)
    write(root, 'status.json', {'job_id': gate.JOB_ID, 'kind': 'Queue', 'state': 'completed', 'detail': ''})
    write(root, 'exit_code.txt', b'0\n')
    write(root, 'failures.json', None)
    stems = [f'image{i:04}' for i in range(600)]
    predictions = gzip.compress(json.dumps({s: [] for s in stems}).encode(), mtime=0)
    metrics = {**gate.METRICS, 'per_class': {c: dict(gate.METRICS) for c in gate.CLASSES}}
    for spec in tasks:
        task, family = spec['id'], spec['slot']
        cfg = configs[task]
        folder = root / task
        run = f'mmd-r15-{task}-{gate.JOB_ID}-queue'
        ident = {'recipe': cfg, 'run': run, 'recipe_sha256': launch['source'][spec['config']].lower()}
        for name, raw in sources.items():
            write(folder, 'evidence/source/' + name, raw)
        write(folder, 'evidence/plan.json', plan)
        write(folder, 'evidence/launch.json', launch)
        write(folder, 'evidence/stages.json', stages)
        for suffix in gate.STAGES:
            label = task + '-' + suffix
            log = f'evidence/logs/{label}-20261129-003316/'
            process = {'Code': 0, 'CodeHex': '0x00000000', 'RootPid': 123,
                       'StartedUtc': '2026-11-29T00:00:00Z', 'EndedUtc': '2026-11-29T00:00:01Z',
                       'CleanupOk': True, 'ActiveProcessesAfterCleanup': 0,
                       'TimedOut': False, 'JobQueryError': None, 'TotalProcessesInJob': 1,
                       'StdoutPath': stages[label]['logs'] + '/stdout.log',
                       'StderrPath': stages[label]['logs'] + '/stderr.log'}
            write(folder, log + 'process.json', process)
            write(folder, log + 'stdout.log', b'completed\n')
            write(folder, log + 'stderr.log', b'')
            write(folder, log + 'exit_code.txt', b'0\n')
        admission = {'admitted': True, 'config': cfg, 'config_sha256': launch['source'][spec['config']].lower(),
                     'runtime_sha256': launch['source'][spec['runtime']].lower(),
                     'epoch1': {'completed_epochs': 1, 'ema_updates': 88, 'optimizer_steps_max': 80},
                     'epoch2': {'completed_epochs': 2, 'ema_updates': 176, 'optimizer_steps_max': 168}}
        write(folder, 'admission.json', admission)
        checkpoints = (['last.pth', 'best.pth'] + [f'epoch{e:03}.pth' for e in (25, 50, 75, 100)]) if family == 'deim' else (
            ['last.ckpt', 'last_ema.pth', 'checkpoint_best_ema.pth', 'checkpoint_best_total.pth'] +
            [f'checkpoint_{e-1}.ckpt' for e in (25, 50, 75, 100)])
        for name in checkpoints:
            write(folder, 'checkpoints/' + name, ('opaque runtime checkpoint ' + name).encode())
        native_stats = {'coco_eval_bbox': [.5] * 12}
        complete = {'completed_epochs': 100, 'checkpoint_sha256': sha(folder, 'checkpoints/' + checkpoints[0]),
                    'ema_updates': 8800, 'optimizer_steps_max': 8790,
                    'best': {'epoch': 100, 'native_coco_ap': .5}, 'telemetry': {'native': native_stats}}
        write(folder, 'complete.json', complete)
        write(folder, 'inspection.json', complete)
        if family == 'deim':
            write(folder, 'effective_config.yml', {'epoches': 100})
            write(folder, 'provenance.json', {'identity': ident})
            write(folder, 'epochs.jsonl', ''.join(json.dumps({'epoch': e, 'best': complete['best'], 'native': native_stats}) + '\n'
                                                for e in range(1, 101)).encode())
        else:
            write(folder, 'config.json', {'identity': ident})
            write(folder, 'progress.json', {'completed_epochs': 100})
            write(folder, 'metrics.csv', b'epoch,val/ema_mAP_50_95,val/ema_mAP_50,val/ema_mAP_75\n99,0.5,0.7,0.6\n')
        for which in ('final', 'best'):
            ckpt = ('last.pth' if which == 'final' else 'best.pth') if family == 'deim' else (
                'last.ckpt' if which == 'final' else 'checkpoint_best_ema.pth')
            report = {'protocol': 'mmd-r15-candidates-v1', 'candidate_family': family,
                'images': 600, 'image_stems': stems, 'classes': gate.CLASSES, 'preview': False,
                'training_images': 1400, 'h600_training_overlap': False,
                'checkpoint_sha256': sha(folder, 'checkpoints/' + ckpt),
                'checkpoint_path': f'C:\\repo\\runs\\rgbdt\\{run}\\{ckpt}', 'checkpoint_epoch': 100,
                'checkpoint_selection_bias': which == 'best',
                'candidate_sha256': write(folder, which + '/candidates.json.gz', predictions),
                'loaded_ema_sha256': 'a' * 64, 'identity': ident,
                'dimensions': {s: [1920, 1080] for s in stems},
                'records': [{'stem': s, 'image_id': i} for i, s in enumerate(stems)]}
            acceptance = {k: report[k] for k in ('candidate_sha256', 'checkpoint_sha256', 'checkpoint_selection_bias')}
            acceptance.update(h600_training_overlap=False, competition={})
            if family == 'deim':
                report['native_post_sha256'] = write(folder, which + '/native-post.pth', b'native-post')
                report['native_coco_at_checkpoint'] = native_stats
                report['native_score_artifact'] = 'native-score.json'
                native = {'protocol': 'mmd-r15-deimv2-native-score-v1', 'images': 600, 'preview': False,
                    'checkpoint_selection_bias': which == 'best',
                    'full_post': {**native_stats, 'max_dets': [1, 10, 100]},
                    'converted': {**native_stats, 'max_dets': [1, 10, 100]},
                    'conversion_ap_delta': 0., 'checkpoint_ap_delta': 0.}
            else:
                parity = {'passed': True, 'native': {'map': .5, 'map_50': .7, 'map_75': .6},
                          'max_abs_differences': {'map': 0.}, 'contract': {'max_dets': [1, 10, 100]}}
                native = {'full_post': parity, 'converted': parity, 'h600_training_overlap': False}
                acceptance.update(native=native, historical_native={'passed': True,
                    'metrics_csv_path': f'C:\\repo\\runs\\rgbdt\\{run}\\metrics.csv',
                    'metrics_csv_sha256': sha(folder, 'metrics.csv'), 'delta': {'map': 0., 'map_50': 0., 'map_75': 0.}})
                for s in stems:
                    write(folder, which + '/images/' + s + '.pt', b'native image post and callback targets')
            native_hash = write(folder, which + '/native-score.json', native)
            if family == 'rf':
                report['native_score_artifact'] = {'path': 'native-score.json', 'sha256': native_hash}
            report_hash = write(folder, which + '/report.json', report)
            score = {'protocol': 'mmd-r15-score-v1', 'slot': family, 'scope': 'Train1400/H600',
                'preview': False, 'training_images': 1400, 'images': 600, 'image_stems': stems, 'classes': gate.CLASSES,
                'candidate_sha256': report['candidate_sha256'], 'checkpoint_sha256': report['checkpoint_sha256'],
                'checkpoint_selection_bias': which == 'best', 'health_only': False, 'health_reasons': [],
                'fusion_eligible': True, 'rank_eligible': True, 'candidate_hash_verified': True,
                'checkpoint_hash_verified': True, 'candidate_coverage_verified': True,
                'candidate_provenance': report, 'candidate_report': {'path': which + '/report.json', 'sha256': report_hash},
                'native_score_artifact': {'path': which + '/native-score.json', 'sha256': native_hash},
                'source_index': {'sha256': sha(folder, 'evidence/source/docs/MMD_R14_assets.json')},
                'v09_reproduction': {'passed': True, 'prediction_box_parity': True, 'predictions': {'sha256': gate.V09_SHA},
                    'recipe': {'sha256': sha(folder, 'evidence/source/mmd_r14_v09.json')},
                    'expected_metrics': gate.METRICS, 'metrics': metrics, 'tolerance': 1e-12},
                'exit_code': 0, 'execution': {'device': 'cpu', 'numerical_threads': 1}, 'results': {}}
            weight, slot = (4, 'F') if family == 'rf' else (2, 'D')
            common = {'base': gate.BASE, 'slot': family, 'candidate_weight': weight, 'candidate_nms_iou': .7, 'wbf_iou': .75}
            cases = {'V09': gate.BASE,
                'candidate_raw': {'nms_iou': None, 'submit': 'postproc_eval.submit(rows, 0)'},
                'candidate_nms70': {'nms_iou': .7, 'submit': 'postproc_eval.submit(rows, 0)'},
                'V09_add_candidate': {**common, 'operation': 'add', 'total_weight': 11.5 + weight},
                'V09_replace_slot': {**common, 'operation': 'replace', 'replaced_slot': slot, 'total_weight': 11.5}}
            for name, config in cases.items():
                path = which + '-score/predictions/' + name + '.json.gz'
                score['results'][name] = {'config': config, 'metrics': metrics, 'images': 600,
                    'rows': 0, 'health_only': False, 'rank_eligible': True,
                    'prediction_path': path, 'prediction_sha256': write(folder, path, predictions),
                    'delta_v09_pp': {k: 0. for k in gate.METRICS}}
                acceptance['competition'][name] = metrics
            write(folder, which + '-score/report.json', score)
            write(folder, which + '/acceptance.json', acceptance)
        write(folder, 'status.json', {'state': 'completed', 'run': run, 'path': str(folder)})
        write(folder, 'exit_code.txt', b'0\n')
        write(folder, 'artifact_index.json', {'state': 'completed', 'config': cfg, 'run': f'runs\\rgbdt\\{run}',
                                            'h600_training_overlap': False, 'files': {}})
        refresh_index(root, task)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.job = self.root / ('job-' + gate.JOB_ID)
        fixture(self.job)
        self.rf = 'rf-large-1400'
        self.deim = 'deimv2-large-1400'

    def inspect(self, **kwargs):
        return gate.inspect(self.job, live(), **kwargs)

    def assert_class(self, result, expected):
        self.assertEqual(result['classification'], expected, result['reasons'])
        self.assertEqual(result['ready'], expected == 'B')
        self.assertEqual(result['accepted'], result['ready'])
        self.assertEqual(result['action'], 'ready' if expected == 'B' else 'wait' if expected == 'A' else 'stop')

    def legacy(self, task=None):
        task = task or self.rf
        folder = self.job / task
        final = get(folder, 'evidence/stages.json')
        previous = {k: v for k, v in final.items() if k != task + '-deliver'}
        encode = lambda value: (json.dumps(value, indent=2) + '\n').replace('\n', '\r\n').encode()
        write(folder, 'evidence/stages.json', encode(final))
        refresh_index(self.job, task)
        index = get(folder, 'artifact_index.json')
        index['files']['evidence\\stages.json'] = gate.record(encode(previous))
        write(folder, 'artifact_index.json', index)

    def fail(self, message):
        folder = self.job / self.rf
        status = get(folder, 'status.json')
        status.update(state='failed', error=message)
        write(folder, 'status.json', status)
        write(folder, 'exit_code.txt', b'1\n')
        write(folder, 'failure-20261129-160000.txt', (message + '\n').encode())
        top = get(self.job, 'status.json')
        top['state'] = 'failed'
        write(self.job, 'status.json', top)
        write(self.job, 'exit_code.txt', b'1\n')
        write(self.job, 'failures.json', {'id': self.rf, 'error': message})
        refresh_index(self.job, self.rf)

    def test_complete_final100_best_native_unified_and_fixed_fusion(self):
        before = gate.inventory(self.job)
        result = self.inspect()
        self.assert_class(result, 'B')
        self.assertTrue(result['verified'])
        self.assertEqual(len(result['tasks']), 2)
        self.assertEqual(gate.inventory(self.job), before)

    def test_empty_powershell_failure_pipeline_is_valid_only_without_failures(self):
        write(self.job, 'failures.json', b'')
        self.assert_class(self.inspect(), 'B')
        self.fail('SHA256 differs: evidence\\stages.json')
        self.legacy()
        write(self.job, 'failures.json', b'\r\n')
        self.assert_class(self.inspect(), 'D')

    def test_active_returns_before_reading_partial_artifacts(self):
        (self.job / 'exit_code.txt').unlink()
        (self.job / self.deim / 'artifact_index.json').unlink()
        result = gate.inspect(self.job, live(upstream_processes=[{'ProcessId': 345}],
            upstream_task_running=True, gpu_mutex_free=False, gpu_compute_pids=[345]))
        self.assert_class(result, 'A')

    def test_terminal_exit_with_remaining_process_is_ambiguous(self):
        result = gate.inspect(self.job, live(upstream_processes=[{'ProcessId': 345}]))
        self.assert_class(result, 'E')

    def test_dotnet_seven_digit_utc_timestamp(self):
        sample=live()
        sample['sampled_utc']=sample['sampled_utc'].replace('+00:00','0Z')
        self.assert_class(gate.inspect(self.job,sample), 'B')

    def test_legacy_snapshot_requires_independent_report_and_preserves_every_byte(self):
        self.legacy()
        self.assert_class(self.inspect(), 'C')
        before = {n: sha(self.job, n) for n in gate.inventory(self.job)}
        target = self.root / 'r18/recovery.json'
        result = self.inspect(allow_recovery=True, recovery_output=target)
        self.assertEqual(result['classification'], 'C', result['reasons'])
        self.assertTrue(result['ready'])
        self.assertEqual(get(target.parent, target.name), result)
        self.assertEqual({n: sha(self.job, n) for n in gate.inventory(self.job)}, before)
        self.assert_class(self.inspect(allow_recovery=True, recovery_output=target), 'D')

    def test_known_archive_only_failure_is_recovered_with_original_failure(self):
        self.fail('SHA256 differs: evidence\\stages.json')
        self.legacy()
        output = self.root / 'recovery.json'
        result = gate.inspect(self.job, live(), output, True)
        self.assertEqual(result['classification'], 'C', result['reasons'])
        self.assertTrue(result['ready'])
        self.assertEqual(result['original']['exit_code'], 1)
        self.assertEqual(get(self.job, self.rf + '/status.json')['state'], 'failed')
        self.assertIn(self.rf + '/failure-20261129-160000.txt', result['original']['failure_sha256'])

    def test_unknown_failure_never_inferred_from_index_exception(self):
        self.fail('CUDA out of memory; SHA256 differs: evidence\\stages.json')
        self.legacy()
        result = gate.inspect(self.job, live(), self.root / 'recovery.json', True)
        self.assert_class(result, 'D')
        self.assertFalse((self.root / 'recovery.json').exists())

    def test_missing_required_intermediate_checkpoint_even_if_removed_from_index(self):
        (self.job / self.deim / 'checkpoints/epoch075.pth').unlink()
        refresh_index(self.job, self.deim)
        self.assert_class(self.inspect(), 'D')

    def test_same_size_checkpoint_corruption(self):
        path = self.job / self.deim / 'checkpoints/best.pth'
        path.write_bytes(b'x' * path.stat().st_size)
        self.assert_class(self.inspect(), 'D')

    def test_busy_unknown_and_stale_live_fail_closed(self):
        cases = [dict(gpu_compute_pids=[999]), dict(gpu_mutex_free=False),
                 dict(duplicate_downstream=True), dict(gpu_query_ok=False), dict(process_query_ok=False),
                 dict(upstream_processes=None), dict(upstream_processes=[{'pid': None}]),
                 dict(gpu_compute_pids=['999']), dict(gpu_query_ok=None),
                 dict(sampled_utc=(datetime.now(timezone.utc)-timedelta(seconds=121)).isoformat())]
        for changes in cases:
            with self.subTest(changes=changes):
                self.assert_class(gate.inspect(self.job, live(**changes)), 'E')
        self.assert_class(gate.inspect(self.job, {}), 'E')
        self.assert_class(gate.inspect(self.job, self.root / 'absent-live.json'), 'E')
        bad = self.root / 'bad-live.json'
        bad.write_text('{broken')
        self.assert_class(gate.inspect(self.job, bad), 'E')

    def test_separator_aliases_proven_not_silently_overwritten(self):
        folder = self.job / self.rf
        index = get(folder, 'artifact_index.json')
        index['files']['best\\acceptance.json'] = index['files']['best/acceptance.json']
        write(folder, 'artifact_index.json', index)
        self.assert_class(self.inspect(), 'C')
        index['files']['best\\acceptance.json'] = {'bytes': 1, 'sha256': 'b' * 64}
        write(folder, 'artifact_index.json', index)
        self.assert_class(self.inspect(), 'D')

    def test_forged_old_snapshot_hash_rejected(self):
        self.legacy()
        folder = self.job / self.rf
        index = get(folder, 'artifact_index.json')
        index['files']['evidence\\stages.json']['sha256'] = 'a' * 64
        write(folder, 'artifact_index.json', index)
        self.assert_class(self.inspect(), 'D')

    def test_duplicate_json_keys_and_path_traversal_rejected(self):
        path = self.job / self.rf / 'artifact_index.json'
        original = path.read_bytes()
        path.write_bytes(original.replace(b'"state": "completed",', b'"state":"failed", "state":"completed",'))
        self.assert_class(self.inspect(), 'D')
        path.write_bytes(original)
        index = get(path.parent, path.name)
        index['files']['../exit_code.txt'] = gate.record(b'0\n')
        write(path.parent, path.name, index)
        self.assert_class(self.inspect(), 'D')

    def test_missing_native_or_fusion_assets_and_success_claims_not_enough(self):
        names = ['final/native-post.pth', 'best/acceptance.json', 'best-score/predictions/V09_replace_slot.json.gz']
        for name in names:
            with self.subTest(name=name):
                path = self.job / self.deim / name
                raw = path.read_bytes()
                path.unlink()
                self.assert_class(self.inspect(), 'D')
                path.write_bytes(raw)

    def test_semantically_invalid_native_ap_even_with_updated_manifest(self):
        folder = self.job / self.deim
        native = get(folder, 'final/native-score.json')
        native['checkpoint_ap_delta'] = .01
        write(folder, 'final/native-score.json', native)
        score = get(folder, 'final-score/report.json')
        score['native_score_artifact']['sha256'] = sha(folder, 'final/native-score.json')
        write(folder, 'final-score/report.json', score)
        refresh_index(self.job, self.deim)
        self.assert_class(self.inspect(), 'D')

    def shift_native_ap(self, delta):
        folder = self.job / self.deim
        native = get(folder, 'final/native-score.json')
        for key in ('full_post', 'converted'):
            native[key]['coco_eval_bbox'][0] += delta
        native['checkpoint_ap_delta'] = native['full_post']['coco_eval_bbox'][0] - .5
        write(folder, 'final/native-score.json', native)
        score = get(folder, 'final-score/report.json')
        score['native_score_artifact']['sha256'] = sha(folder, 'final/native-score.json')
        write(folder, 'final-score/report.json', score)
        refresh_index(self.job, self.deim)

    def test_cross_path_native_ap_within_sanity_bound_is_accepted(self):
        # Observed live-EMA vs reloaded-checkpoint deltas: Final100 1.9e-4, Best87 3.3e-5.
        self.shift_native_ap(1.9e-4)
        self.assert_class(self.inspect(), 'B')

    def test_cross_path_native_ap_beyond_sanity_bound_is_rejected(self):
        self.shift_native_ap(2.1e-3)
        self.assert_class(self.inspect(), 'D')

    def test_handoff_bound_matches_export_contract(self):
        import r15_deimv2
        self.assertEqual(r15_deimv2.CHECKPOINT_AP_SANITY_BOUND, 2e-3)

    def test_rf_pre_resume_history_is_verified_using_actual_windows_filename(self):
        folder = self.job / self.rf
        history = 'metrics.before-resume-20261129-170500.csv'
        (folder / history).write_bytes((folder / 'metrics.csv').read_bytes())
        for which in ('final', 'best'):
            name = which + '/acceptance.json'
            acceptance = get(folder, name)
            acceptance['historical_native']['metrics_csv_path'] = 'C:\\repo\\run\\' + history
            write(folder, name, acceptance)
        refresh_index(self.job, self.rf)
        self.assert_class(self.inspect(), 'B')

    def test_invalid_gzip_with_matching_manifest_is_rejected(self):
        folder = self.job / self.deim
        path = 'best-score/predictions/V09_replace_slot.json.gz'
        write(folder, path, b'not a gzip stream')
        score = get(folder, 'best-score/report.json')
        score['results']['V09_replace_slot']['prediction_sha256'] = sha(folder, path)
        write(folder, 'best-score/report.json', score)
        refresh_index(self.job, self.deim)
        self.assert_class(self.inspect(), 'D')

    def test_nonfixed_fusion_recipe_even_with_updated_manifest(self):
        folder = self.job / self.deim
        score = get(folder, 'best-score/report.json')
        score['results']['V09_replace_slot']['config']['candidate_weight'] = 3
        write(folder, 'best-score/report.json', score)
        refresh_index(self.job, self.deim)
        self.assert_class(self.inspect(), 'D')

    def test_process_failure_and_incomplete_cleanup_rejected(self):
        folder = self.job / self.deim
        name = f'evidence/logs/{self.deim}-train-20261129-003316/process.json'
        process = get(folder, name)
        process['CleanupOk'] = False
        process['ActiveProcessesAfterCleanup'] = 1
        write(folder, name, process)
        refresh_index(self.job, self.deim)
        self.assert_class(self.inspect(), 'D')

    def test_upstream_write_detected_during_hashing(self):
        original = gate.Reader.hash
        changed = False

        def mutate(reader, name):
            nonlocal changed
            value = original(reader, name)
            if not changed:
                changed = True
                write(self.job, 'unexpected-live-write.txt', b'writer appeared')
            return value

        with patch.object(gate.Reader, 'hash', mutate):
            self.assert_class(self.inspect(), 'E')

    def test_recovery_output_inside_upstream_or_training_refused(self):
        self.legacy()
        for output in [self.job / 'report.json', self.root / 'runs/rgbdt/run/report.json']:
            with self.subTest(output=output):
                self.assert_class(self.inspect(allow_recovery=True, recovery_output=output), 'D')
                self.assertFalse(output.exists())

    def test_cli_exit_codes_and_json_output(self):
        observation = self.root / 'live.json'
        output = self.root / 'decision.json'
        write(self.root, 'live.json', live(gpu_compute_pids=[456]))
        with patch('sys.stdout', new_callable=__import__('io').StringIO) as stream:
            code = gate.main(['--job', str(self.job), '--live', str(observation), '--output', str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stream.getvalue())['classification'], 'E')
        self.assertEqual(get(self.root, 'decision.json'), json.loads(stream.getvalue()))

    def test_frozen_windows_helper_fallback_proves_same_legacy_bytes(self):
        self.legacy()
        canonical = self.inspect()
        with patch.object(gate, 'legacy_stages_snapshot', gate._legacy_stages_snapshot):
            compatible = self.inspect()
        self.assert_class(compatible, 'C')
        self.assertEqual(canonical['tasks'], compatible['tasks'])


if __name__ == '__main__':
    unittest.main()
