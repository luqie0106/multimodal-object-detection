"""Read-only R15 handoff gate. Stdlib only; never starts a workload.

inspect(job, live, recovery_output=None, allow_recovery=False) returns a JSON
object with classification A (active), B (complete), C (verified legacy index
exception), D (failed/missing/corrupt), or E (uncertain/busy), action
wait/ready/stop, accepted and recovered. Only B or C with an exclusive,
independent recovery report has accepted=true. CLI exits 0 for every classified
decision; invalid arguments or failure writing the decision output exit nonzero.

Live schema (all fields required): sampled_utc (UTC ISO), upstream_task_running
(boolean), upstream_processes (array of records with ProcessId or pid),
gpu_query_ok (boolean), gpu_compute_pids (integer array), gpu_mutex_free,
duplicate_downstream, process_query_ok (booleans). The launcher must query the
task and its full descendant process tree, all GPU consumers, and competing
downstream launchers. Queries must succeed; null/unknown is not idle. Samples
expire after 120s on entry. gpu_mutex_free means available to this launcher or
already held by it. The launcher must hold its exclusion lock, resample after
this potentially long verification, and check idle immediately before launch.

Recovery is a new report file outside the upstream job and runs/rgbdt. Original
status, exit codes, indices, logs and failures are preserved byte-for-byte.
No checkpoint is unpickled: recorded runtime inspections, hashes and semantic
cross-checks establish artifact consistency, not a new model execution.
"""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile
import zlib


def _legacy_stages_snapshot(folder, index, name, actual):
    """Frozen Windows compatibility copy of r15_verify_bundle's exact proof.

    Older Windows helpers lack this function. Keep their source untouched;
    prefer the existing canonical helper when it is available.
    """
    if name != 'evidence\\stages.json' or index['files'].get('evidence/stages.json') != actual:
        raise ValueError('Conflicting size/SHA256: ' + name)
    raw = (folder / 'evidence/stages.json').read_bytes()
    label = index['config']['id'] + '-deliver'
    stages = json.loads(raw)
    result = stages[label]
    if result.get('success') is not True or result.get('code') != 0 or result.get('cleanup') is not True:
        raise ValueError('Delivery stage is not successfully completed')
    pattern = (rb'(?m)^  ' + re.escape(json.dumps(label).encode())
               + rb': \{\r?\n(?:    [^\r\n]*\r?\n)*  \}(?:,\r?\n|\r?\n)')
    matches = list(re.finditer(pattern, raw))
    if len(matches) != 1:
        raise ValueError('Cannot reconstruct pre-delivery stages snapshot')
    match = matches[0]
    before, after = raw[:match.start()], raw[match.end():]
    if not match.group().endswith((b',\r\n', b',\n')):
        before = re.sub(rb',(?=\r?\n$)', b'', before)
    previous = before + after
    del stages[label]
    if json.loads(previous) != stages:
        raise ValueError('Pre-delivery stages reconstruction differs')
    return {'bytes': len(previous), 'sha256': hashlib.sha256(previous).hexdigest()}


try:
    from r15_verify_bundle import legacy_stages_snapshot
except ImportError:
    legacy_stages_snapshot = _legacy_stages_snapshot


JOB_ID = '20261129-003315'
TASKS = {'rf-large-1400': 'rf', 'deimv2-large-1400': 'deim'}
CLASSES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball',
           'light', 'garbage can', 'uav', 'tricycle']
BASE = {'Y': 3.5, 'R': 2, 'D': 2, 'F': 4, 'rf_nms': .7, 'iou': .75}
METRICS = {'mAP50-95': .5685991135610517, 'AP50': .8239858891132201,
           'AP75': .6077446148364883, 'AP90': .25553101866756056,
           'AP95': .07586016306948758}
V09_SHA = '8d96c2cec0191bba04bd427d641344f9671dc13897634a6cc1ca2864468b9137'
STAGES = ['prepare', 'train', 'final-collect', 'final-native', 'final-score',
          'final-accept', 'best-collect', 'best-native', 'best-score',
          'best-accept', 'deliver']


class Invalid(ValueError):
    pass


class Ambiguous(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def unique(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, 'Duplicate JSON key: ' + key)
        value[key] = item
    return value


def loads(raw):
    def bad(value):
        raise Invalid('Nonfinite JSON constant: ' + value)
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8-sig')
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad)


def stamp(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def relative(name):
    require(isinstance(name, str) and name, 'Empty/non-string manifest path')
    text = name.replace('\\', '/')
    require(not PureWindowsPath(name).anchor and not text.startswith('/')
            and all(p not in ('', '.', '..') and ':' not in p for p in text.split('/')),
            'Unsafe bundle-relative path: ' + name)
    return text


def record(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


class Reader:
    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def path(self, name):
        path = self.root / relative(name)
        require(path.resolve().is_relative_to(self.root), 'Path escapes job: ' + name)
        require(path.is_file() and not path.is_symlink(), 'Missing/linked file: ' + name)
        return path

    def data(self, name):
        path = self.path(name)
        before = stamp(path)
        raw = path.read_bytes()
        if stamp(path) != before:
            raise Ambiguous('File changed during reading: ' + name)
        return raw

    def json(self, name):
        return loads(self.data(name))

    def hash(self, name):
        if name not in self.hashes:
            path = self.path(name)
            before = stamp(path)
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            if stamp(path) != before:
                raise Ambiguous('File changed during hashing: ' + name)
            self.hashes[name] = {'bytes': before[2], 'sha256': h.hexdigest()}
        return self.hashes[name]

    def sha(self, name):
        return self.hash(name)['sha256']

    def exit(self, name):
        raw = self.data(name).decode('utf-8-sig').strip()
        require(re.fullmatch(r'-?\d+', raw), 'Invalid exit code: ' + name)
        return int(raw)


def inventory(root):
    require(root.is_dir(), 'Missing job directory')
    result = {}
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Symlink in job: ' + str(path))
        if path.is_file():
            result[path.relative_to(root).as_posix()] = stamp(path)
    return result


def parse_utc(value):
    """Parse ISO/.NET UTC without changing the original evidence (Python 3.10)."""
    require(isinstance(value, str) and re.fullmatch(
        r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,7})?(?:Z|\+00:00)', value),
        'Expected an explicit UTC timestamp')
    text = re.sub(r'\.(\d+)', lambda m: '.' + m[1][:6].ljust(6, '0'), value)
    return datetime.fromisoformat(text.replace('Z', '+00:00'))


def live_gate(live):
    if not isinstance(live, dict):
        raise Ambiguous('Missing live observation object')
    flags = ('process_query_ok', 'gpu_query_ok', 'upstream_task_running',
             'gpu_mutex_free', 'duplicate_downstream')
    if any(type(live.get(k)) is not bool for k in flags):
        raise Ambiguous('Live observation requires explicit boolean fields')
    pids = live.get('gpu_compute_pids')
    if not isinstance(pids, list) or any(type(p) is not int or p <= 0 for p in pids) or len(set(pids)) != len(pids):
        raise Ambiguous('Invalid GPU PID array')
    processes = live.get('upstream_processes')
    if not isinstance(processes, list):
        raise Ambiguous('Missing upstream process inventory')
    process_ids = []
    for process in processes:
        if not isinstance(process, dict):
            raise Ambiguous('Upstream processes must be PID records')
        pid = process.get('ProcessId', process.get('pid'))
        if type(pid) is not int or pid <= 0 or process.get('pid', pid) != pid:
            raise Ambiguous('Invalid upstream process identity')
        process_ids.append(pid)
    if len(set(process_ids)) != len(process_ids):
        raise Ambiguous('Duplicate upstream process identity')
    try:
        sampled = parse_utc(live['sampled_utc'])
        age = (datetime.now(timezone.utc) - sampled).total_seconds()
        if sampled.utcoffset().total_seconds() != 0 or not -5 <= age <= 120:
            raise ValueError('stale/non-UTC')
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise Ambiguous('Live sample must be fresh UTC (120 seconds)') from error
    if not live['process_query_ok']:
        raise Ambiguous('Live process query uncertain')
    if live['duplicate_downstream']:
        raise Ambiguous('Duplicate downstream launcher/task present')
    if processes and not live['upstream_task_running']:
        raise Ambiguous('Processes remain but the upstream scheduled task is no longer running')
    if live['upstream_task_running']:
        return 'A'
    if not live['gpu_query_ok']:
        raise Ambiguous('Live GPU query uncertain')
    if pids or not live['gpu_mutex_free']:
        raise Ambiguous('GPU consumer or competing GPU mutex owner present')
    return None


def validate_hash(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Invalid SHA256')


def manifest(reader, prefix):
    index = reader.json(prefix + '/artifact_index.json')
    require(index['state'] == 'completed' and index['config']['id'] == prefix,
            'Artifact index completion/identity differs')
    require(isinstance(index['files'], dict) and index['files'], 'Empty artifact index')
    groups, exceptions = {}, []
    for name, expected in index['files'].items():
        clean = relative(name)
        require(clean != 'artifact_index.json', 'Self-referential artifact index')
        require(isinstance(expected, dict) and set(expected) == {'bytes', 'sha256'}
                and type(expected['bytes']) is int and expected['bytes'] >= 0, 'Invalid manifest record: ' + name)
        validate_hash(expected['sha256'])
        groups.setdefault(clean, []).append(name)
        actual = reader.hash(prefix + '/' + clean)
        if expected != actual:
            # The sole allowed conflicting record is proved by the original helper.
            previous = legacy_stages_snapshot(reader.root / prefix, index, name, actual)
            require(previous == expected, 'Pre-delivery size/SHA256 differs: ' + name)
            exceptions.append({'kind': 'pre_delivery_stages_snapshot', 'entry': name,
                               'previous': previous, 'final': actual})
    folded = set()
    for clean, names in groups.items():
        require(clean.casefold() not in folded, 'Case-colliding manifest paths: ' + clean)
        folded.add(clean.casefold())
        if len(names) > 1:
            require(len(names) == 2 and set(names) == {clean, clean.replace('/', '\\')},
                    'Unknown duplicate path form: ' + clean)
            exceptions.append({'kind': 'separator_duplicate', 'entries': names})
    actual_files = {p.relative_to(reader.root / prefix).as_posix()
                    for p in (reader.root / prefix).rglob('*') if p.is_file()}
    # Old Python indices intentionally omit these; independently validate below.
    extra = actual_files - set(groups) - {'artifact_index.json', 'status.json', 'exit_code.txt'}
    require(all(re.fullmatch(r'failure-\d{8}-\d{6}\.txt', n) for n in extra),
            'Unindexed bundle files: ' + repr(sorted(extra)))
    return index, set(groups), exceptions


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def predictions(reader, name, stems, cap):
    rows = loads(gzip.decompress(reader.data(name)))
    require(isinstance(rows, dict) and set(rows) == set(stems), 'Prediction coverage differs: ' + name)
    count = 0
    for stem, boxes in rows.items():
        require(isinstance(boxes, list) and len(boxes) <= cap, 'Prediction row cap: ' + stem)
        for box in boxes:
            require(isinstance(box, list) and len(box) == 6 and all(finite(x) for x in box), 'Invalid prediction row')
            cls, x, y, w, h, confidence = box
            require(cls == int(cls) and 0 <= cls < 12 and w > 0 and h > 0 and 0 <= confidence <= 1,
                    'Invalid prediction class/geometry/confidence')
            # Historical V09 may contain pre-contract overflow geometry.
            if cap == 300:
                require(min(x-w/2, y-h/2) >= -1e-7 and max(x+w/2, y+h/2) <= 1+1e-7,
                        'Raw prediction outside clipped image')
        count += len(boxes)
    return count


def metric_check(metrics):
    require(all(finite(metrics[k]) and 0 <= metrics[k] <= 1 for k in METRICS), 'Invalid competition metrics')
    require(set(metrics['per_class']) == set(CLASSES), 'Per-class metric coverage differs')
    for values in metrics['per_class'].values():
        require(all(finite(values[k]) and 0 <= values[k] <= 1 for k in METRICS), 'Invalid per-class metrics')


def stages_check(reader, task, root_stages):
    evidence = reader.json(task + '/evidence/stages.json')
    for suffix in STAGES:
        label = task + '-' + suffix
        stage = root_stages[label]
        require(stage == evidence[label], 'Stage snapshot differs: ' + label)
        require(stage['success'] is True and type(stage['code']) is int and stage['code'] == 0
                and stage['cleanup'] is True, 'Unsuccessful stage: ' + label)
        logdir = PureWindowsPath(stage['logs']).name
        require(re.fullmatch(re.escape(label) + r'-\d{8}-\d{6}', logdir), 'Wrong stage log identity')
        prefix = task + '/evidence/logs/' + logdir + '/'
        process = reader.json(prefix + 'process.json')
        require(type(process['Code']) is int and process['Code'] == 0
                and process['CodeHex'] == '0x00000000' and process['CleanupOk'] is True
                and type(process['ActiveProcessesAfterCleanup']) is int
                and process['ActiveProcessesAfterCleanup'] == 0
                and process['TimedOut'] is False and process['JobQueryError'] is None,
                'Process did not exit cleanly: ' + label)
        require(type(process['RootPid']) is int and process['RootPid'] > 0, 'Missing process identity')
        require(parse_utc(process['EndedUtc']) >= parse_utc(process['StartedUtc']), 'Invalid process times')
        require(reader.exit(prefix + 'exit_code.txt') == 0, 'Stage log exit differs')
        for stream in ('stdout', 'stderr'):
            require(PureWindowsPath(process[stream.capitalize() + 'Path']).name == stream + '.log',
                    'Invalid process stream path')
            reader.hash(prefix + stream + '.log')


def native_check(reader, prefix, family, report, acceptance):
    native = reader.json(prefix + '/native-score.json')
    if family == 'deim':
        require(native['protocol'] == 'mmd-r15-deimv2-native-score-v1' and native['images'] == 600
                and native['preview'] is False and native['checkpoint_selection_bias'] == report['checkpoint_selection_bias'],
                'DEIM native identity differs')
        for key in ('full_post', 'converted'):
            stats = native[key]['coco_eval_bbox']
            require(len(stats) == 12 and all(finite(x) and -1 <= x <= 1 for x in stats)
                    and native[key]['max_dets'] == [1, 10, 100], 'Invalid native COCO stats')
        delta = native['full_post']['coco_eval_bbox'][0] - report['native_coco_at_checkpoint']['coco_eval_bbox'][0]
        # Keep equal to r15_deimv2.CHECKPOINT_AP_SANITY_BOUND (cross-path AP is not bitwise-reproducible).
        require(abs(delta) <= 2e-3 and abs(native['checkpoint_ap_delta'] - delta) <= 1e-12,
                'Native AP does not reproduce checkpoint evaluation')
        require(abs(native['conversion_ap_delta'] - (native['converted']['coco_eval_bbox'][0] -
                native['full_post']['coco_eval_bbox'][0])) <= 1e-12, 'Native conversion delta differs')
        require(reader.sha(prefix + '/native-post.pth') == report['native_post_sha256'], 'Native post SHA256 differs')
    else:
        require(acceptance['native'] == native, 'RF acceptance native differs')
        for name in ('full_post', 'converted'):
            item = native[name]
            require(item['passed'] is True and item['contract']['max_dets'] == [1, 10, 100], 'RF native parity failed')
            require(item['max_abs_differences'] and all(finite(v) and 0 <= v <= 1e-6 for v in item['max_abs_differences'].values()),
                    'RF native parity delta failed')
        history = acceptance['historical_native']
        histname = PureWindowsPath(history['metrics_csv_path']).name
        require(re.fullmatch(r'metrics(?:\.before-resume-\d{8}-\d{6})?\.csv', histname), 'Unexpected native history file')
        base = prefix.rsplit('/', 1)[0]
        require(history['passed'] is True and reader.sha(base + '/' + histname) == history['metrics_csv_sha256'],
                'Native history hash failed')
        matches = []
        keys = {'map': 'val/ema_mAP_50_95', 'map_50': 'val/ema_mAP_50', 'map_75': 'val/ema_mAP_75'}
        for path in sorted((reader.root / base).glob('metrics*.csv')):
            for row in csv.DictReader(io.StringIO(reader.data(base + '/' + path.name).decode('utf-8-sig'))):
                if row.get('epoch') == str(report['checkpoint_epoch'] - 1) and row.get('val/ema_mAP_50_95'):
                    matches.append(tuple(float(row[v]) for v in keys.values()))
        require(matches and len(set(matches)) == 1, 'Missing/conflicting native epoch history')
        for (key, _), value in zip(keys.items(), matches[0]):
            delta = native['full_post']['native'][key] - value
            require(finite(delta) and abs(delta) < 1e-6 and abs(history['delta'][key] - delta) < 1e-12,
                    'Native training/export history delta differs')
        for stem in report['image_stems']:
            require(reader.hash(prefix + '/images/' + relative(stem) + '.pt')['bytes'] > 0, 'Empty native image evidence')
    return native


def exports_check(reader, task, family, cfg, complete):
    common_stems = None
    for which in ('final', 'best'):
        prefix = task + '/' + which
        report = reader.json(prefix + '/report.json')
        score = reader.json(prefix + '-score/report.json')
        acceptance = reader.json(prefix + '/acceptance.json')
        require(report['protocol'] == 'mmd-r15-candidates-v1' and report['candidate_family'] == family
                and report['training_images'] == 1400 and report['h600_training_overlap'] is False
                and report['preview'] is False and report['checkpoint_selection_bias'] is (which == 'best')
                and report['classes'] == CLASSES, 'Export contract differs: ' + prefix)
        stems = report['image_stems']
        require(isinstance(stems, list) and len(stems) == report['images'] == 600
                and all(isinstance(s, str) and s and relative(s) == s and '/' not in s for s in stems)
                and len({s.casefold() for s in stems}) == 600, 'Invalid H600 coverage')
        if common_stems is not None:
            require(set(stems) == common_stems, 'Final/Best coverage differs')
        common_stems = set(stems)
        require(set(report['dimensions']) == common_stems and len(report['records']) == 600
                and {v['stem'] for v in report['records']} == common_stems
                and len({v['image_id'] for v in report['records']}) == 600, 'Native image metadata differs')
        require(all(len(d) == 2 and all(type(x) is int and x > 0 for x in d) for d in report['dimensions'].values()),
                'Invalid native image dimensions')
        epoch = report['checkpoint_epoch']
        require(type(epoch) is int and (epoch == 100 if which == 'final' else 1 <= epoch <= 100), 'Wrong checkpoint epoch')
        ckpt = ('last.pth' if which == 'final' else 'best.pth') if family == 'deim' else (
            'last.ckpt' if which == 'final' else 'checkpoint_best_ema.pth')
        require(PureWindowsPath(report['checkpoint_path']).name == ckpt, 'Wrong export checkpoint path')
        require(reader.sha(task + '/checkpoints/' + ckpt) == report['checkpoint_sha256'], 'Export checkpoint SHA256 differs')
        if family == 'deim' and which == 'best':
            require(epoch == complete['best']['epoch'], 'Best epoch differs from final selection')
        validate_hash(report['loaded_ema_sha256'])
        require(report['identity']['recipe'] == cfg and report['identity']['run'] == f'mmd-r15-{task}-{JOB_ID}-queue',
                'Export training identity differs')
        config_file = 'mmd_r15_rf_large.json' if family == 'rf' else 'mmd_r15_deimv2.json'
        require(report['identity']['recipe_sha256'] == reader.sha(task + '/evidence/source/' + config_file),
                'Export recipe SHA256 differs')
        for name, expected in report['identity'].get('source_sha256', {}).items():
            require(reader.sha(task + '/evidence/source/' + relative(name)) == expected, 'Export runtime source differs')
        require(reader.sha(prefix + '/candidates.json.gz') == report['candidate_sha256'], 'Candidate SHA256 differs')
        predictions(reader, prefix + '/candidates.json.gz', stems, 300)
        for key in ('candidate_sha256', 'checkpoint_sha256', 'checkpoint_selection_bias'):
            require(score[key] == report[key] == acceptance[key], 'Acceptance/scoring identity differs: ' + key)
        require(acceptance['h600_training_overlap'] is False, 'Acceptance declares training overlap')
        require(score['protocol'] == 'mmd-r15-score-v1' and score['slot'] == family
                and score['scope'] == 'Train1400/H600' and score['preview'] is False
                and score['training_images'] == 1400 and score['images'] == 600
                and set(score['image_stems']) == common_stems and len(score['image_stems']) == 600
                and score['classes'] == CLASSES and score['exit_code'] == 0
                and score['execution'] == {'device': 'cpu', 'numerical_threads': 1}, 'Unified scoring contract differs')
        require(score['health_only'] is False and score['health_reasons'] == [] and all(score[k] is True for k in (
            'fusion_eligible', 'rank_eligible', 'candidate_hash_verified', 'checkpoint_hash_verified', 'candidate_coverage_verified')),
            'Unified scoring eligibility/verification failed')
        require(score['candidate_provenance'] == report and score['candidate_report']['sha256'] == reader.sha(prefix + '/report.json'),
                'Scored candidate provenance differs')
        require(score['native_score_artifact']['sha256'] == reader.sha(prefix + '/native-score.json'), 'Scored native hash differs')
        native_reference = report['native_score_artifact']
        if isinstance(native_reference, dict):
            require(native_reference['path'] == 'native-score.json'
                    and native_reference['sha256'] == reader.sha(prefix + '/native-score.json'), 'Export native reference differs')
        else:
            require(native_reference == 'native-score.json', 'Unknown export native reference')
        native_check(reader, prefix, family, report, acceptance)
        repro = score['v09_reproduction']
        require(repro['passed'] is True and repro['prediction_box_parity'] is True
                and repro['predictions']['sha256'] == V09_SHA and repro['expected_metrics'] == METRICS
                and repro['tolerance'] == 1e-12, 'Fixed V09 reproduction failed')
        require(repro['recipe']['sha256'] == reader.sha(task + '/evidence/source/mmd_r14_v09.json')
                and score['source_index']['sha256'] == reader.sha(task + '/evidence/source/docs/MMD_R14_assets.json'),
                'Frozen scoring source identity differs')
        weight, slot = (4, 'F') if family == 'rf' else (2, 'D')
        common = {'base': BASE, 'slot': family, 'candidate_weight': weight, 'candidate_nms_iou': .7, 'wbf_iou': .75}
        configs = {'V09': BASE,
            'candidate_raw': {'nms_iou': None, 'submit': 'postproc_eval.submit(rows, 0)'},
            'candidate_nms70': {'nms_iou': .7, 'submit': 'postproc_eval.submit(rows, 0)'},
            'V09_add_candidate': {**common, 'operation': 'add', 'total_weight': 11.5 + weight},
            'V09_replace_slot': {**common, 'operation': 'replace', 'replaced_slot': slot, 'total_weight': 11.5}}
        require(set(score['results']) == set(configs) == set(acceptance['competition']), 'Required scoring cases absent/extra')
        for name, config in configs.items():
            item = score['results'][name]
            require(item['config'] == config and item['images'] == 600 and item['health_only'] is False
                    and item['rank_eligible'] is True, 'Fixed fusion/scoring case differs: ' + name)
            metric_check(item['metrics'])
            require(acceptance['competition'][name] == item['metrics'], 'Acceptance metrics differ: ' + name)
            path = prefix + '-score/predictions/' + name + '.json.gz'
            require(reader.sha(path) == item['prediction_sha256'], 'Scored prediction hash differs: ' + name)
            require(predictions(reader, path, stems, 100) == item['rows'], 'Scored row count differs')
            for key, expected in METRICS.items():
                baseline = score['results']['V09']['metrics'][key]
                require(abs(baseline - expected) <= 1e-12 and abs(repro['metrics'][key] - expected) <= 1e-12,
                        'V09 baseline metrics differ')
                require(abs(item['delta_v09_pp'][key] - 100 * (item['metrics'][key] - baseline)) < 1e-9,
                        'Fixed fusion metric delta differs')
    return sorted(common_stems)


def verify_task(reader, task, spec, launch, plan, stages):
    index, indexed, exceptions = manifest(reader, task)
    cfg = index['config']
    family = TASKS[task]
    expected_config, expected_runtime = (('mmd_r15_rf_large.json', 'r15_rf.py') if family == 'rf' else
                                         ('mmd_r15_deimv2.json', 'r15_deimv2.py'))
    require(spec['config'] == expected_config and spec['runtime'] == expected_runtime, 'Unknown upstream recipe/runtime')
    require(spec['slot'] == family and cfg['id'] == task and cfg['epochs'] == 100
            and cfg['training_images'] == 1400 and index['h600_training_overlap'] is False, 'Training recipe differs')
    require(cfg['schema'] == ('mmd-r15-rf-v1' if family == 'rf' else 'mmd-r15-deimv2-v1'), 'Wrong recipe schema')
    if family == 'deim':
        require(cfg['save_epochs'] == [25, 50, 75, 100], 'DEIM checkpoint schedule differs')
    else:
        require(cfg['train']['checkpoint_interval'] == 25, 'RF checkpoint schedule differs')
    require(reader.json(task + '/evidence/plan.json') == plan and reader.json(task + '/evidence/launch.json') == launch,
            'Archived launch/plan differs')
    require(launch['source'], 'Missing launch source manifest')
    for name, digest in launch['source'].items():
        require(reader.sha(task + '/evidence/source/' + relative(name)) == digest.lower(), 'Archived source SHA256 differs: ' + name)
    require(reader.json(task + '/evidence/source/' + relative(spec['config'])) == cfg, 'Archived recipe differs')
    admission = reader.json(task + '/admission.json')
    require(admission['admitted'] is True and admission['config'] == cfg
            and admission['config_sha256'] == launch['source'][spec['config']].lower()
            and admission['runtime_sha256'] == launch['source'][spec['runtime']].lower(), 'Admission identity differs')
    require(admission['epoch1']['completed_epochs'] == 1 and admission['epoch2']['completed_epochs'] == 2
            and all(admission['epoch2'][k] > admission['epoch1'][k] > 0 for k in ('ema_updates', 'optimizer_steps_max')),
            'Smoke admission did not resume')
    stages_check(reader, task, stages)
    checkpoints = (['last.pth', 'best.pth'] + [f'epoch{e:03}.pth' for e in (25, 50, 75, 100)]) if family == 'deim' else (
        ['last.ckpt', 'last_ema.pth', 'checkpoint_best_ema.pth', 'checkpoint_best_total.pth'] +
        [f'checkpoint_{e-1}.ckpt' for e in (25, 50, 75, 100)])
    for name in checkpoints:
        require('checkpoints/' + name in indexed and reader.hash(task + '/checkpoints/' + name)['bytes'] > 0,
                'Required checkpoint missing/empty/unindexed: ' + name)
    complete = reader.json(task + '/complete.json')
    inspection = reader.json(task + '/inspection.json')
    for doc in (complete, inspection):
        require(doc['completed_epochs'] == 100 and doc['checkpoint_sha256'] == reader.sha(task + '/checkpoints/' + checkpoints[0])
                and all(finite(doc[k]) and doc[k] > 0 for k in ('ema_updates', 'optimizer_steps_max')), 'Final100 inspection failed')
    require(complete == inspection, 'Complete/inspection records differ')
    if family == 'deim':
        effective = reader.json(task + '/effective_config.yml')  # R15 writes JSON in this .yml file.
        require(effective['epoches'] == 100, 'DEIM effective epoch target differs')
        provenance = reader.json(task + '/provenance.json')
        require(provenance['identity']['recipe'] == cfg, 'DEIM provenance recipe differs')
        epochs = [loads(line) for line in reader.data(task + '/epochs.jsonl').splitlines() if line.strip()]
        require([r['epoch'] for r in epochs] == list(range(1, 101)), 'DEIM epoch history incomplete/duplicated')
        require(epochs[-1]['best'] == complete['best'] and epochs[-1]['native'] == complete['telemetry']['native'],
                'DEIM final telemetry differs')
    else:
        require(reader.json(task + '/config.json')['identity']['recipe'] == cfg, 'RF training config differs')
        require(reader.json(task + '/progress.json')['completed_epochs'] == 100, 'RF final progress absent')
        reader.hash(task + '/metrics.csv')
    stems = exports_check(reader, task, family, cfg, complete)
    status = reader.json(task + '/status.json')
    require(status['run'] == f'mmd-r15-{task}-{JOB_ID}-queue', 'Task status run differs')
    return {'task': task, 'exceptions': exceptions, 'index_sha256': reader.sha(task + '/artifact_index.json'),
            'files': len(indexed), 'status': status, 'exit_code': reader.exit(task + '/exit_code.txt'), 'stems': stems}


def exact_legacy_error(error, exceptions):
    """No substring matches and no recovery based merely on a nonzero exit."""
    if not isinstance(error, str):
        return False
    allowed = set()
    for item in exceptions:
        if item['kind'] == 'pre_delivery_stages_snapshot':
            allowed.update(prefix + 'evidence\\stages.json' for prefix in
                           ('SHA256 differs: ', 'Size differs: ', 'Conflicting size/SHA256: '))
        elif item['kind'] == 'separator_duplicate':
            allowed.update('Duplicate manifest path: ' + name for name in item['entries'])
    return error in allowed


def terminal_check(reader, results, status, exit_code):
    failed = []
    for result in results:
        task, state, code = result['task'], result['status'], result['exit_code']
        if code == 0:
            require(state['state'] == 'completed', 'Task terminal status/exit disagree')
        else:
            require(code == 1 and state['state'] == 'failed'
                    and exact_legacy_error(state.get('error'), result['exceptions']),
                    'Unrecognized task failure: ' + task)
            require(list((reader.root / task).glob('failure-*.txt')), 'Original task failure evidence is missing')
            failed.append({'id': task, 'error': state['error']})
        for path in sorted((reader.root / task).glob('failure-*.txt')):
            # A failure from any previous attempt is not silently ignored.
            text = reader.data(task + '/' + path.name).decode('utf-8-sig').strip()
            require(code == 1 and text in (state.get('error'), 'ValueError: ' + state.get('error', '')),
                    'Unknown/original failure evidence: ' + str(path))
    require(not list(reader.root.glob('failure-*.txt')), 'Top-level launcher failure is not an index-only exception')
    # PowerShell's empty List piped to ConvertTo-Json emits no JSON at all.
    raw_failures = reader.data('failures.json')
    failures = loads(raw_failures) if raw_failures.decode('utf-8-sig').strip() else []
    if failures is None:
        failures = []
    elif isinstance(failures, dict):
        failures = [failures]  # PowerShell serializes a singleton pipeline as an object.
    require(isinstance(failures, list) and sorted(failures, key=lambda r: r['id']) == sorted(failed, key=lambda r: r['id']),
            'Failure ledger differs or includes unknown failures')
    require(status.get('detail', '') == '', 'Unknown terminal launcher detail')
    require(exit_code == (1 if failed else 0) and status['state'] == ('failed' if failed else 'completed'),
            'Unknown job failure or terminal exit/status mismatch')


def write_report(path, result, job):
    path = Path(path).resolve()
    output_location(path, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects existing upstream hard-link aliases.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return str(path)


def output_location(path, job):
    require(not path.is_relative_to(job), 'Recovery report must be outside upstream job')
    require(not any(a == 'runs' and b == 'rgbdt' for a, b in zip(path.parts, path.parts[1:])),
            'Recovery report must be outside training runs')
    require(path.suffix == '.json', 'Recovery output must be a new JSON report file')


def decision_fields(result):
    result['accepted'] = result['ready']
    result['recovered'] = bool(result['ready'] and result['classification'] == 'C' and result['recovery_report'])
    result['action'] = 'ready' if result['ready'] else 'wait' if result['classification'] == 'A' else 'stop'
    return result


def write_decision(path, result, job):
    """Atomically refresh the launcher's own decision file, never an upstream file."""
    path = Path(path)
    require(not path.is_symlink(), 'Decision output must not be a symlink')
    path = path.resolve()
    output_location(path, Path(job).resolve())
    require(not result.get('recovery_report') or path != Path(result['recovery_report']).resolve(),
            'Decision output must differ from recovery report')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.', suffix='.tmp',
                                         encoding='utf-8', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def inspect(job, live, recovery_output=None, allow_recovery=False):
    """Classify the exact R15 queue using live observations and immutable assets."""
    job = Path(job).resolve()
    result = {'schema': 'mmd-r18-handoff-v1', 'job_id': JOB_ID, 'job': str(job),
              'classification': 'E', 'ready': False, 'verified': False, 'recovery_report': None,
              'originals_preserved': True, 'recheck_live_before_launch': True,
              'checked_utc': datetime.now(timezone.utc).isoformat(), 'reasons': []}
    before = None
    try:
        if isinstance(live, (str, Path)):
            try:
                live = loads(Path(live).read_bytes())
            except (OSError, ValueError, TypeError) as error:
                raise Ambiguous('Missing/malformed live observation: ' + str(error)) from error
        result['live'] = live
        if live_gate(live) == 'A':
            if (job/'exit_code.txt').exists():
                raise Ambiguous('Upstream has a terminal exit record but related/unknown processes remain')
            result.update(classification='A', reasons=['Upstream task/process is active'])
            return decision_fields(result)
        require(job.name == 'job-' + JOB_ID, 'Unexpected upstream job directory')
        reader = Reader(job)
        before = inventory(job)
        status = reader.json('status.json')
        require(status['job_id'] == JOB_ID and status['kind'] == 'Queue', 'Job status identity differs')
        if status['state'] in ('running', 'initializing'):
            raise Ambiguous('Upstream status is active but no live process was established')
        exit_code = reader.exit('exit_code.txt')
        launch, plan, stages = (reader.json(n + '.json') for n in ('launch', 'plan', 'stages'))
        require(launch['job_id'] == JOB_ID and launch['kind'] == 'Queue' and plan['schema'] == 'mmd-r15-queue-v1',
                'Launch/plan identity differs')
        specs = plan['tasks']
        require(len(specs) == len(TASKS) and {t['id'] for t in specs} == set(TASKS), 'Unexpected/missing queue tasks')
        require(set(stages) == {task + '-' + s for task in TASKS for s in STAGES}, 'Missing/unknown stage records')
        results = [verify_task(reader, t['id'], t, launch, plan, stages) for t in specs]
        require(results[0]['stems'] == results[1]['stems'], 'RF/DEIM H600 sets differ')
        for item in results:
            del item['stems']
        result['tasks'] = results
        terminal_check(reader, results, status, exit_code)
        result['original'] = {'status': status, 'exit_code': exit_code,
            'control_sha256': {n: reader.sha(n) for n in before if '/' not in n},
            'failure_sha256': {n: reader.sha(n) for n in before if re.search(r'(^|/)failure[^/]*\.(json|txt)$', n)}}
        if inventory(job) != before:
            raise Ambiguous('Upstream files changed during verification')
        result['verified'] = True
        has_exception = any(t['exceptions'] for t in results)
        result['classification'] = 'C' if has_exception else 'B'
        result['ready'] = not has_exception
        result['reasons'] = ['All required upstream assets and terminal stages verified']
        if has_exception:
            result['reasons'].append('Only exactly verified legacy index exceptions remain')
            if allow_recovery:
                require(recovery_output is not None, 'Recovery requires a new independent output report')
                result['ready'] = True
                result['recovery_report'] = str(Path(recovery_output).resolve())
                write_report(recovery_output, decision_fields(result), job)
    except Ambiguous as error:
        result.update(classification='E', ready=False, verified=False, reasons=[str(error)])
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, EOFError, zlib.error) as error:
        changed = False
        if before is not None:
            try:
                changed = inventory(job) != before
            except (OSError, ValueError):
                changed = True
        result.update(classification='E' if changed else 'D', ready=False, verified=False,
                      reasons=[('Upstream changed during verification: ' if changed else '') + type(error).__name__ + ': ' + str(error)])
    return decision_fields(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, type=Path)
    parser.add_argument('--live', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--allow-recovery', action='store_true')
    parser.add_argument('--recovery-output', type=Path)
    args = parser.parse_args(argv)
    if args.recovery_output and args.output.resolve() == args.recovery_output.resolve():
        parser.error('--output must differ from --recovery-output')
    result = inspect(args.job, args.live, args.recovery_output, args.allow_recovery)
    try:
        write_decision(args.output, result, args.job)
    except (OSError, ValueError) as error:
        parser.exit(2, 'Cannot write independent decision: ' + str(error) + '\n')
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
