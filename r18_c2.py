"""Conditional C2-A1024, using R17's unchanged DEIM tail lifecycle.

gate is metadata/CPU only and exits 10 for gray, 11 for reject, 12 for incomplete.
parent-check performs the actual CPU EMA transfer only after independent handoff
reverification. GPU entry points need R18 approval, an owned launcher lease and
the matching parent_check.json. Every runtime patch is scoped to this process.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys

import r17_astra_deim as r17
from e05_competition_eval import CLASSES
from r18_handoff import loads

ROOT = Path(__file__).resolve().parent
TASK = 'deimv2-large-1400'
JOB_ID = '20261129-003315'
RECIPE = ROOT / 'mmd_r17_astra_deim_tail.json'
CASES = ('V09_add_candidate', 'V09_replace_slot')  # add wins exact ties
KEYS = ('mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95')
# Frozen before any R15 Final result is read. There are no CLI threshold knobs.
THRESHOLDS = {
    'min_gain_pp': .20, 'min_AP75_delta_pp': 0., 'min_AP90_delta_pp': 0.,
    'raw_rule': 'historical DEIM native raw replay if computable, else absolute floor',
    'raw_absolute_floor': .50, 'nonrare_mean_delta_pp_strictly_greater_than': 0.,
    'excluded_classes': ['ball', 'tricycle'], 'tie_break': 'V09_add_candidate',
}


def read(path):
    return loads(Path(path).read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return r17.digest(path)


def record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def verified(recorded):
    require(sha(recorded['path']) == recorded['sha256'], 'Bound evidence changed: ' + recorded['path'])
    return Path(recorded['path'])


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        import json
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def recipe():
    p = r17.plan(RECIPE)
    require(p['imgsz'] == 1024 and (p['batch_size'], p['accumulate'], p['workers']) == (2, 8, 2),
            'C2-A1024 requires the original fixed 1024 b2a8/w2 tail')
    require(p['upstream_job'] == JOB_ID and p['upstream_task'] == TASK, 'C2 upstream identity differs')
    return p


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Metric must be finite numeric')
    return value


def metric(value):
    require(0 <= number(value) <= 1, 'Metric must be a fraction in [0,1]')
    return value


def decide(score, old_raw=None):
    """Pure R15 score-shape gate; recompute deltas rather than trust summaries."""
    require(score['protocol'] == 'mmd-r15-score-v1' and score['slot'] == 'deim'
            and score['scope'] == 'Train1400/H600' and score['images'] == 600
            and score['training_images'] == 1400 and score['preview'] is False
            and score['health_only'] is False and score['rank_eligible'] is True
            and score['checkpoint_selection_bias'] is False, 'Final H600 score eligibility differs')
    require(score['v09_reproduction']['passed'] is True, 'V09 reproduction failed')
    results = score['results']
    baseline = results['V09']['metrics']
    from r15_score import V09_METRICS
    require(all(abs(metric(baseline[k]) - V09_METRICS[k]) <= 1e-12 for k in KEYS),
            'Frozen V09 metrics differ')
    require(set(baseline['per_class']) == set(CLASSES), 'Baseline per-class coverage differs')
    deltas = {}
    for name in CASES:
        case = results[name]
        require(case['health_only'] is False and case['rank_eligible'] is True and case['images'] == 600,
                'Fusion case is not eligible')
        values = case['metrics']
        require(set(values['per_class']) == set(CLASSES), 'Fusion per-class coverage differs')
        ds = {k: 100 * (metric(values[k]) - baseline[k]) for k in KEYS}
        require(all(abs(number(case['delta_v09_pp'][k]) - ds[k]) < 1e-9 for k in KEYS),
                'Reported fusion deltas differ')
        deltas[name] = ds
    chosen = max(CASES, key=lambda name: deltas[name]['mAP50-95'])
    chosen_metrics = results[chosen]['metrics']
    nonrare = [c for c in CLASSES if c not in THRESHOLDS['excluded_classes']]
    per_class = {c: 100 * (metric(chosen_metrics['per_class'][c]['mAP50-95']) -
                           metric(baseline['per_class'][c]['mAP50-95'])) for c in CLASSES}
    mean = math.fsum(per_class[c] for c in nonrare) / len(nonrare)
    raw = metric(results['candidate_raw']['metrics']['mAP50-95'])
    floor = THRESHOLDS['raw_absolute_floor'] if old_raw is None else metric(old_raw)
    gain = deltas[chosen]['mAP50-95']
    reasons = []
    if gain <= 0:
        status = 'reject'
        reasons.append('Best fixed add/replace gain is nonpositive')
    elif gain < THRESHOLDS['min_gain_pp']:
        status = 'gray'
        reasons.append('Positive gain is below frozen 0.20pp minimum')
    else:
        status = 'pass'
    for key in ('AP75', 'AP90'):
        if deltas[chosen][key] < THRESHOLDS['min_' + key + '_delta_pp']:
            reasons.append('Chosen maximum-gain case has discordant ' + key)
            if status != 'reject':
                status = 'gray'
    if raw < floor:
        status = 'reject'
        reasons.append('Candidate raw mAP is below the frozen raw floor')
    if mean <= 0:
        if status != 'reject':
            status = 'gray'
        reasons.append('Nonrare per-class mean is not positive')
    return {'status': status, 'auto_eligible': status == 'pass', 'chosen_case': chosen,
            'gain_pp': gain, 'deltas_pp': deltas, 'nonrare_mean_delta_pp': mean,
            'per_class_delta_pp': per_class, 'raw_map': raw, 'raw_floor': floor,
            'raw_floor_kind': 'absolute_fallback' if old_raw is None else 'historical_raw_replay',
            'reasons': reasons}


def recheck_handoff(job, path):
    """Re-run the independent artifact verifier; do not infer C from exit != 0.

    Live process exclusion belongs to the launcher. The original live sample is
    retained as evidence, not represented as a new live process/GPU observation.
    """
    import r18_handoff as h
    job, path = Path(job).resolve(), Path(path).resolve()
    report = read(path)
    require(not path.is_relative_to(job), 'Handoff must be independent of upstream')
    require(report['schema'] == 'mmd-r18-handoff-v1' and report['job_id'] == JOB_ID
            and Path(report['job']).resolve() == job and job.name == 'job-' + JOB_ID
            and report.get('accepted') is True and report.get('action') == 'ready'
            and report['classification'] in ('B', 'C') and report['verified'] is True
            and report['originals_preserved'] is True, 'Independent B/C handoff is not accepted')
    if report['classification'] == 'C':
        recovery_path = Path(report['recovery_report']).resolve()
        require(not recovery_path.is_relative_to(job), 'Recovery is not independent')
        recovery = read(recovery_path)
        require(recovery == report, 'Accepted C recovery report differs')
    before = h.inventory(job)
    reader = h.Reader(job)
    launch, plan, stages = (reader.json(n + '.json') for n in ('launch', 'plan', 'stages'))
    require(launch['job_id'] == JOB_ID and plan['schema'] == 'mmd-r15-queue-v1', 'Upstream plan identity differs')
    specs = plan['tasks']
    require(len(specs) == len(h.TASKS) and {s['id'] for s in specs} == set(h.TASKS), 'Upstream tasks differ')
    require(set(stages) == {task + '-' + stage for task in h.TASKS for stage in h.STAGES},
            'Upstream stage set differs')
    tasks = [h.verify_task(reader, s['id'], s, launch, plan, stages) for s in specs]
    require(tasks[0]['stems'] == tasks[1]['stems'], 'Upstream H600 coverage differs')
    for item in tasks:
        del item['stems']
    status, code = reader.json('status.json'), reader.exit('exit_code.txt')
    h.terminal_check(reader, tasks, status, code)
    require(tasks == report['tasks'] and status == report['original']['status']
            and code == report['original']['exit_code'], 'Reverified upstream handoff differs')
    expected_class = 'C' if any(t['exceptions'] for t in tasks) else 'B'
    require(report['classification'] == expected_class, 'Handoff classification differs')
    for key in ('control_sha256', 'failure_sha256'):
        for name, digest in report['original'][key].items():
            require(reader.sha(name) == digest, 'Upstream terminal evidence changed: ' + name)
    require(h.inventory(job) == before, 'Upstream changed during handoff recheck')
    return report


def parent_contract(report, effective, expected_recipe):
    """Pure checks against archived actual configuration, not a proposed recipe."""
    require(report['checkpoint_epoch'] == 100 and report['checkpoint_selection_bias'] is False
            and report['h600_training_overlap'] is False and report['preview'] is False
            and report['training_images'] == 1400 and report['images'] == 600
            and report['candidate_family'] == 'deim', 'Parent is not fixed Final100/H600')
    ident = report['identity']
    require(ident['protocol'] == 'mmd-r15-deimv2-run-v1'
            and ident['run'] == f'mmd-r15-{TASK}-{JOB_ID}-queue'
            and ident['recipe'] == expected_recipe, 'Parent run/recipe identity differs')
    require(expected_recipe['imgsz'] == 1024 and expected_recipe['epochs'] == 100
            and expected_recipe['training_images'] == 1400 and expected_recipe['validation_images'] == 600,
            'Parent recipe is not original1024 Final100')
    require(effective['epoches'] == 100 and effective['eval_spatial_size'] == [1024, 1024]
            and effective['use_ema'] is True and effective['num_classes'] == 12
            and effective['remap_mscoco_category'] is False, 'Actual parent configuration differs')
    for key in ('train_dataloader', 'val_dataloader'):
        ops = effective[key]['dataset']['transforms']['ops']
        resize = [v['size'] for v in ops if v['type'] == 'Resize']
        require(resize == [[1024, 1024]], 'Actual parent resize differs')
    require(effective['train_dataloader']['collate_fn']['base_size'] == 1024
            and effective['train_dataloader']['collate_fn']['base_size_repeat'] is None,
            'Actual parent collate resolution differs')
    return ident


def validate_parent_checkpoint(checkpoint, expected_identity):
    """Inspect the identity read from the real CPU-loaded parent before transfer."""
    require(checkpoint['r15_identity'] == expected_identity, 'Actual parent checkpoint identity differs')
    require(type(checkpoint['last_epoch']) is int and checkpoint['last_epoch'] == 99,
            'Actual parent checkpoint is not Final100')
    require(isinstance(checkpoint['ema']['module'], dict) and checkpoint['ema']['module']
            and number(checkpoint['ema']['updates']) > 0, 'Actual parent EMA is absent')
    require('decoder.anchors' in checkpoint['ema']['module']
            and 'decoder.valid_mask' in checkpoint['ema']['module'], 'Parent EMA derived buffers absent')


def historical_raw():
    """Replay old native DEIM raw with the actual submit/competition scorer.

    The inventory's single-member metric may include NMS, so it is never used as
    a raw metric. Missing assets explicitly select .50; corrupt assets fail.
    """
    import r15_score as scorer
    from e05_competition_eval import Box, score_competition, validation_images
    from postproc_eval import submit
    index_path = ROOT / 'docs/MMD_R14_assets.json'
    index = read(index_path)
    asset = next(a for a in index['train1400_assets'] if a['id'] == 'DEIM-Native-Final')
    sources = [asset['candidate'], index['h600']['truth'], index['h600']['manifest']]
    missing = [s['path'] for s in sources if not (ROOT / s['path']).is_file()]
    if missing:
        return {'map': None, 'kind': 'absolute_fallback', 'absolute_floor': .50,
                'reason': 'Historical raw replay assets unavailable', 'missing': missing,
                'index': record(index_path)}
    for source in sources:
        require(sha(ROOT / source['path']) == source['sha256'], 'Historical replay asset SHA256 differs')
    stems = [p.stem for p in validation_images(ROOT / index['h600']['manifest']['path'], ROOT)]
    raw = scorer.read(ROOT / asset['candidate']['path'])
    for key in (asset.get('json_selector') or '').split('.'):
        if key:
            raw = raw[key]
    truth_raw = scorer.read(ROOT / index['h600']['truth']['path'])[index['h600'].get('truth_selector', 'truth')]
    require(set(raw) == set(truth_raw) == set(stems), 'Historical raw H600 coverage differs')
    def boxes(rows):
        return [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows]
    truth = {s: boxes(truth_raw[s]) for s in stems}
    predictions = {s: submit(boxes(raw[s]), 0) for s in stems}
    result = score_competition(truth, predictions)
    return {'map': metric(result['mAP50-95']), 'kind': 'historical_raw_replay',
            'postprocess': 'postproc_eval.submit(raw, 0); no NMS; R14 manifest order',
            'sources': [record(ROOT / s['path']) for s in sources], 'index': record(index_path)}


def gate(upstream, output, handoff=None):
    output, job = Path(output).resolve(), Path(upstream).resolve()
    require(not output.is_relative_to(job), 'Gate output must be independent of upstream')
    if output.exists():
        raise FileExistsError(output)
    p = recipe()
    result = {'schema': 'mmd-r18-c2-gate-v1', 'candidate': 'C2-A1024',
              'thresholds': deepcopy(THRESHOLDS), 'recipe': p, 'source': record(__file__),
              'recipe_source': record(RECIPE), 'upstream': str(job), 'auto_eligible': False,
              'status': 'incomplete', 'parent_transfer': 'not_run', 'cuda_admitted': False,
              'parent_check_path': str(output.parent / 'c2-parent/parent_check.json'),
              'checked_utc': datetime.now(timezone.utc).isoformat(),
              'limitations': ['Launcher must hold exclusion and recheck live before each workload',
                              'Metric gate is not CPU parent-transfer or CUDA lifecycle admission']}
    try:
        require(handoff is not None, 'Independent --handoff report is required')
        accepted = recheck_handoff(job, handoff)
        task = job / TASK
        report = read(task / 'final/report.json')
        effective = read(task / 'effective_config.yml')
        parent_contract(report, effective, r17.base(p))
        # Hash only here; never unpickle a parent in gate.
        parent = ROOT / p['parent']
        require(sha(parent) == report['checkpoint_sha256'], 'Real parent checkpoint SHA256 differs')
        require(sha(parent.parent / 'effective_config.yml') == sha(task / 'effective_config.yml'),
                'Real parent effective configuration differs from sealed archive')
        old = historical_raw()
        decision = decide(read(task / 'final-score/report.json'), old['map'])
        result.update(decision, historical_raw=old, handoff=record(handoff),
                      classification=accepted['classification'], parent=record(parent),
                      evidence={name: record(task / name) for name in
                                ('final/report.json', 'final/native-score.json', 'final-score/report.json',
                                 'effective_config.yml', 'artifact_index.json')})
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        result.update(status='incomplete', auto_eligible=False, reasons=[type(error).__name__ + ': ' + str(error)])
    write_new(output, result)
    return result


def checked_gate(path, handoff, parent_required=False):
    g = read(path)
    require(g['schema'] == 'mmd-r18-c2-gate-v1' and g['candidate'] == 'C2-A1024'
            and g['thresholds'] == THRESHOLDS and g['recipe'] == recipe()
            and g['auto_eligible'] is True and g['status'] == 'pass', 'C2 gate did not pass frozen conditions')
    require(g['source'] == record(__file__) and g['recipe_source'] == record(RECIPE),
            'Gate runtime/recipe source differs')
    require(Path(handoff).resolve() == verified(g['handoff']), 'Handoff path differs from frozen gate')
    recheck_handoff(g['upstream'], handoff)
    for item in g['evidence'].values():
        verified(item)
    verified(g['parent'])
    old = g['historical_raw']
    verified(old['index'])
    for source in old.get('sources', []):
        verified(source)
    recalculated = decide(read(g['evidence']['final-score/report.json']['path']), old['map'])
    require(all(g[k] == v for k, v in recalculated.items()), 'Frozen gate decision differs')
    if parent_required:
        parent = read(g['parent_check_path'])
        require(parent['schema'] == 'mmd-r18-c2-parent-v1' and parent['passed'] is True
                and parent['gate'] == record(path) and parent['handoff'] == g['handoff']
                and parent['parent'] == g['parent'] and parent['cuda_initialized'] is False
                and parent['torch_threads'] == parent['torch_interop_threads'] == 1
                and parent['before']['priority_class'] == 0x4000
                and parent['before']['cuda_visible_devices'] == '-1'
                and parent['parent_identity'] == read(g['evidence']['final/report.json']['path'])['identity']
                and parent['transfer']['parent_epoch'] == 100 and parent['transfer']['parent_state'] == 'ema'
                and parent['source'] == record(__file__),
                'Matching actual CPU parent-check artifact required')
    return g


def check_gpu_approval(path, operation, handoff):
    from r18_control import check_approval
    approval = check_approval(path, operation)
    require(os.environ.get('MMD_R18_GPU_LEASE') == 'owned', 'R18 launcher GPU lease is not owned')
    if read(handoff)['classification'] == 'C':
        require(approval.get('allow_known_archive_recovery') is True, 'C recovery is not approved')


def cpu_constraints():
    # Separate CLI processes only: thread/priority constraints precede torch import.
    require('torch' not in sys.modules, 'CPU operation requires a fresh process before torch import')
    from r17_astra_cpu import constrain
    before = constrain()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not torch.cuda.is_initialized(), 'CPU operation initialized CUDA')
    return torch, before


def parent_check(output, approval, handoff, gate_path):
    check_gpu_approval(approval, 'c2_smoke', handoff)
    g = checked_gate(gate_path, handoff)
    output = Path(output).resolve()
    require(output / 'parent_check.json' == Path(g['parent_check_path']), 'Parent-check output differs from frozen gate')
    torch, before = cpu_constraints()
    p = recipe()
    report = read(g['evidence']['final/report.json']['path'])
    parent_contract(report, read(g['evidence']['effective_config.yml']['path']), r17.base(p))
    require(report['identity']['recipe_sha256'] == sha(ROOT / p['base_recipe'])
            and report['identity']['data_manifest_sha256'] == sha(ROOT / r17.base(p)['data_root'] / 'manifest.json'),
            'Real parent recipe/data manifest identity differs')
    from r15_deimv2 import run_source_digest  # parent identity records the training-time source hashes
    for name, digest in report['identity']['source_sha256'].items():
        source = (ROOT / name).resolve()
        require(source.is_relative_to(ROOT) and run_source_digest(name) == digest,
                'Real parent runtime source differs: ' + name)
    ck = torch.load(g['parent']['path'], map_location='cpu', weights_only=False)
    validate_parent_checkpoint(ck, report['identity'])
    del ck
    output.mkdir(parents=True, exist_ok=False)
    cfg, _ = r17.setup(p, output, cpu=True)
    transfer = r17.transfer_parent(cfg.model, g['parent']['path'])
    require(not torch.cuda.is_initialized(), 'CPU transfer initialized CUDA')
    verified(g['parent']); verified(g['handoff'])
    result = {'schema': 'mmd-r18-c2-parent-v1', 'passed': True, 'gate': record(gate_path),
              'handoff': g['handoff'], 'parent': g['parent'], 'parent_identity': report['identity'],
              'source': record(__file__), 'transfer': transfer, 'before': before,
              'model_forward': 'not_run', 'cuda_admitted': False, 'cuda_initialized': False,
              'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads()}
    write_new(output / 'parent_check.json', result)
    return result


def binding(gate_path, handoff):
    # lifecycle performs the full recheck once immediately before invoking R17.
    g = read(gate_path)
    return {'gate': record(gate_path), 'handoff': record(handoff),
            'parent_check': record(g['parent_check_path']), 'source': record(__file__)}


@contextmanager
def lifecycle(bound, approval=None, stop_file=None, output=None):
    """Scoped R17 checks/identity and an epoch-entry cooperative-stop hook."""
    g = checked_gate(verified(bound['gate']), verified(bound['handoff']), parent_required=True)
    verified(bound['parent_check']); verified(bound['source'])
    originals = {name: getattr(r17, name) for name in ('upstream_ready', 'require_approval', 'identity')}
    parent_record = {'parent_sha256': g['parent']['sha256'],
                     'artifact_index_sha256': g['evidence']['artifact_index.json']['sha256'],
                     'r18_binding': bound}
    def upstream(p):
        require(p == g['recipe'], 'Runtime C2 recipe changed')
        return parent_record
    def authorized(p, path, operation):
        require(p == g['recipe'] and path == approval, 'Runtime approval/recipe differs')
        check_gpu_approval(path, {'cuda_smoke': 'c2_smoke', 'train': 'c2_train'}[operation],
                           bound['handoff']['path'])
    def identity(p, parent):
        return {**originals['identity'](p, parent), 'r18_c2': bound}
    # Importing this helper is stdlib-only. Patch its exported factory because
    # R17 imports it locally inside fit. Stop is checked before each new epoch;
    # the preceding R17 checkpoint + epochs.jsonl have then both been persisted.
    import r11_deim_runtime as runtime
    original_epoch = runtime.epoch_function
    def epoch_factory(*args, **kwargs):
        epoch_fn, extra = original_epoch(*args, **kwargs)
        def epoch(*ea, **ek):
            if stop_file and Path(stop_file).is_file():
                r17.write(Path(output) / 'stopped.json', {'reason': 'cooperative stop before next epoch',
                          'resume': str(Path(output) / 'last.pth'), 'binding': bound})
                raise SystemExit(75)
            return epoch_fn(*ea, **ek)
        return epoch, extra
    r17.upstream_ready, r17.require_approval, r17.identity = upstream, authorized, identity
    runtime.epoch_function = epoch_factory
    try:
        yield g['recipe']
    finally:
        for name, value in originals.items():
            setattr(r17, name, value)
        runtime.epoch_function = original_epoch


def fit(output, approval, handoff, gate_path, until_epoch=0, resume=False, smoke=None, stop_file=None):
    require(until_epoch in (0, 1, 2), 'Only full training or epoch1/2 smoke is supported')
    check_gpu_approval(approval, 'c2_smoke' if until_epoch else 'c2_train', handoff)
    bound = binding(gate_path, handoff)
    if stop_file and Path(stop_file).is_file():
        raise SystemExit(75)
    with lifecycle(bound, approval, stop_file, output) as p:
        return r17.fit(p, Path(output), approval, resume=resume, interrupt_after=until_epoch, smoke=smoke)


def collect(run, output, approval, handoff, gate_path, preview=False):
    check_gpu_approval(approval, 'c2_smoke' if preview else 'c2_train', handoff)
    with lifecycle(binding(gate_path, handoff), approval) as p:
        return r17.collect(p, Path(run), Path(output), approval, preview=preview)


def native_score(output):
    report = read(Path(output) / 'report.json')
    bound = report['identity']['r18_c2']
    cpu_constraints()
    with lifecycle(bound) as p:
        require(report['identity'] == r17.identity(p, r17.upstream_ready(p)), 'C2 export identity differs')
        return r17.native_score(p, Path(output))


def admit(run, output):
    bound = read(Path(output) / 'report.json')['identity']['r18_c2']
    with lifecycle(bound) as p:
        return r17.admit(p, Path(run), Path(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('gate', 'parent-check', 'fit', 'collect', 'native_score', 'admit'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--handoff', type=Path)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--until-epoch', type=int, choices=(1, 2), default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', type=Path)
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--stop-file', type=Path)
    a = parser.parse_args(argv)
    needed = {'gate': ('upstream',), 'parent-check': ('approval', 'handoff', 'gate'),
              'fit': ('approval', 'handoff', 'gate'), 'collect': ('run', 'approval', 'handoff', 'gate'),
              'native_score': (), 'admit': ('run',)}
    for name in needed[a.operation]:
        if getattr(a, name) is None:
            parser.error('--' + name + ' is required for ' + a.operation)
    if a.operation == 'gate':
        if os.name == 'nt':
            from r17_astra_cpu import constrain
            constrain()
        result = gate(a.upstream, a.output, a.handoff)
        print('C2 gate ' + result['status'] + ': ' + str(a.output), flush=True)
        return {'pass': 0, 'gray': 10, 'reject': 11, 'incomplete': 12}[result['status']]
    if a.operation == 'parent-check':
        parent_check(a.output, a.approval, a.handoff, a.gate)
    elif a.operation == 'fit':
        if not a.until_epoch and a.smoke is None:
            parser.error('--smoke admission is required for full training')
        fit(a.output, a.approval, a.handoff, a.gate, a.until_epoch, a.resume, a.smoke, a.stop_file)
    elif a.operation == 'collect':
        collect(a.run, a.output, a.approval, a.handoff, a.gate, a.preview)
    elif a.operation == 'native_score':
        native_score(a.output)
    else:
        admit(a.run, a.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
