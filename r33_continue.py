"""One fixed five-epoch R33 continuation block, preserving the complete optimizer state.

Run each block in a fresh output root:

  python r33_continue.py prepare --parent runs/ops/r33-best93/train --output runs/ops/r33-cont-100-105
  python r33_continue.py fit     --parent runs/ops/r33-best93/train --output runs/ops/r33-cont-100-105
  python r33_continue.py collect --parent runs/ops/r33-best93/train --output runs/ops/r33-cont-100-105
  python r33_continue.py score   --parent runs/ops/r33-best93/train --output runs/ops/r33-cont-100-105

Later blocks use the prior block's train directory as --parent. H600 remains an
evaluation holdout; endpoint selection is fixed by the prepared five-epoch plan.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import r33_deimv2 as R33
import r28_deimv2 as R
import r28_managed_worker as M
from r11_deim import ROOT, write_json
from r11_deim_runtime import assert_fp32, capture_rng, cpu_state, restore_rng
from r12_deim_transforms import configure_workers
from r4b_collect_candidates import digest

B = R.base
PLAN_SOURCE = R33.PLAN
BASE_CONFIG = R33.PARENT_CONFIG
CONTINUATION_PROTOCOL = 'mmd-r33-continuation-v1'
BLOCK_EPOCHS = 5
MAX_ENDPOINT = 120
SOURCE_FILES = tuple(dict.fromkeys((
    *R.SOURCES, 'r28_managed_worker.py', 'r28_recovery.py',
    'r33_deimv2.py', 'r33_score.py', 'r33_continue.py',
    'mmd_r33_best93.json', 'mmd_r28_deimv2_x.json',
)))
VERSIONS = {'numpy': '1.26.4', 'scikit-learn': '1.7.2', 'joblib': '1.6.0', 'ensemble-boxes': '1.0.11'}


def read(path):
    return json.loads(Path(path).read_bytes())


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCE_FILES}


def full_context():
    frozen = R33.read(PLAN_SOURCE)
    if digest(BASE_CONFIG) != frozen['parent_recipe_sha256']:
        raise ValueError('Original R33 parent recipe SHA differs')
    full_recipe = R.plan(R33.parent_args(frozen))
    root_parent_identity = R33.parent_identity(frozen, full_recipe)
    root_r33_identity = R33.child_identity(frozen, root_parent_identity)
    if (frozen['endpoint_epoch'] != 100 or full_recipe['epochs'] != 100
            or full_recipe['training_images'] != 1400 or full_recipe['validation_images'] != 600
            or (full_recipe['batch_size'], full_recipe['accumulate']) != (2, 8)):
        raise ValueError('The frozen R33 Train1400 recipe differs')
    return frozen, full_recipe, root_r33_identity


def endpoint_of(complete):
    epoch = complete.get('endpoint_epoch', complete.get('epoch'))
    if type(epoch) is not int:
        raise ValueError('Parent complete.json has no integer endpoint epoch')
    return epoch


def parent_checkpoint(parent_dir, complete, full_recipe, endpoint):
    path = parent_dir / 'last.pth'
    if not path.is_file():
        raise FileNotFoundError(f'Parent complete checkpoint is missing: {path}')
    declared = complete.get('checkpoint_path')
    if declared and Path(declared).resolve() != path.resolve():
        raise ValueError('Parent complete.json points to a different checkpoint')
    checkpoint_sha = digest(path)
    declared_sha = complete.get('checkpoint_sha256')
    if declared_sha != checkpoint_sha:
        raise ValueError('Parent complete.json checkpoint SHA differs')
    if endpoint not in (100, 105, 110, 115) or endpoint + BLOCK_EPOCHS > MAX_ENDPOINT:
        raise ValueError(f'Parent endpoint must be 100, 105, 110, or 115; found {endpoint}')
    load_recipe = {**full_recipe, 'epochs': endpoint}
    identity = complete.get('identity')
    if not isinstance(identity, dict):
        raise ValueError('Parent complete.json is missing its full-state identity')
    state = B.load_checkpoint(path, identity, load_recipe)
    if state['last_epoch'] + 1 != endpoint or state['r15_identity'] != identity:
        raise ValueError('Parent checkpoint epoch or identity differs from complete.json')
    precision = M.precision(state)
    lrs = [float(group['lr']) for group in state['optimizer']['param_groups']]
    if not lrs or not all(math.isfinite(lr) and lr > 0 for lr in lrs):
        raise ValueError('Parent checkpoint has invalid optimizer group learning rates')
    return path, checkpoint_sha, identity, state, precision, lrs


def validate_parent_lineage(parent_dir, complete, parent_identity, endpoint,
                            full_recipe, root_r33_identity, source_sha256):
    if parent_identity.get('protocol') == 'mmd-r33-best93-v1':
        if endpoint != 100 or parent_identity != root_r33_identity:
            raise ValueError('Initial continuation requires the completed frozen R33 endpoint100')
        return
    if parent_identity.get('protocol') != CONTINUATION_PROTOCOL:
        raise ValueError('Parent is not a completed R33 or R33-continuation checkpoint')
    if (parent_identity.get('r33_root_identity') != root_r33_identity
            or parent_identity.get('r33_recipe') != R33.read(PLAN_SOURCE)
            or parent_identity.get('full_recipe') != full_recipe
            or parent_identity.get('endpoint_epoch') != endpoint
            or parent_identity.get('source_sha256') != source_sha256):
        raise ValueError('Prior continuation lineage, full recipe, or source hashes differ')
    prior_root = parent_dir.parent
    prior_plan = prior_root / 'plan.json'
    if not prior_plan.is_file():
        raise ValueError('Prior continuation plan.json is missing')
    record = read(prior_plan)
    if record.get('identity') != parent_identity or record.get('endpoint_epoch') != endpoint:
        raise ValueError('Prior continuation plan differs from its complete checkpoint')
    if complete.get('endpoint_epoch') != endpoint:
        raise ValueError('Prior continuation completion endpoint differs')


def build_plan(parent_dir, output_dir):
    parent_dir = parent_dir.resolve()
    output_dir = output_dir.resolve()
    if not (parent_dir / 'last.pth').is_file() or not (parent_dir / 'complete.json').is_file():
        raise ValueError('--parent must be a completed training directory with last.pth and complete.json')
    if output_dir == parent_dir or parent_dir in output_dir.parents or output_dir in parent_dir.parents:
        raise ValueError('--output must be a separate root, outside the parent training directory')
    frozen, full_recipe, root_r33_identity = full_context()
    complete_path = parent_dir / 'complete.json'
    complete = read(complete_path)
    start_epoch = endpoint_of(complete)
    endpoint_epoch = start_epoch + BLOCK_EPOCHS
    parent_path, parent_sha, parent_identity, state, precision, group_lrs = parent_checkpoint(
        parent_dir, complete, full_recipe, start_epoch)
    sources = source_hashes()
    validate_parent_lineage(parent_dir, complete, parent_identity, start_epoch,
                            full_recipe, root_r33_identity, sources)
    identity = {
        'protocol': CONTINUATION_PROTOCOL,
        'run': output_dir.name,
        'parent': {
            'train_dir': str(parent_dir),
            'endpoint_epoch': start_epoch,
            'checkpoint_sha256': parent_sha,
            'complete_sha256': digest(complete_path),
            'identity_protocol': parent_identity['protocol'],
            'identity_sha256': object_sha(parent_identity),
        },
        'r33_root_identity': root_r33_identity,
        'r33_recipe': frozen,
        'r33_recipe_sha256': digest(PLAN_SOURCE),
        'full_recipe': full_recipe,
        'full_recipe_sha256': digest(BASE_CONFIG),
        'start_epoch': start_epoch,
        'endpoint_epoch': endpoint_epoch,
        'start_group_lrs': group_lrs,
        'scheduler': {
            'protocol': 'saved-group-lr-cosine-half-v1',
            'steps_per_epoch': full_recipe['training_images'] // full_recipe['batch_size'],
            'epochs': BLOCK_EPOCHS,
            'endpoint_fraction_of_actual_group_lr': 0.5,
            'clock': 'continue global R33 microbatch clock; start from last committed optimizer group LR',
        },
        'augmentation': {
            'policy_epoch': [4, full_recipe['flat_epoch'], endpoint_epoch],
            'copyblend_epochs': [4, endpoint_epoch],
            'copyblend_prob': 0.5,
            'mosaic_mixup_end_epoch': full_recipe['flat_epoch'],
            'mosaic_mixup': 'off after epoch 50',
            'no_aug_epoch': full_recipe['no_aug_epoch'],
        },
        'source_sha256': sources,
    }
    result = {
        'schema': 'mmd-r33-continuation-plan-v1',
        'parent_train_dir': str(parent_dir),
        'parent_checkpoint_path': str(parent_path.resolve()),
        'parent_checkpoint_sha256': parent_sha,
        'parent_complete_sha256': digest(complete_path),
        'parent_identity': parent_identity,
        'parent_precision': precision,
        'start_epoch': start_epoch,
        'endpoint_epoch': endpoint_epoch,
        'full_recipe': full_recipe,
        'r33_recipe': frozen,
        'start_group_lrs': group_lrs,
        'identity': identity,
        'source_sha256': sources,
    }
    del state
    return result


def prepare(parent_dir, output_dir):
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f'--output must be a new continuation root: {output_dir}')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    full_recipe = full_context()[1]
    B.runtime(full_recipe)
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU parent admission unexpectedly initialized CUDA')
    plan = build_plan(parent_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / 'plan.json', plan)
    write_json(output_dir / 'prepare.json', {
        'passed': True,
        'protocol': CONTINUATION_PROTOCOL,
        'parent_train_dir': plan['parent_train_dir'],
        'parent_checkpoint_sha256': plan['parent_checkpoint_sha256'],
        'parent_complete_sha256': plan['parent_complete_sha256'],
        'start_epoch': plan['start_epoch'],
        'endpoint_epoch': plan['endpoint_epoch'],
        'actual_group_lrs': plan['start_group_lrs'],
        'checkpoint_precision': plan['parent_precision'],
        'cuda_initialized': False,
        'source_sha256': plan['source_sha256'],
    })
    return plan


def load_plan(parent_dir, output_dir):
    parent_dir = parent_dir.resolve()
    output_dir = output_dir.resolve()
    plan_path = output_dir / 'plan.json'
    if not plan_path.is_file():
        raise FileNotFoundError('Run prepare first; continuation plan.json is missing')
    plan = read(plan_path)
    if (plan.get('schema') != 'mmd-r33-continuation-plan-v1'
            or plan.get('parent_train_dir') != str(parent_dir)
            or plan.get('identity', {}).get('run') != output_dir.name
            or plan.get('source_sha256') != source_hashes()):
        raise ValueError('Continuation plan, source files, or parent path changed')
    current_complete = parent_dir / 'complete.json'
    current_last = parent_dir / 'last.pth'
    if (digest(current_complete) != plan['parent_complete_sha256']
            or digest(current_last) != plan['parent_checkpoint_sha256']):
        raise ValueError('Frozen parent checkpoint changed after prepare')
    return plan


def configured(plan, run_dir):
    """Reuse the R28 model/data config and R33 medium-stage augmentation policy."""
    full_recipe = plan['full_recipe']
    cfg = R.configuration(full_recipe, run_dir, write=True)
    loader = cfg.yaml_cfg['train_dataloader']
    policy = loader['dataset']['transforms']['policy']
    collate = loader['collate_fn']
    endpoint = plan['endpoint_epoch']
    if (policy['epoch'] != [4, full_recipe['flat_epoch'], full_recipe['epochs']-full_recipe['no_aug_epoch']]
            or collate['copyblend_epochs'] != [4, full_recipe['epochs']-full_recipe['no_aug_epoch']]
            or collate['copyblend_prob'] != 0.5 or collate['mixup_epochs'] != [4, full_recipe['flat_epoch']]
            or collate['base_size_repeat'] is not None):
        raise ValueError('Frozen R33 medium augmentation policy differs')
    policy['epoch'][-1] = endpoint
    collate['copyblend_epochs'] = [4, endpoint]
    # Keep the R33 stop_epoch at the original medium-to-no-multiscale boundary.
    if collate['stop_epoch'] != full_recipe['epochs']-full_recipe['no_aug_epoch']:
        raise ValueError('R33 stop_epoch boundary differs')
    cfg.tuning = cfg.resume = None
    effective = deepcopy(read(run_dir / 'effective_config.yml'))
    effective['train_dataloader'] = deepcopy(loader)
    write_json(run_dir / 'r33-continuation-effective.json', {
        'config': effective,
        'continuation': plan['identity'],
    })
    return cfg


class TailSchedule:
    """Global-clock cosine from actual saved group LRs to half over this block."""
    def __init__(self, spec):
        self.start_epoch = spec['start_epoch']
        self.endpoint_epoch = spec['endpoint_epoch']
        self.iter_per_epoch = spec['scheduler']['steps_per_epoch']
        self.start_lrs = list(spec['start_group_lrs'])
        self.end_lrs = [lr * 0.5 for lr in self.start_lrs]
        self.last_iter = self.start_epoch * self.iter_per_epoch - 1

    def progress(self, current_iter):
        total = (self.endpoint_epoch - self.start_epoch) * self.iter_per_epoch
        return (current_iter + 1 - self.start_epoch * self.iter_per_epoch) / total

    def expected_lrs(self, last_iter):
        if last_iter == self.start_epoch * self.iter_per_epoch - 1:
            fraction = 1.0
        else:
            p = self.progress(last_iter)
            fraction = 0.75 + 0.25 * math.cos(math.pi * p)
        return [lr * fraction for lr in self.start_lrs]

    def step(self, current_iter, optimizer):
        if current_iter != self.last_iter + 1:
            raise ValueError('Continuation scheduler must advance the restored global clock once per batch')
        p = self.progress(current_iter)
        if not 0 < p <= 1:
            raise ValueError('Continuation scheduler exceeded its fixed five-epoch interval')
        fraction = 0.75 + 0.25 * math.cos(math.pi * p)
        if len(optimizer.param_groups) != len(self.start_lrs):
            raise ValueError('Optimizer group count differs from the frozen start LRs')
        for group, lr in zip(optimizer.param_groups, self.start_lrs, strict=True):
            group['lr'] = lr * fraction
        self.last_iter = current_iter
        return optimizer

    def state_dict(self):
        return {
            'protocol': 'saved-group-lr-cosine-half-v1',
            'start_epoch': self.start_epoch,
            'endpoint_epoch': self.endpoint_epoch,
            'iter_per_epoch': self.iter_per_epoch,
            'start_lrs': self.start_lrs,
            'end_lrs': self.end_lrs,
            'last_iter': self.last_iter,
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        expected['last_iter'] = state.get('last_iter')
        if state != expected:
            raise ValueError('Continuation scheduler state differs from its prepared plan')
        last_iter = int(state['last_iter'])
        if not (self.start_epoch * self.iter_per_epoch - 1 <= last_iter
                < self.endpoint_epoch * self.iter_per_epoch):
            raise ValueError('Continuation scheduler checkpoint position is out of range')
        self.last_iter = last_iter


def solver_for(plan, run_dir, previous, resume_current):
    import torch
    from engine.misc import dist_utils
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine

    full_recipe = plan['full_recipe']
    cfg = configured(plan, run_dir)
    dist_utils.setup_seed(full_recipe['seed'])
    solver = BaseSolver(cfg)
    solver.train()
    configure_workers(cfg)
    count = len(solver.train_dataloader)
    if (count != full_recipe['training_images'] // full_recipe['batch_size']
            or len(solver.val_dataloader.dataset) != 600
            or len(solver.train_dataloader.dataset) != 1400):
        raise ValueError('R33 Train1400/H600 loader split or batch changed')

    state_for_solver = {k: v for k, v in previous.items() if k != 'lr_scheduler'}
    solver.load_state_dict(state_for_solver)
    tail = TailSchedule(plan['identity'])
    if resume_current:
        tail.load_state_dict(previous['lr_scheduler'])
    solver.lr_scheduler = tail

    expected_epoch = (previous['last_epoch'] + 1)
    lrs = [float(group['lr']) for group in solver.optimizer.param_groups]
    expected_lrs = tail.expected_lrs(tail.last_iter)
    previous_lrs = [float(group['lr']) for group in previous['optimizer']['param_groups']]
    solver_steps = max(float(value['step']) for value in solver.optimizer.state.values())
    previous_steps = max(float(value['step']) for value in previous['optimizer']['state'].values())
    if (len(lrs) != len(expected_lrs)
            or any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15) for a, b in zip(lrs, expected_lrs))
            or lrs != previous_lrs or solver_steps != previous_steps
            or solver.last_epoch + 1 != expected_epoch
            or solver.ema.updates != previous['ema']['updates']
            or solver.scaler.state_dict() != previous['scaler']):
        raise ValueError('Restored model, EMA, scaler, LR, or continuation clock differs')
    if resume_current and solver.lr_scheduler.last_iter != previous['lr_scheduler']['last_iter']:
        raise ValueError('Restored continuation scheduler position differs')
    if not resume_current:
        expected_start = plan['start_group_lrs']
        if len(lrs) != len(expected_start) or any(
                not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15) for a, b in zip(lrs, expected_start)):
            raise ValueError('Parent optimizer groups did not restore their actual saved LRs')
    B.verify_qkv_masks(solver.model.state_dict(), previous['model'])
    B.verify_qkv_masks(solver.ema.module.state_dict(), previous['ema']['module'])
    if expected_epoch < plan['start_epoch'] or expected_epoch > plan['endpoint_epoch']:
        raise ValueError('Restored epoch is outside the prepared continuation interval')
    restore_rng(previous['rng'])
    return solver, cfg, det_engine


def load_current(plan, run_dir):
    path = run_dir / 'last.pth'
    if path.is_file():
        load_recipe = {**plan['full_recipe'], 'epochs': plan['endpoint_epoch']}
        state = B.load_checkpoint(path, plan['identity'], load_recipe)
        if state['last_epoch'] + 1 > plan['endpoint_epoch']:
            raise ValueError('Current continuation checkpoint exceeds its endpoint')
        M.precision(state)
        return state, True
    parent_dir = Path(plan['parent_train_dir'])
    parent = read(parent_dir / 'complete.json')
    if (digest(parent_dir / 'complete.json') != plan['parent_complete_sha256']
            or digest(parent_dir / 'last.pth') != plan['parent_checkpoint_sha256']):
        raise ValueError('Parent checkpoint changed after prepare')
    load_recipe = {**plan['full_recipe'], 'epochs': plan['start_epoch']}
    state = B.load_checkpoint(parent_dir / 'last.pth', plan['parent_identity'], load_recipe)
    if state['last_epoch'] + 1 != plan['start_epoch'] or parent['identity'] != plan['parent_identity']:
        raise ValueError('Parent checkpoint no longer matches the prepared boundary')
    M.precision(state)
    return state, False


def complete_record(plan, run_dir, state):
    path = run_dir / 'last.pth'
    sha = digest(path)
    lrs = [float(group['lr']) for group in state['optimizer']['param_groups']]
    record = {
        'protocol': CONTINUATION_PROTOCOL,
        'epoch': plan['endpoint_epoch'],
        'start_epoch': plan['start_epoch'],
        'endpoint_epoch': plan['endpoint_epoch'],
        'epochs_in_block': BLOCK_EPOCHS,
        'identity': plan['identity'],
        'checkpoint_path': str(path.resolve()),
        'checkpoint_sha256': sha,
        'optimizer_group_lrs': lrs,
        'parent_checkpoint_sha256': plan['parent_checkpoint_sha256'],
        'parent_complete_sha256': plan['parent_complete_sha256'],
        'full_recipe': plan['full_recipe'],
        'r33_recipe': plan['r33_recipe'],
    }
    return record


def fit(parent_dir, output_dir):
    import torch
    from r11_deim_runtime import epoch_function

    plan = load_plan(parent_dir, output_dir)
    full_recipe = plan['full_recipe']
    B.runtime(full_recipe)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('R33 continuation requires the single CUDA GPU')
    run_dir = output_dir.resolve() / 'train'
    run_dir.mkdir(parents=True, exist_ok=True)
    current, resume_current = load_current(plan, run_dir)
    if resume_current and current['last_epoch'] + 1 == plan['endpoint_epoch']:
        record = complete_record(plan, run_dir, current)
        write_json(run_dir / 'complete.json', record)
        return record

    start_steps = max(float(value['step']) for value in current['optimizer']['state'].values())
    history_best = current.get('r15_best', {'epoch': 0, 'native_coco_ap': -1.0})
    solver, cfg, det_engine = solver_for(plan, run_dir, current, resume_current)
    del current
    epoch_fn, lifecycle_source = epoch_function(det_engine)
    (run_dir / 'continuation_epoch_lifecycle.py').write_text(lifecycle_source, encoding='utf-8')
    path = run_dir / 'last.pth'
    steps = start_steps
    for epoch in range(solver.last_epoch + 1, plan['endpoint_epoch']):
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        solver.train_dataloader.set_epoch(epoch)
        metrics = epoch_fn(True, solver.lr_scheduler, solver.model, solver.criterion,
            solver.train_dataloader, solver.optimizer, solver.device, epoch,
            max_norm=cfg.clip_max_norm, print_freq=cfg.print_freq, ema=solver.ema,
            scaler=solver.scaler, lr_warmup_scheduler=solver.lr_warmup_scheduler,
            writer=solver.writer, accumulate=full_recipe['accumulate'])
        native, _ = det_engine.evaluate(solver.ema.module, solver.criterion, solver.postprocessor,
            solver.val_dataloader, solver.evaluator, solver.device)
        applied = max(float(value['step']) for value in solver.optimizer.state.values())
        count = len(solver.train_dataloader)
        expected_delta = math.ceil(count / full_recipe['accumulate'])
        if (not all(math.isfinite(float(value)) for value in metrics.values())
                or not 0 < native['coco_eval_bbox'][0] <= 1
                or not 0 < applied - steps <= expected_delta
                or solver.ema.updates != (epoch + 1) * expected_delta
                or solver.lr_scheduler.last_iter != (epoch + 1) * count - 1
                or not all(math.isfinite(float(group['lr'])) and float(group['lr']) > 0
                           for group in solver.optimizer.param_groups)):
            raise ValueError(f'Unhealthy continuation epoch {epoch + 1}')
        info = {
            'epoch': epoch + 1,
            'train': metrics,
            'native': native,
            'epoch_seconds': perf_counter() - start,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'optimizer_steps': applied,
            'ema_updates': solver.ema.updates,
            'group_lrs': [float(group['lr']) for group in solver.optimizer.param_groups],
            'selection': 'fixed endpoint only; H600 metrics are diagnostics',
        }
        solver.last_epoch = epoch
        state = cpu_state(solver.state_dict())
        assert_fp32(state['model'], 'model')
        assert_fp32(state['ema'], 'ema')
        assert_fp32(state['optimizer'], 'optimizer')
        state.update(r15_identity=plan['identity'], rng=capture_rng(), r15_best=history_best,
                     r15_telemetry=info)
        M.precision(state)
        B.save_checkpoint(path, state)
        epoch_state = run_dir / f'epoch-{epoch + 1:03}.pth'
        if epoch_state.exists():
            raise FileExistsError(f'Per-epoch full-state checkpoint already exists: {epoch_state}')
        os.link(path, epoch_state)
        info['checkpoint_path'] = str(epoch_state.resolve())
        write_json(run_dir / f'epoch-{epoch + 1:03}.json', info)
        print('R33_CONT_EPOCH', json.dumps(info, allow_nan=False), flush=True)
        steps = applied
        del state

    final = B.load_checkpoint(path, plan['identity'], {**full_recipe, 'epochs': plan['endpoint_epoch']})
    if (final['last_epoch'] + 1 != plan['endpoint_epoch']
            or final['lr_scheduler']['last_iter'] != plan['endpoint_epoch'] * (1400 // full_recipe['batch_size']) - 1):
        raise ValueError('Final full-state checkpoint differs from the prepared endpoint')
    M.precision(final)
    record = complete_record(plan, run_dir, final)
    write_json(run_dir / 'complete.json', record)
    return record


def verify_complete(plan, run_dir):
    complete_path = run_dir / 'complete.json'
    last = run_dir / 'last.pth'
    complete = read(complete_path)
    if (complete.get('identity') != plan['identity']
            or complete.get('endpoint_epoch') != plan['endpoint_epoch']
            or complete.get('epoch') != plan['endpoint_epoch']
            or complete.get('checkpoint_sha256') != digest(last)
            or Path(complete.get('checkpoint_path', '')).resolve() != last.resolve()):
        raise ValueError('Continuation complete.json does not identify the fixed endpoint state')
    state = B.load_checkpoint(last, plan['identity'], {**plan['full_recipe'], 'epochs': plan['endpoint_epoch']})
    if state['last_epoch'] + 1 != plan['endpoint_epoch']:
        raise ValueError('Continuation full-state checkpoint is not at the endpoint')
    M.precision(state)
    return complete, state


def configuration_for_export(plan, run_dir):
    cfg = configured(plan, run_dir)
    cfg.tuning = cfg.resume = None
    return cfg


def collect(parent_dir, output_dir):
    import torch
    from r7_rtdetr import candidate_box

    plan = load_plan(parent_dir, output_dir)
    B.runtime(plan['full_recipe'])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('R33 endpoint export requires the single CUDA GPU')
    run_dir = output_dir.resolve() / 'train'
    complete, ck = verify_complete(plan, run_dir)
    checkpoint_path = run_dir / 'last.pth'
    endpoint = output_dir.resolve() / 'endpoint'
    if endpoint.exists():
        report = read(endpoint / 'report.json')
        if (report.get('identity') != plan['identity']
                or report.get('candidate_sha256') != digest(endpoint / 'candidates.json.gz')
                or report.get('checkpoint_sha256') != complete['checkpoint_sha256']):
            raise ValueError('Conflicting prior continuation endpoint export')
        return report

    cfg = configuration_for_export(plan, run_dir)
    model = cfg.model
    model.load_state_dict(ck['ema']['module'], strict=True)
    fingerprint = B.sha256()
    for key, value in model.state_dict().items():
        if not torch.equal(value, ck['ema']['module'][key]):
            raise ValueError(f'EMA reload differs: {key}')
        fingerprint.update(key.encode())
        fingerprint.update(value.contiguous().numpy().tobytes())
    trained = ck['r15_telemetry']['native']
    del ck
    model.cuda().eval()
    configure_workers(cfg)
    stems = B.prepared(ROOT / plan['full_recipe']['data_root'])['stems']['val']
    images = cfg.val_dataloader.dataset.coco.imgs
    values, posts, dims, records = {}, {}, {}, []
    with torch.inference_mode():
        for samples, targets in cfg.val_dataloader:
            image_id = int(targets[0]['image_id'].item())
            image = images[image_id]
            stem = Path(image['file_name']).stem
            width, height = image['width'], image['height']
            size = torch.stack([target['orig_size'] for target in targets]).cuda()
            raw = model(samples.cuda())
            if (size.tolist() != [[width, height]] or raw['pred_logits'].shape != (1, 300, 12)
                    or raw['pred_boxes'].shape != (1, 300, 4) or stem in values):
                raise ValueError('Native continuation export contract differs')
            post = cpu_state(cfg.postprocessor(raw, size)[0])
            if not all(torch.isfinite(value).all() for value in post.values()):
                raise ValueError('Nonfinite native postprocess output')
            values[stem] = [row for (x, y, X, Y), label, confidence in zip(
                post['boxes'].tolist(), post['labels'].tolist(), post['scores'].tolist())
                if (row := candidate_box(label, (x/width, y/height, X/width, Y/height), confidence)) is not None]
            posts[image_id] = post
            dims[stem] = [width, height]
            records.append({'stem': stem, 'image_id': image_id})
    if set(values) != set(stems) or len(stems) != 600:
        raise ValueError('Continuation export requires exact H600 coverage')

    tmp = output_dir.resolve() / ('endpoint.partial-' + uuid4().hex[:8])
    tmp.mkdir(parents=True, exist_ok=False)
    cache = tmp / 'candidates.json.gz'
    B.save_candidates(cache, {stem: values[stem] for stem in stems})
    B.save_checkpoint(tmp / 'native-post.pth', posts)
    evaluator = cfg.evaluator
    evaluator.update(posts)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    native = evaluator.coco_eval['bbox'].stats.tolist()
    if abs(native[0] - trained['coco_eval_bbox'][0]) > B.CHECKPOINT_AP_SANITY_BOUND:
        raise ValueError('Reloaded continuation native AP differs from fixed endpoint telemetry')
    report = {
        'protocol': 'mmd-r15-candidates-v1',
        'architecture': 'DEIMv2-DINOv3-X',
        'candidate_family': 'deim',
        'images': 600,
        'image_stems': stems,
        'classes': list(B.CLASSES),
        'preview': False,
        'training_images': 1400,
        'h600_training_overlap': False,
        'checkpoint_sha256': complete['checkpoint_sha256'],
        'checkpoint_path': str(checkpoint_path.resolve()),
        'checkpoint_epoch': plan['endpoint_epoch'],
        'checkpoint_selection_bias': True,
        'selection': 'fixed five-epoch continuation endpoint; no H600 checkpoint selection; R33 Best93 lineage retained',
        'candidate_sha256': digest(cache),
        'native_post_sha256': digest(tmp / 'native-post.pth'),
        'loaded_ema_sha256': fingerprint.hexdigest(),
        'identity': plan['identity'],
        'dimensions': dims,
        'records': records,
        'native_coco_at_checkpoint': trained,
        'native_reloaded_full_post': native,
        'inference': {
            'precision': 'FP32',
            'loader': 'official validation RGB square1024/ImageNet normalize',
            'postprocess': 'official flattened query-class top300; threshold0; clip boxes, no NMS',
        },
    }
    write_json(tmp / 'report.json', report)
    tmp.rename(endpoint)
    return report


def continuation_verify_endpoint(output_dir, plan, report):
    identity = report['identity']
    run_dir = output_dir.resolve() / 'train'
    complete_path = run_dir / 'complete.json'
    checkpoint_path = Path(report['checkpoint_path'])
    complete = read(complete_path)
    if (report.get('protocol') != 'mmd-r15-candidates-v1'
            or report.get('architecture') != 'DEIMv2-DINOv3-X'
            or report.get('training_images') != 1400
            or report.get('h600_training_overlap') is not False
            or report.get('checkpoint_epoch') != plan['endpoint_epoch']
            or identity != plan['identity']
            or identity.get('protocol') != CONTINUATION_PROTOCOL
            or not checkpoint_path.is_file()
            or checkpoint_path.resolve() != (run_dir / 'last.pth').resolve()
            or report.get('checkpoint_sha256') != digest(checkpoint_path)
            or complete.get('identity') != identity
            or complete.get('endpoint_epoch') != plan['endpoint_epoch']
            or complete.get('checkpoint_sha256') != report.get('checkpoint_sha256')):
        raise ValueError('Not this fixed R33 continuation endpoint')
    return {
        'protocol': identity['protocol'],
        'parent_checkpoint_sha256': identity['parent']['checkpoint_sha256'],
        'r33_recipe_sha256': identity['r33_recipe_sha256'],
        'endpoint_epoch': plan['endpoint_epoch'],
        'complete_sha256': digest(complete_path),
    }


def score(parent_dir, output_dir):
    plan = load_plan(parent_dir, output_dir)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '2'
    sys.dont_write_bytecode = True
    import r33_score as S
    import r32_astra as A  # Sets CPU visibility and thread caps before numeric imports.
    if 'torch' in sys.modules:
        raise RuntimeError('R33 continuation scorer imported torch')
    for name, expected in VERSIONS.items():
        from importlib.metadata import version
        if version(name) != expected:
            raise RuntimeError(f'Expected {name}=={expected}, found {version(name)}')
    proc = A.psutil.Process()
    proc.nice(A.psutil.BELOW_NORMAL_PRIORITY_CLASS)
    folder = output_dir.resolve() / 'endpoint'
    out = output_dir.resolve() / 'evaluation'
    if not folder.is_dir():
        raise FileNotFoundError('Run collect before score; endpoint export is missing')
    out.mkdir(parents=True, exist_ok=False)
    original_verify = S.verify_endpoint

    def verify_endpoint(P, report):
        return continuation_verify_endpoint(output_dir, plan, report)

    S.verify_endpoint = verify_endpoint
    start = perf_counter()
    try:
        with A.threadpool_limits(limits=2):
            if not all(thread['num_threads'] <= 2 for thread in A.threadpool_info()):
                raise RuntimeError('Fusion scoring thread count exceeds two')
            result = S.score(A, folder, out)
            if 'torch' in sys.modules:
                raise RuntimeError('Fusion scorer imported torch')
            result.update(exit_code=0, code_sha256=A.P.sha(__file__), seconds=perf_counter()-start,
                          versions=VERSIONS, python=sys.version, workers=0,
                          threads=A.threadpool_info(), continuation_endpoint=plan['endpoint_epoch'])
            tmp = out / 'report.tmp'
            A.R.save(tmp, result)
            tmp.replace(out / 'report.json')
    finally:
        S.verify_endpoint = original_verify
    print(f"R33 continuation E{plan['endpoint_epoch']} - V16: {result['fusion_vs_oof']['V16']['delta_pp']['mAP50-95']:+.6f} pp")
    print(out / 'report.json')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('prepare', 'fit', 'collect', 'score'))
    parser.add_argument('--parent', required=True, type=Path, help='completed parent train directory')
    parser.add_argument('--output', required=True, type=Path, help='new root for this five-epoch block')
    args = parser.parse_args(argv)
    if not __debug__ or os.name != 'nt' or Path.cwd().resolve() != ROOT.resolve():
        parser.error('run from the Windows repository root with assertions enabled')
    if args.mode == 'prepare':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ[key] = '1'
        result = prepare(args.parent, args.output)
        print(json.dumps({'prepared': True, 'start_epoch': result['start_epoch'],
                          'endpoint_epoch': result['endpoint_epoch'],
                          'output': str(args.output.resolve())}, allow_nan=False), flush=True)
        return
    if args.mode == 'fit':
        result = fit(args.parent, args.output)
        print(json.dumps({'complete': True, 'endpoint_epoch': result['endpoint_epoch'],
                          'checkpoint_sha256': result['checkpoint_sha256']}, allow_nan=False), flush=True)
        return
    if args.mode == 'collect':
        result = collect(args.parent, args.output)
        print(json.dumps({'collected': True, 'checkpoint_epoch': result['checkpoint_epoch'],
                          'candidate_sha256': result['candidate_sha256']}, allow_nan=False), flush=True)
        return
    score(args.parent, args.output)


if __name__ == '__main__':
    main()
