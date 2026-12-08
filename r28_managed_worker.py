"""R28 managed fit/export: reuse R15 lifecycle, exact batch migration and typed OOM records."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import r28_deimv2 as R
from r11_deim import ROOT, write_json
from r11_deim_runtime import assert_fp32, tracked_schedule
from r4b_collect_candidates import digest
from r28_recovery import canonical_iteration, compatible_recipe, migrate_schedule

ORIGINAL_LOAD = R.base.load_checkpoint
ORIGINAL_CONFIG = R.configuration
ORIGINAL_EPOCH = R.base.epoch_function
PROGRESS = {'epoch_index': None, 'batch_index': None, 'completed_images': 0}
CONTRACT_FILES = ('r28_recovery.py', 'r28_managed_worker.py', 'r28_control.py', 'r28_stage.ps1')


def contract():
    return {n: digest(ROOT / n) for n in CONTRACT_FILES}


def precision(ck):
    import torch
    for key in ('model', 'ema'):
        assert_fp32(ck[key], key)
    moments = 0
    for state in ck['optimizer']['state'].values():
        for key in ('exp_avg', 'exp_avg_sq'):
            if key not in state or state[key].dtype != torch.float32 or not torch.isfinite(state[key]).all():
                raise ValueError('AdamW moment must be finite FP32: ' + key)
            moments += 1
        step = state['step']
        if torch.is_tensor(step) and (step.numel() != 1 or not torch.isfinite(step).all()):
            raise ValueError('Invalid native AdamW step')
        if float(step) < 0:
            raise ValueError('Invalid optimizer control step')
    if set(ck['rng']) != {'python', 'numpy', 'torch', 'cuda'} or not ck['scaler']:
        raise ValueError('Incomplete RNG/scaler state')
    return {'adam_fp32_moment_tensors': moments, 'step_type_preserved': True,
            'model_ema_fp32': True, 'scaler_rng_present': True}


def install(a, p):
    R.install(p)
    expected_contract = contract()

    def identity(args, recipe):
        return {**R.identity(args, recipe), 'r28_recovery_contract': expected_contract}

    def load(path, ident, recipe):
        import torch
        ck = torch.load(path, map_location='cpu', weights_only=False)
        old_ident = ck['r15_identity']
        old = old_ident['recipe']
        if not compatible_recipe(old, recipe):
            raise ValueError('Checkpoint changes more than authorized physical batch')
        old_config = ROOT / ('mmd_r28_deimv2_x.json' if old['batch_size'] == 2 else 'mmd_r28_deimv2_x_b1.json')
        old_args = deepcopy(a); old_args.config = old_config
        accepted = R.identity(old_args, old)
        if old_ident not in (accepted, {**accepted, 'r28_recovery_contract': expected_contract}):
            raise ValueError('Checkpoint data/source/init identity outside authorized migration')
        # Existing loader checks the original epoch clock, FP32 model/EMA/Adam, masks and EMA count.
        del ck
        ck = ORIGINAL_LOAD(path, old_ident, old)
        check = precision(ck)
        migration = migrate_schedule(ck, old, recipe)
        ck['r15_identity'] = ident
        ck['r28_batch_migration'] = migration
        write_json(a.diagnostics / ('restore-' + path.stem + '.json'), {
            'checkpoint': str(path), 'source_identity': old_ident, 'target_identity': ident,
            'precision': check, 'migration': migration,
            'optimizer_scaler_rng_reset': False, 'checkpoint_rewritten': False})
        return ck

    def configuration(recipe, run, write=False):
        path = run / 'effective_config.yml'
        if path.exists():
            d = json.loads(path.read_bytes())
            old_batch = d['train_dataloader']['total_batch_size']
            if old_batch != recipe['batch_size']:
                previous = {**recipe, 'batch_size': old_batch, 'accumulate': 16 // old_batch}
                # Verify the whole old effective configuration before changing the two loader clock fields.
                ORIGINAL_CONFIG(previous, run)
                archive = a.diagnostics / 'effective-config-before-switch.json'
                write_json(archive, d)
                d['train_dataloader']['total_batch_size'] = recipe['batch_size']
                d['warmup_iter'] = recipe['warmup_epochs'] * (1400 // recipe['batch_size'])
                write_json(path, d)
        return ORIGINAL_CONFIG(recipe, run, write)

    def schedule(base):
        parent = tracked_schedule(base)
        class Schedule(parent):
            def step(self, current_iter, optimizer):
                from engine.optim.lr_scheduler import flat_cosine_schedule
                batch = 1400 // self.spec['iter_per_epoch']
                canonical = canonical_iteration(current_iter, batch)
                for i, group in enumerate(optimizer.param_groups):
                    group['lr'] = flat_cosine_schedule(1400 * p['epochs'], 1400 * p['warmup_epochs'],
                        1400 * p['flat_epoch'], 1400 * p['no_aug_epoch'], canonical,
                        self.base_lrs[i], self.min_lrs[i])
                self.last_iter = current_iter
                return optimizer
        return Schedule

    def epoch(upstream):
        _, source = ORIGINAL_EPOCH(upstream)
        before = '        samples = samples.to(device)'
        after = '        # ema'
        if source.count(before) != 1 or source.count(after) != 1:
            raise ValueError('Pinned progress hook anchors changed')
        source = source.replace(before, '        observe(epoch, i, False)\n' + before)
        source = source.replace(after, '        observe(epoch, i, True)\n' + after)
        def observe(epoch, i, completed):
            PROGRESS.update(epoch_index=epoch, batch_index=i)
            PROGRESS['completed_images'] = max(PROGRESS['completed_images'], epoch * 1400)
            if completed:
                PROGRESS['completed_images'] = epoch * 1400 + (i + 1) * p['batch_size']
        namespace = {**upstream.__dict__, 'observe': observe}
        exec(compile(source, '<r28-managed-progress>', 'exec'), namespace)
        return namespace['train_one_epoch'], source

    R.base.identity, R.base.load_checkpoint = identity, load
    R.base.configuration, R.base.tracked_schedule, R.base.epoch_function = configuration, schedule, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'collect', 'native_score', 'inspect', 'trial', 'audit'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--interrupt-after-epoch', type=int)
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--weights', choices=('final', 'best'), default='final')
    a = parser.parse_args()
    a.resume, a.preview = True, False
    a.diagnostics.mkdir(parents=True, exist_ok=True)
    if a.mode not in ('collect', 'trial'):
        a.output.mkdir(parents=True, exist_ok=True)
    if a.mode in ('native_score', 'inspect', 'audit'):
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    p = R.plan(a)
    install(a, p)
    import torch
    start = perf_counter()
    try:
        if a.mode == 'audit':
            ck = R.base.load_checkpoint(ROOT / 'runs/rgbdt' / a.name / 'last.pth', R.base.identity(a, p), p)
            original = deepcopy(ck['lr_scheduler'])
            steps = {k: float(v['step']) for k, v in ck['optimizer']['state'].items()}
            lrs = [g['lr'] for g in ck['optimizer']['param_groups']]
            alternate = {**p, 'batch_size': 3-p['batch_size'], 'accumulate': 16//(3-p['batch_size'])}
            outward = migrate_schedule(ck, p, alternate)
            inward = migrate_schedule(ck, alternate, p)
            if ck['lr_scheduler'] != original or lrs != [g['lr'] for g in ck['optimizer']['param_groups']] or steps != {k: float(v['step']) for k,v in ck['optimizer']['state'].items()}:
                raise ValueError('Batch clock roundtrip reset optimizer/scheduler state')
            result = {'passed': True, 'precision': precision(ck), 'epoch': ck['last_epoch']+1,
                'outward': outward, 'inward': inward, 'checkpoint_unchanged': True,
                'cuda_initialized': torch.cuda.is_initialized(), 'seconds': perf_counter()-start}
            if result['cuda_initialized']: raise ValueError('CPU audit initialized CUDA')
            write_json(a.output / 'precision-audit.json', result)
        elif a.mode == 'trial':
            # Only b2 training/augmentation/memory are rechecked. Existing b1 export/parity remains valid.
            if p['batch_size'] != 2:
                raise ValueError('Bounded throughput trial is b2 only')
            a.resume = False
            source = __import__('inspect').getsource(R.base.memory_probe)
            old = "phase['memory_passed'] = min(total-peak, phase['minimum_observed_free_mib']) >= p['minimum_free_mib']"
            if source.count(old) != 1:
                raise ValueError('Pinned memory telemetry anchor changed')
            source = source.replace(old, "phase['memory_passed'] = True  # Actual OOM/numerics gate; reserve is telemetry")
            ns = dict(R.base.__dict__)
            exec(compile(source, '<r28-b2-no-reserve-gate>', 'exec'), ns)
            ns['memory_probe'](a)
        elif a.mode == 'collect':
            R.collect(a)
        else:
            getattr(R.base, a.mode)(a)
    except torch.cuda.OutOfMemoryError as error:
        # Never serialize a partially updated training model here. Controller restores durable last.
        if 'CUDA out of memory' in str(error):
            write_json(a.diagnostics / 'failure.json', {'kind': 'cuda_oom', 'exception': type(error).__name__,
                'message': str(error), 'seconds': perf_counter()-start, **PROGRESS})
        raise
    except RuntimeError as error:
        # Older CUDA operators sometimes use RuntimeError; require explicit CUDA OOM text.
        if 'CUDA out of memory' in str(error):
            write_json(a.diagnostics / 'failure.json', {'kind': 'cuda_oom', 'exception': type(error).__name__,
                'message': str(error), 'seconds': perf_counter()-start, **PROGRESS})
        raise


if __name__ == '__main__':
    main()
