"""Narrow lifecycle corrections around the pinned official DEIM implementation.

Models, matching, losses, augmentation, EMA and batch training remain upstream.
The patch only adds accumulation and an interrupt callback to its epoch function.
"""
import inspect
from pathlib import Path
import random


def epoch_function(upstream):
    source = inspect.getsource(upstream.train_one_epoch)
    patches = [
        ('    cur_iters = epoch * len(data_loader)',
         '    accumulate = kwargs.pop("accumulate", 1)\n'
         '    boundary = kwargs.pop("boundary", lambda: None)\n'
         '    optimizer.zero_grad()\n    cur_iters = epoch * len(data_loader)'),
        ('        samples = samples.to(device)',
         '        boundary()\n'
         '        do_step = (i + 1) % accumulate == 0 or i + 1 == len(data_loader)\n'
         '        divisor = min(accumulate, len(data_loader) - (i // accumulate) * accumulate)\n'
         '        samples = samples.to(device)'),
        ('            loss = sum(loss_dict.values())',
         '            loss = sum(loss_dict.values()) / divisor'),
        ('            if max_norm > 0:', '            if max_norm > 0 and do_step:'),
        ('            scaler.step(optimizer)\n            scaler.update()\n            optimizer.zero_grad()',
         '            if do_step:\n                scaler.step(optimizer)\n'
         '                scaler.update()\n                optimizer.zero_grad()'),
        ('            optimizer.zero_grad()\n            loss.backward()', '            loss = loss / divisor\n            loss.backward()'),
        ('            optimizer.step()', '            if do_step:\n                optimizer.step()\n                optimizer.zero_grad()'),
        ('        if ema is not None:', '        if ema is not None and do_step:'),
    ]
    for old, new in patches:
        expected = 2 if old == '            if max_norm > 0:' else 1
        if source.count(old) != expected:
            raise ValueError('Pinned DEIM epoch source differs at lifecycle patch: ' + old)
        source = source.replace(old, new)
    namespace = dict(upstream.__dict__)
    exec(compile(source, '<r11-pinned-deim-epoch>', 'exec'), namespace)
    return namespace['train_one_epoch'], source


def cpu_state(value):
    """Snapshot in existing precision; FP16 training state is rejected, never repaired."""
    import torch
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_state(v) for v in value)
    return value


def assert_fp32(value, name='state'):
    import torch
    if torch.is_tensor(value):
        if value.is_floating_point():
            if value.dtype != torch.float32:
                raise ValueError(f'{name} must be FP32')
            # Official D-FINE intentionally stores +inf for invalid derived anchors.
            if not name.endswith('.decoder.anchors') and not torch.isfinite(value).all():
                raise ValueError(f'{name} must be finite')
    elif isinstance(value, dict):
        if 'decoder.anchors' in value:
            anchor, mask = value['decoder.anchors'], value['decoder.valid_mask']
            finite = torch.isfinite(anchor).all(-1, keepdim=True)
            if (not torch.equal(finite, mask) or torch.isnan(anchor).any() or torch.isneginf(anchor).any()):
                raise ValueError('D-FINE derived anchor sentinels disagree with valid_mask')
        for key, item in value.items():
            assert_fp32(item, f'{name}.{key}')
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            assert_fp32(item, f'{name}.{i}')


def capture_rng():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])


def tracked_schedule(base_class):
    class Schedule(base_class):
        def __init__(self, optimizer, **spec):
            super().__init__(optimizer, **spec)
            self.spec = dict(spec)
            self.last_iter = -1

        def step(self, current_iter, optimizer):
            result = super().step(current_iter, optimizer)
            self.last_iter = current_iter
            return result

        def state_dict(self):
            return {'spec': self.spec, 'base_lrs': self.base_lrs,
                    'min_lrs': self.min_lrs, 'last_iter': self.last_iter}

        def load_state_dict(self, state):
            if state['spec'] != self.spec or state['base_lrs'] != self.base_lrs or state['min_lrs'] != self.min_lrs:
                raise ValueError('Resume scheduler recipe differs')
            self.last_iter = state['last_iter']
    return Schedule
