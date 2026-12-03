"""C4 lifecycle: reuse R11 accumulation, explicit CUDA FP16 API, native FP32 state."""
from r11_deim_runtime import assert_fp32, cpu_state, restore_rng, tracked_schedule


def capture_rng():
    """Never initialize CUDA merely to snapshot a CPU check's RNG."""
    import random
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def schedule_class(base):
    """Microbatch clock, LR set before backward. Saved index is zero-based.

    Native warmup formula sees consumed microbatches=index+1, so the first
    boundary has a positive scheduled LR. warmup0 never divides by zero.
    """
    class Schedule(tracked_schedule(base)):
        def step(self, current_iter, optimizer):
            result = base.step(self, current_iter + 1, optimizer)
            self.last_iter = current_iter
            return result
    return Schedule


def epoch_function(upstream):
    from r11_deim_runtime import epoch_function as accumulating_epoch
    _, text = accumulating_epoch(upstream)
    patches = [
        ('        boundary()\n', '        boundary()\n        step_applied = False\n'
         '        if self_lr_scheduler:\n            optimizer = lr_scheduler.step(cur_iters + i, optimizer)\n'),
        ('                scaler.step(optimizer)\n                scaler.update()',
         '                scale_before = scaler.get_scale()\n                scaler.step(optimizer)\n'
         '                scaler.update()\n                step_applied = scaler.get_scale() >= scale_before'),
        ('                optimizer.step()\n', '                optimizer.step()\n                step_applied = True\n'),
        ('        if ema is not None and do_step:', '        if ema is not None and step_applied:'),
        ('        if self_lr_scheduler:\n            optimizer = lr_scheduler.step(cur_iters + i, optimizer)\n        else:\n'
         '            if lr_warmup_scheduler is not None:\n                lr_warmup_scheduler.step()',
         '        if not self_lr_scheduler and lr_warmup_scheduler is not None:\n            lr_warmup_scheduler.step()'),
    ]
    for old, new in patches:
        if text.count(old) != 1:
            raise ValueError('Pinned C4 lifecycle site differs: ' + old)
        text = text.replace(old, new)
    replacements = {
        'with torch.autocast(device_type=str(device), cache_enabled=True):':
            'with torch.cuda.amp.autocast(dtype=torch.float16, cache_enabled=True):',
        'with torch.autocast(device_type=str(device), enabled=False):':
            'with torch.cuda.amp.autocast(enabled=False):',
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError('Pinned C4 AMP site differs: ' + old)
        text = text.replace(old, new)
    # The official nonfinite branch writes NaN.pth to cwd and then continues backward.
    # Reject before any state update, leaving the last durable epoch intact.
    start = text.index("            if torch.isnan(outputs['pred_boxes'])")
    end = text.index('            with torch.cuda.amp.autocast(enabled=False):', start)
    text = text[:start] + (
        "            if not torch.isfinite(outputs['pred_boxes']).all():\n"
        "                raise FloatingPointError('Nonfinite C4 prediction')\n\n") + text[end:]
    for line in ('            loss = sum(loss_dict.values()) / divisor',
                 '            loss : torch.Tensor = sum(loss_dict.values())'):
        if text.count(line) != 1:
            raise ValueError('Pinned C4 loss site differs')
        text = text.replace(line, line + "\n            if not torch.isfinite(loss):\n"
                            "                raise FloatingPointError('Nonfinite C4 loss')")
    namespace = dict(upstream.__dict__)
    exec(compile(text, '<r39-c4-epoch>', 'exec'), namespace)
    return namespace['train_one_epoch'], text


def transforms():
    """0.16 uses upstream legacy hooks; only reuse the proven R12 fix on 0.22.1."""
    import torchvision
    version = torchvision.__version__.split('+')[0]
    if version == '0.16.2':
        return 'native torchvision0.16.2 legacy hooks'
    if version == '0.22.1':
        from r12_deim_transforms import install
        install()
        return 'R12 torchvision0.22.1 hook aliases'
    raise RuntimeError('Unvalidated torchvision hooks: ' + version)


def initialize_worker(worker_id):
    transforms()


def configure_workers(cfg):
    for name in ('train_dataloader', 'val_dataloader'):
        loader = getattr(cfg, name)
        if loader.worker_init_fn not in (None, initialize_worker):
            raise ValueError('Unexpected worker initializer')
        loader.worker_init_fn = initialize_worker


def restore(objects, state):
    """Native optimizer.load_state_dict casts moments to the parameter device/dtype."""
    for name in ('model', 'ema', 'optimizer', 'lr_scheduler', 'scaler'):
        obj = objects[name]
        if name == 'model':
            obj.load_state_dict(state[name], strict=True)
        else:
            obj.load_state_dict(state[name])
    for name in ('model', 'ema', 'optimizer'):
        assert_fp32(objects[name].state_dict(), name)
    if (objects['ema'].updates != state['ema']['updates'] or
            objects['scaler'].state_dict() != state['scaler'] or
            objects['lr_scheduler'].state_dict() != state['lr_scheduler'] or
            [g['lr'] for g in objects['optimizer'].param_groups] !=
            [g['lr'] for g in state['optimizer']['param_groups']]):
        raise ValueError('Epoch restore EMA/scaler/scheduler/LR differs')
    restore_rng(state['rng'])
