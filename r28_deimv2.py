"""R28 X adapter around the verified R15 lifecycle; no accelerator use on import."""
import argparse
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import re
from time import perf_counter

import r15_deimv2 as base
from r11_deim import CLASS_HEAD, DERIVED_BUFFERS, ROOT, write_json
from r11_deim_runtime import assert_fp32, cpu_state, tracked_schedule
from r4b_collect_candidates import digest

SOURCES = ('r28_deimv2.py', 'r15_deimv2.py', 'r11_deim.py', 'r11_deim_runtime.py',
           'r12_deim_transforms.py', 'r7_rtdetr.py', 'r4b_collect_candidates.py',
           'train_bt.py', 'e05_competition_eval.py')
original_identity = base.identity
original_collect = base.collect
original_configuration = base.configuration


def configuration(p, run, write=False):
    cfg = original_configuration(p, run, write)
    # JSON 5e-06 is a number, but YAML1.1 parses it as str (5.0e-06 would be numeric).
    # The file is deliberately JSON; use its exact numeric optimizer configuration.
    cfg.yaml_cfg['optimizer'] = json.loads((run / 'effective_config.yml').read_bytes())['optimizer']
    return cfg


def plan(a):
    p = json.loads(a.config.read_bytes())
    if (p['schema'] != 'mmd-r28-deimv2-x-v1' or p['commit'] != base.COMMIT or
            p['source_archive_sha256'] != base.ARCHIVE_SHA256 or p['epochs'] != 100 or
            p['training_images'] != 1400 or p['validation_images'] != 600 or
            p['imgsz'] not in (1024, 1280) or p['save_epochs'] != [25, 50, 75, 100] or
            (p['batch_size'], p['accumulate']) not in ((2, 8), (1, 16)) or not p['amp'] or
            p['upstream_config'] != 'configs/deimv2/deimv2_dinov3_x_coco.yml' or
            p['initialization']['sha256'] != 'c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f'):
        raise ValueError('Expected pinned R28 X Train1400/H600 final100 recipe')
    if not re.fullmatch(r'mmd-r28-[A-Za-z0-9_.-]+', a.name):
        raise ValueError('R28 run requires its own mmd-r28-* directory')
    return p


def identity(a, p):
    result = original_identity(a, p)
    result['protocol'] = 'mmd-r28-deimv2-x-run-v1'
    result['source_sha256'] = {n: digest(ROOT / n) for n in SOURCES}
    return result


def transfer(model, path):
    from safetensors import safe_open
    from safetensors.torch import load_file
    state = load_file(str(path), device='cpu')
    with safe_open(str(path), framework='pt', device='cpu') as f:
        if f.metadata() != base.ALIASES:
            raise ValueError('X shared-tensor aliases differ')
    for alias, original in base.ALIASES.items():
        if alias in state or original not in state:
            raise ValueError('Unexpected shared tensor layout')
        state[alias] = state[original]
    matched, skipped = {}, []
    for key, target in model.state_dict().items():
        if key in DERIVED_BUFFERS:
            skipped.append(key)
        elif key not in state:
            raise ValueError('Missing pretrained tensor: ' + key)
        elif state[key].shape == target.shape:
            matched[key] = state[key]
        elif CLASS_HEAD.fullmatch(key):
            if state[key].shape[0] != (81 if 'denoising_class_embed' in key else 80):
                raise ValueError('Expected COCO80 X classifier: ' + key)
            skipped.append(key)
        else:
            raise ValueError('Unexpected pretrained shape: ' + key)
    result = model.load_state_dict(matched, strict=False)
    if (set(state) - set(model.state_dict()) or set(result.missing_keys) != set(skipped) or
            result.unexpected_keys or len(skipped) != 17):
        raise ValueError('Expected exactly15 class tensors and2 derived X buffers')
    assert_fp32(model.state_dict())
    base.verify_qkv_masks(model.state_dict())
    return {'matched_tensors': len(matched), 'skipped': skipped, 'restored_aliases': base.ALIASES}


def collect(a):
    original_collect(a)
    path = a.output / 'report.json'
    record = json.loads(path.read_bytes())
    record['architecture'] = 'DEIMv2-DINOv3-X'
    record['inference']['loader'] = f'official validation RGB square{plan(a)["imgsz"]}/ImageNet normalize'
    write_json(path, record)


def install(p):
    """Isolate R28 overrides in this process; shared R15 files stay byte-identical."""
    base.plan, base.identity, base.transfer, base.configuration = plan, identity, transfer, configuration
    # ProbeLoader's sole1024 literal is its shape assertion; make the1280 proposal honest.
    source = inspect.getsource(base.ProbeLoader)
    if source.count('3, 1024, 1024') != 1:
        raise ValueError('R15 probe shape assertion changed')
    namespace = dict(base.__dict__)
    exec(compile(source.replace('3, 1024, 1024', f'3, {p["imgsz"]}, {p["imgsz"]}'),
                 '<r28-probe-shape>', 'exec'), namespace)
    base.ProbeLoader = namespace['ProbeLoader']


def prepare(a):
    """CPU transfer, real1024 loader/inference, small-shape optimizer/EMA save+resume."""
    import torch
    import torchvision
    from importlib.metadata import version
    p = plan(a)
    base.runtime(p)
    from engine.optim import ModelEMA
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from r12_deim_transforms import configure_workers
    torch.set_num_threads(2)
    torch.manual_seed(p['seed'])
    output = ROOT / 'runs/ops/r28-preparation' / a.name
    output.mkdir(parents=True, exist_ok=True)
    cfg = base.configuration(p, output, write=True)
    model = cfg.model.cpu()
    migrated = transfer(model, ROOT / p['initialization']['path'])
    if any(not v.requires_grad for v in model.backbone.parameters()):
        # DINO mask parameters are intentionally non-trainable; inspect named learnable weights.
        frozen = [n for n, v in model.backbone.named_parameters() if not v.requires_grad and not n.endswith('bias_mask')]
        if frozen:
            raise ValueError('Unexpected frozen backbone weights: ' + str(frozen))
    configure_workers(cfg)
    images, targets = next(iter(cfg.val_dataloader))
    if images.shape != (1, 3, p['imgsz'], p['imgsz']):
        raise ValueError('Validation RGB shape differs')
    model.eval()
    start = perf_counter()
    with torch.inference_mode():
        raw = model(images)
        post = cfg.postprocessor(raw, torch.stack([t['orig_size'] for t in targets]))
    if raw['pred_logits'].shape != (1, 300, 12) or raw['pred_boxes'].shape != (1, 300, 4):
        raise ValueError('Native output shape differs')
    if not all(torch.isfinite(v).all() for v in post[0].values()):
        raise ValueError('Nonfinite native CPU inference')
    inference_seconds = perf_counter() - start
    del raw, post, images, targets
    # The CPU lifecycle is an explicit tiny shape, not a claim about CUDA/1024 training.
    images, targets = next(iter(cfg.train_dataloader))
    images = torch.nn.functional.interpolate(images, size=(128, 128), mode='bilinear', align_corners=False)
    optimizer = cfg.optimizer
    # BaseSolver.train() constructs the native scheduler before FlatCosine; this seeds initial_lr.
    _ = cfg.lr_scheduler
    criterion = cfg.criterion
    ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    schedule = tracked_schedule(FlatCosineLRScheduler)(optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=1400 // p['batch_size'], total_epochs=100, warmup_iter=cfg.warmup_iter,
        flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
    scaler = torch.amp.GradScaler('cpu')

    def update(step):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(images, targets=targets)
        losses = criterion(output, targets, epoch=0, step=step, global_step=step, epoch_step=700)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise ValueError('CPU lifecycle loss nonfinite')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        schedule.step(step, optimizer)
        return float(loss.detach())

    first = update(0)
    state = {'model': cpu_state(model.state_dict()), 'ema': cpu_state(ema.state_dict()),
             'optimizer': cpu_state(optimizer.state_dict()), 'scheduler': schedule.state_dict(),
             'scaler': scaler.state_dict(), 'rng': torch.get_rng_state()}
    for key in ('model', 'ema', 'optimizer'):
        assert_fp32(state[key])
    checkpoint = output / 'cpu-lifecycle.pth'
    base.save_checkpoint(checkpoint, state)
    del state
    del optimizer, ema, model, cfg, criterion, schedule, scaler
    # Reconstruct every stateful object, as a new process would at an epoch boundary.
    cfg = base.configuration(p, output)
    model, optimizer, criterion = cfg.model.cpu(), cfg.optimizer, cfg.criterion
    _ = cfg.lr_scheduler
    ema = ModelEMA(model, decay=p['ema_decay'], warmups=p['ema_warmups'])
    schedule = tracked_schedule(FlatCosineLRScheduler)(optimizer, lr_gamma=cfg.lr_gamma,
        iter_per_epoch=1400 // p['batch_size'], total_epochs=100, warmup_iter=cfg.warmup_iter,
        flat_epochs=p['flat_epoch'], no_aug_epochs=p['no_aug_epoch'])
    scaler = torch.amp.GradScaler('cpu')
    restored = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(restored['model'], strict=True)
    ema.load_state_dict(restored['ema'])
    optimizer.load_state_dict(restored['optimizer'])
    schedule.load_state_dict(restored['scheduler'])
    scaler.load_state_dict(restored['scaler'])
    torch.set_rng_state(restored['rng'])
    base.verify_qkv_masks(model.state_dict(), restored['model'])
    for name, state in (('model', model.state_dict()), ('ema', ema.module.state_dict())):
        expected = restored['model'] if name == 'model' else restored['ema']['module']
        if any(not torch.equal(value, expected[key]) for key, value in state.items()):
            raise ValueError('Fresh CPU restore tensor differs: ' + name)
    if schedule.last_iter != 0 or ema.updates != 1 or scaler.state_dict() != restored['scaler']:
        raise ValueError('CPU restored lifecycle state differs')
    del restored
    second = update(1)
    if ema.updates != 2 or max(float(v['step']) for v in optimizer.state.values()) != 2:
        raise ValueError('CPU resumed optimizer/EMA did not advance')
    record = {'identity': identity(a, p), 'transfer': migrated,
        'parameters': sum(v.numel() for v in model.parameters()),
        'trainable_parameters': sum(v.numel() for v in model.parameters() if v.requires_grad),
        'runtime': {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                    **{n: version(n) for n in ('safetensors', 'faster-coco-eval', 'transformers')}},
        'real_validation_shape': [1, 3, p['imgsz'], p['imgsz']], 'native_inference_seconds': inference_seconds,
        'cpu_lifecycle': {'shape': list(images.shape), 'fresh_objects_restored': True, 'losses': [first, second], 'optimizer_steps': 2,
                          'ema_updates': ema.updates, 'checkpoint_sha256': digest(checkpoint)},
        'cuda_initialized': torch.cuda.is_initialized(), 'cuda_smoke': 'not_run',
        'passed': True}
    if record['cuda_initialized']:
        raise ValueError('CPU preparation unexpectedly initialized CUDA')
    write_json(output / 'preflight.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'memory_probe', 'fit', 'inspect', 'collect', 'native_score'))
    parser.add_argument('--config', type=Path, default=ROOT / 'mmd_r28_deimv2_x.json')
    parser.add_argument('--name', default='mmd-r28-x-1024')
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int, choices=(1, 2))
    parser.add_argument('--weights', choices=('final', 'best'), default='final')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    if a.mode in ('prepare', 'inspect', 'native_score'):
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    p = plan(a)
    install(p)
    if a.mode in ('memory_probe', 'collect', 'native_score') and a.output is None:
        parser.error('This mode requires --output')
    result = (prepare if a.mode == 'prepare' else collect if a.mode == 'collect' else getattr(base, a.mode))(a)
    if result is not None:
        print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
