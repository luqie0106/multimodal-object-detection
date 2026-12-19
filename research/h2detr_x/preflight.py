#!/usr/bin/env python3
"""H2-DETR-X bounded CPU admission, reusing the real Train1400 model/step."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

FIT_SHA = '5bc7027cd4a4a94da2fb06828029d708f00a111633421c53036ab4f6aa6d6657'
UPSTREAM_MANIFEST_SHA = 'ed82f25517442476d99467312672894c3210899d5b258d6ff9909d5813aefadc'
PIN = 'decdc730f7b0a711d5f36fcd1bb0b4713b73b694'
X_SHA = '131805924e34e666f7262be01dd7b433e58540f00996fe2e7a3d222d7b7f9777'
X_BYTES = 215074240


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verified_fit(prep, weights):
    src = prep / 'v1' / 'upstream'
    manifest = prep / 'v1' / 'upstream-manifest.json'
    fit = prep / 'v2-ema' / 'fit.py'
    if sha(fit) != FIT_SHA or sha(manifest) != UPSTREAM_MANIFEST_SHA:
        raise ValueError('frozen H2 source changed')
    entries = json.loads(manifest.read_text())
    if entries['source_commit'] != PIN:
        raise ValueError('wrong upstream revision')
    for relative, digest in entries['files'].items():
        if relative.endswith(('.py', '.yml', '.txt')) and sha(src / relative) != digest:
            raise ValueError(f'upstream mismatch: {relative}')
    if weights.name != 'h2detr_x.pth' or weights.stat().st_size != X_BYTES:
        raise ValueError('expected complete published h2detr_x.pth')
    spec = importlib.util.spec_from_file_location('frozen_h2_fit', fit)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SOURCE = src
    mod.WEIGHTS = weights.parent
    return mod


def run(a):
    if sys.platform != 'linux' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only: use Linux and CUDA_VISIBLE_DEVICES empty')
    start = time.monotonic()
    mods = ['torch', 'torchvision', 'numpy', 'scipy', 'pycocotools', 'PyYAML',
            'tensorboard', 'opencv-python-headless', 'Pillow']
    deps = {dep: importlib.metadata.version(dep) for dep in mods}
    fit = verified_fit(a.prep, a.weights)
    if a.verify_only:
        if sha(a.weights) != X_SHA or sha(fit.TRAIN) != fit.TRAIN_SHA:
            raise ValueError('published weight or Train1400 manifest identity mismatch')
        return dict(status='IDENTITIES_VERIFIED', variant='X', source_commit=PIN,
                    parent_sha256=X_SHA, parent_bytes=X_BYTES,
                    data_manifest_sha256=fit.TRAIN_SHA, packages=deps,
                    model_built=False, optimizer_steps=0, gpu_used=False,
                    h600_read=False, test1000_read=False, wall_s=time.monotonic() - start)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(fit.SEED)
    cfg, model, transfer = fit.make(torch, 'X', 'cpu', expected=X_SHA)
    # Match previous H2-M production-prep semantics, not historical ECDet-X's
    # differing data augmentation. Allow a single effective-b2 optimizer update.
    fit.set_modes(model)
    crit = cfg.criterion.train()
    opt = torch.optim.AdamW(fit.groups(model, 'X'))
    for group in opt.param_groups:
        group['lr'] = group['base_lr'] / 200
    rows = fit.data()[:2]
    watched = {}
    for prefix in ('backbone.', 'encoder.', 'decoder.dec_score_head.'):
        watched[prefix] = next((k, p.detach().clone()) for k, p in model.named_parameters()
                               if k.startswith(prefix) and p.ndim > 1 and p.requires_grad)
    step_start = time.monotonic()
    loss, grad = fit.exact_step(torch, model, crit, opt, rows, 'cpu', a.micro, validate=True)
    update_wall_s = time.monotonic() - step_start
    byname = dict(model.named_parameters())
    updated = {k: bool(not torch.equal(old, byname[k].detach())) for k, old in watched.values()}
    if not all(updated.values()) or torch.cuda.is_initialized():
        raise RuntimeError('optimizer did not change all three checked components or CUDA initialized')
    return dict(status='PASS', variant='X', source_commit=PIN, model=transfer,
                data_manifest_sha256=fit.TRAIN_SHA, dataset='Train1400', h600_read=False,
                test1000_read=False, resolution=1024, batch=2, microbatch=a.micro,
                train_rows=len(rows), precision='CPU FP32', matcher=crit.matcher.lap_backend,
                optimizer_steps=1, optimizer_states=len(opt.state), checked_params=updated,
                loss=loss, grad_norm=grad, torch_cuda_initialized=False, packages=deps,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                update_wall_s=update_wall_s, wall_s=time.monotonic() - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prep', required=True, type=Path, help='prior H2 prep directory (v1 and v2-ema)')
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path, help='new CPU receipt path')
    p.add_argument('--verify-only', action='store_true', help='check actual files/dependencies without model compute')
    p.add_argument('--micro', type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    # No overwrite, including of a previous failure. Launcher can retain stdout.
    if a.output.exists():
        p.error(f'output already exists: {a.output}')
    result = run(a)
    with a.output.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
