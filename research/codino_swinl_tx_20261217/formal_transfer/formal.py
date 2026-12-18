"""Future Co-DINO training/export entry; locked CPU-only prep at present."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'plan.json'
ASSETS = HERE / 'asset-pins.json'
CACHE = Path('runs/research/astra-codino-prep-20261217a/v5-fused-msda')
GIB = 1 << 30


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def config():
    return json.loads(PLAN.read_text())


def learning_rate(plan, update):
    """Update is 0-based; enable full LR before the cosine decay."""
    total = plan['epochs'] * plan['images'] // plan['accumulate']
    warm, hi, lo = (plan[k] for k in ('warmup_updates', 'peak_lr', 'end_lr'))
    if not 0 <= update < total:
        raise ValueError('update outside approved schedule')
    if update < warm:
        return hi * (0.1 + 0.9 * update / (warm - 1))
    t = (update - warm) / (total - warm - 1)
    return lo + (hi - lo) * (1 + math.cos(math.pi * t)) / 2


def order(rows, seed, epoch):
    ids = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(ids)
    return [rows[i] for i in ids]


def phase_authority(args, plan):
    """Block before importing torch or entering the CUDA context."""
    a = json.loads(args.approval.read_text())
    root = args.root.resolve()
    ceiling = plan['gpu_' + ('train' if args.command == 'train' else 'eval') + '_seconds']
    if (a.get('scope') != 'codino_swin_l_train1400_formal_transfer'
            or a.get('stage') != args.command
            or a.get('plan_sha256') != digest(PLAN)
            or a.get('preflight_manifest_sha256') != digest(ASSETS)
            or a.get('code_sha256') != digest(__file__)
            or not str(a.get('owner_authorization', '')).startswith('Sentinel_')
            or a.get('gpu_seconds', 0) <= 0 or a['gpu_seconds'] > ceiling
            or a.get('gpu_seconds') != args.gpu_seconds):
        raise PermissionError('distinct approved immutable release required')
    if args.command == 'export':
        if (a.get('evaluation_domain') != 'H600'
                or digest(args.images) != a.get('evaluation_images_sha256')
                or digest(args.checkpoint) != a.get('checkpoint_sha256')):
            raise PermissionError('locked H600 input manifest/endpoint required')
    inherited_start = float(os.environ['MMD_CODINO_GPU_T0'])
    deadline = inherited_start + args.gpu_seconds - 5
    if (deadline <= time.monotonic()
            or inherited_start > time.monotonic() or args.gpu_seconds <= 5):
        raise PermissionError('invalid or expired dispatcher lease')
    sys.path.insert(0, str(root / CACHE))
    from isolate_a import lease
    lease()
    return deadline


def require_time(deadline, margin=0):
    if time.monotonic() + margin >= deadline:
        raise TimeoutError('formal phase budget reached; existing complete artifacts retained')


def budget_guard(torch, plan):
    p = torch.cuda.max_memory_reserved()
    if p > int(plan['reserved_gib'] * GIB):
        raise torch.OutOfMemoryError('historical 7.35 GiB reserve ceiling crossed')
    return p


def progress(out, record):
    with (out / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
        f.flush()


def atomic_torch_save(torch, dst, payload):
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    with tmp.open('xb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)
    fd = os.open(dst.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def to_cpu(torch, x):
    if torch.is_tensor(x):
        return x.detach().to('cpu', copy=True)
    if isinstance(x, dict):
        return {k: to_cpu(torch, v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_cpu(torch, y) for y in x]
    if isinstance(x, tuple):
        return tuple(to_cpu(torch, y) for y in x)
    return x


def trainable_state(model, torch):
    return {k: to_cpu(torch, v) for k, v in model.state_dict().items()
            if not k.startswith('backbone.')}


def read_endpoint(model, torch, path, plan, expected):
    p = torch.load(path, map_location='cpu', weights_only=True)
    if (p['plan_sha256'] != digest(PLAN)
            or p['official_sha256'] != plan['weights_sha256']
            or p['epoch'] != plan['epochs']
            or p['update'] != plan['epochs'] * plan['images'] // plan['accumulate']
            or p['kind'] != 'fixed_endpoint'):
        raise ValueError('only the fixed final endpoint can be scored')
    old = model.state_dict()
    state = p['trainable_model_state']
    if set(state) != {k for k in old if not k.startswith('backbone.')}:
        raise ValueError('non-backbone checkpoint identity mismatch')
    if any(old[k].shape != v.shape or old[k].dtype != v.dtype for k, v in state.items()):
        raise ValueError('checkpoint tensor signature mismatch')
    assert expected == p['official_sha256']
    old.update(state)
    model.load_state_dict(old, strict=True)


def setup(args, plan, deadline):
    import cv2
    import fit
    import freeze
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(plan['seed'])
    random.seed(plan['seed'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert torch.__version__ == '2.7.1+cu128' and torch.version.cuda == '12.8'
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_capability() == (12, 0)
    assert fit.HERE.resolve() == (args.root / CACHE).resolve()
    assert fit.ANN_SHA == plan['train_sha256']
    assert digest(fit.HERE / 'msda-sm120.cubin') == plan['cubin_sha256']
    require_time(deadline, 10)
    m, official = freeze.build(plan['weights_sha256'])
    if official['weights_sha256'] != plan['weights_sha256']:
        raise ValueError('official weights mismatch')
    return m, fit, freeze, torch


def learn(args, plan, deadline, m, fit, freeze, torch):
    from feed import loader
    from fused_msda import COUNTS
    from ops_bridge import CALLS

    rows = fit.annotation()
    if len(rows) != plan['images']:
        raise ValueError('Train1400 count mismatch')
    assert plan['accumulate'] == 2
    m.cuda().train()
    m.data_preprocessor._non_blocking = True
    frozen = freeze.signature(m)
    params = freeze.opt_groups(m)
    opt = torch.optim.AdamW(params, lr=plan['peak_lr'], betas=(.9, .999),
                           weight_decay=plan['weight_decay'], fused=True)
    fp32 = fit.safe_loss(m, torch, 'cuda')
    assert not opt.state and len(params) == 356
    torch.cuda.reset_peak_memory_stats()
    timings = []
    step = 0
    started = time.monotonic()
    for epoch in range(1, plan['epochs']+1):
        require_time(deadline, 10)
        shuffled = order(rows, plan['seed'], epoch)
        it = iter(loader(shuffled))
        for j in range(0, len(shuffled), 2):
            require_time(deadline, max(1., 1.2 * statistics.median(timings[-40:])) if timings else 1.)
            p0 = time.monotonic()
            delta = {k: COUNTS[k] for k in ('fused_forward', 'fused_backward')}
            previous_msda = CALLS['msda']
            lr = learning_rate(plan, step)
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            measured = []
            for k in range(2):
                raw = next(it)
                assert raw[3]['img_id'] == shuffled[j+k][0]['id']
                pack = fit.native_pack(m, raw, pin=True)
                del raw
                assert tuple(pack['inputs'].shape) == (1, 3, 768, 1365)
                loss, parts = fit.loss_parts(m, pack, torch, 'cuda')
                (loss / 2).backward()
                measured.append(loss.detach())
                del loss, parts, pack
                budget_guard(torch, plan)
            if (COUNTS['cpu_reference'] or COUNTS['fused_forward'] <= delta['fused_forward']
                    or COUNTS['fused_backward'] <= delta['fused_backward']
                    or CALLS['msda'] - previous_msda != COUNTS['fused_forward'] - delta['fused_forward']):
                raise RuntimeError('training did not run the fused MSDA path')
            if step == 0:
                first = freeze.group_grad(m)
            gn = torch.nn.utils.clip_grad_norm_(params, plan['clip_grad'], error_if_nonfinite=True)
            opt.step()
            nloss = float(torch.stack(measured).mean())
            g = float(gn)
            if not math.isfinite(nloss) or not 0 < g < math.inf:
                raise FloatingPointError('non-finite update')
            step += 1
            elapsed = time.monotonic() - p0
            timings.append(elapsed)
            progress(args.out, dict(epoch=epoch, update=step, lr=lr, loss=nloss, grad_norm=g,
                                    elapsed=elapsed, reserved=budget_guard(torch, plan)))
            if step in (1, 40):
                freeze.check_immutable(m, frozen)
                if step == 1:
                    fit.save(args.out / 'first_update.json', dict(gradient_paths=first, fp32_paths=fp32))
                if step == 40:
                    future = (plan['epochs'] * plan['images'] // 2 - step)
                    med = statistics.median(timings[4:])
                    fit.save(args.out / 'projection.json', dict(measured_seconds_per_update=med,
                             remaining_updates=future, projected_seconds=future * med,
                             elapsed_service_seconds=time.monotonic()-started))
        del it
        freeze.check_immutable(m, frozen)
        opt.zero_grad(set_to_none=True)
        require_time(deadline, 10)
        state = trainable_state(m, torch)
        common = dict(epoch=epoch, update=step, plan_sha256=digest(PLAN),
                      official_sha256=plan['weights_sha256'], trainable_model_state=state)
        atomic_torch_save(torch, args.out / 'last_complete_epoch.ckpt',
                          dict(kind='epoch_training_state', **common,
                               optimizer=to_cpu(torch, opt.state_dict()),
                               torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                               python_rng=random.getstate()))
        if epoch == plan['epochs']:
            atomic_torch_save(torch, args.out / 'endpoint.ckpt',
                              dict(kind='fixed_endpoint', **common))
        del state, common
    fit.save(args.out / 'train-result.json', dict(status='TRAIN_COMPLETE_NO_SCORE',
             endpoint_sha256=digest(args.out/'endpoint.ckpt'), updates=step,
             elapsed_wall_s=time.monotonic()-started,
             peak_reserved=budget_guard(torch, plan), peak_allocated=torch.cuda.max_memory_allocated(),
             dispatch=dict(COUNTS), optimizer='fused AdamW FP32 state, no EMA', epochs=plan['epochs']))


def export(args, plan, deadline, m, fit, freeze, torch):
    import cv2
    from mmdet.structures import DetDataSample
    from fused_msda import COUNTS
    from ops_bridge import CALLS

    data = json.loads(args.images.read_text())
    rows = data['images']
    if set(data) != {'images'} or not isinstance(rows, list) or len(rows) != 600:
        raise ValueError('expected H600 image-only manifest, no labels')
    fields = {'id', 'file_name', 'width', 'height'}
    assert all(set(r) == fields for r in rows)
    names = [r['file_name'] for r in rows]
    assert len(set(names)) == len({r['id'] for r in rows}) == 600
    assert all(Path(n).name == n and Path(n).suffix.lower() in ('.png', '.jpg', '.jpeg') for n in names)
    train_names = {r['file_name'] for r, _ in fit.annotation()}
    if set(names) & train_names:
        raise ValueError('training/evaluation image identity overlap')
    read_endpoint(m, torch, args.checkpoint, plan, plan['weights_sha256'])
    m.cuda().eval()
    cfg = m.query_head.test_cfg
    assert m.eval_module == 'detr' and not m.use_lsj and cfg['max_per_img'] == 300
    assert cfg['nms']['type'] == 'soft_nms' and cfg['nms']['iou_threshold'] == .8
    m.data_preprocessor._non_blocking = True
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    tmp = args.out / 'native.jsonl.part'
    with torch.no_grad(), tmp.open('x') as stream:
        for position, row in enumerate(rows, 1):
            require_time(deadline, 2)
            w0, h0 = int(row['width']), int(row['height'])
            im = cv2.imread(str(fit.RGB / row['file_name']), cv2.IMREAD_COLOR)
            assert im is not None and im.shape == (h0, w0, 3)
            ratio = math.sqrt((1024*1024)/(w0*h0))
            w, h = max(1, round(w0*ratio)), max(1, round(h0*ratio))
            im = cv2.resize(im, (w,h), interpolation=cv2.INTER_LINEAR)
            sample = DetDataSample(metainfo=dict(img_id=row['id'], img_shape=(h,w),
                      ori_shape=(h0,w0), scale_factor=(w/w0,h/h0), flip=False,
                      flip_direction=None))
            tensor = torch.from_numpy(im.transpose(2,0,1).copy()).pin_memory()
            pack = m.data_preprocessor(dict(inputs=[tensor], data_samples=[sample]), training=False)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result, = m(pack['inputs'], pack['data_samples'], mode='predict')
            pred = result.pred_instances
            box, score, lab = pred.bboxes.float().cpu(), pred.scores.float().cpu(), pred.labels.cpu()
            assert len(box) == len(score) == len(lab) <= 300
            assert bool(torch.isfinite(box).all()) and bool(torch.isfinite(score).all())
            assert bool(((lab >= 0) & (lab < 12)).all())
            stream.write(json.dumps(dict(image_id=row['id'], image=row['file_name'],
                          boxes=box.tolist(), scores=score.tolist(), labels=lab.tolist()),
                          separators=(',', ':')) + '\n')
            if position % 32 == 0:
                stream.flush()
            budget_guard(torch, plan)
            del tensor, pack, pred, result, box, score, lab
        stream.flush()
        os.fsync(stream.fileno())
    assert COUNTS['fused_forward'] == CALLS['msda'] > 0
    assert not COUNTS['cpu_reference'] and not COUNTS['fused_backward']
    final = args.out / 'native.jsonl'
    os.replace(tmp, final)
    fit.save(args.out / 'export-result.json', dict(status='EXPORT_COMPLETE_NOT_SCORED',
             images=len(rows), score_pool='H600 image inputs only', precision='BF16 AMP',
             checkpoint_sha256=digest(args.checkpoint), pred_sha256=digest(final),
             native_geometry='source-pixel xyxy, zero-based classes', dispatch=dict(COUNTS),
             peak_reserved=budget_guard(torch, plan), elapsed_wall_s=time.monotonic()-start))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('plan')
    for name in ('train', 'export'):
        cmd = sub.add_parser(name)
        for f in ('root', 'out', 'approval'):
            cmd.add_argument('--'+f, type=Path, required=True)
        cmd.add_argument('--gpu-seconds', type=int, required=True)
        if name == 'export':
            cmd.add_argument('--images', type=Path, required=True)
            cmd.add_argument('--checkpoint', type=Path, required=True)
    args = p.parse_args()
    plan = config()
    if args.command == 'plan':
        print(json.dumps(dict(**plan, updates=plan['epochs']*plan['images']//plan['accumulate'],
              code_sha256=digest(__file__), plan_sha256=digest(PLAN),
              preflight_manifest_sha256=digest(ASSETS)), indent=2))
        return
    args.root = args.root.resolve()
    deadline = phase_authority(args, plan)
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        model, fit, freeze, torch = setup(args, plan, deadline)
        (learn if args.command == 'train' else export)(args, plan, deadline,
                                                      model, fit, freeze, torch)
    except BaseException as e:
        record = dict(status='ENGINEERING_STOP', phase=args.command,
                      exception=type(e).__name__, message=str(e)[:360])
        tmp = args.out / 'failed.json.tmp'
        tmp.write_text(json.dumps(record) + '\n')
        tmp.replace(args.out / 'failed.json')
        raise


if __name__ == '__main__':
    main()
