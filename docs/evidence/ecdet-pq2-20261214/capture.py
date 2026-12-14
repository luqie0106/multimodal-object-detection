"""P-Q2. EH Final50 loader and unmodified run_export, with read-only D-style hooks."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

root = Path.cwd()
here = Path(__file__).resolve().parent
p = root / 'runs/research/ecdet_x_migration_20261209'
sys.path[:0] = [str(p/'source-guarded-04/ecdetseg'), str(p/'formal-scripts-07'), str(root)]
from engine.core import YAMLConfig
from export_final_h600 import run_export, CONF_FLOOR, _sha256
from ecdet_adapter import native_to_rows, nms_top100


def sample(features, xy):
    # Clipped xyxy in fractional image coordinates. Resize stretches each axis independently.
    assert features.shape == (1, 256, 128, 128)
    l, t, r, b = xy.unbind(1)
    x, y = (l+r)/2, (t+b)/2
    mx = torch.stack([l, x, r, x], 1)
    my = torch.stack([y, t, y, b], 1)
    mid = torch.stack([mx, my], 2)
    half_step = ((xy[:, 2:] - xy[:, :2])/4).clamp(max=4/1024)
    inward = xy.new_tensor([[1, 0], [0, 1], [-1, 0], [0, -1]]) * half_step[:, None, :]
    grid = torch.stack([mid+inward, mid-inward], 2).reshape(1, len(xy), 8, 2)
    z = F.grid_sample(features.float(), 2*grid-1, mode='bilinear',
                      padding_mode='border', align_corners=False)
    return z[0].permute(1, 2, 0).flatten(1)


def observe(model, post, loader, images, out):
    dec = model.decoder.decoder
    assert not model.training and dec.eval_idx == 3 and post.num_classes == 12
    lqe = dec.lqe_layers[dec.eval_idx]
    current, bank = {}, {}
    handles = []

    def tap(module, key, get):
        def hook(_, args, result):
            current[key] = get(args, result).detach()
        handles.append(module.register_forward_hook(hook))

    tap(model.encoder, 'enc', lambda a, y: y[0])
    tap(dec.layers[dec.eval_idx], 'hidden', lambda a, y: y)
    tap(lqe.reg_conf, 'quality', lambda a, y: y)
    tap(lqe, 'corners', lambda a, y: a[1])
    tap(lqe, 'scores', lambda a, y: y)

    def record(_, args, result):
        o, size = args
        pr = result[0]
        logits = o['pred_logits']
        assert torch.equal(current['scores'].float(), logits)
        assert current['hidden'].shape == (1, 300, 256)
        scores, flat = logits.sigmoid().flatten(1).topk(300, dim=-1)
        q = flat[0] // 12
        boxes = torchvision.ops.box_convert(o['pred_boxes'][0], 'cxcywh', 'xyxy')
        scale = size[0].repeat(2)
        assert torch.equal(pr['labels'], flat[0] % 12)
        assert torch.equal(pr['scores'], scores[0])
        assert torch.equal(pr['boxes'], boxes[q] * scale)
        w, h = size[0].tolist()
        xy = (pr['boxes']/scale).clamp(0, 1)
        # Match native_to_rows validity in original pixels, before confidence filtering.
        px = pr['boxes'].clamp(min=0).minimum(scale)
        top = torch.where((px[:, 2:] > px[:, :2]).all(1))[0]
        rows = native_to_rows(pr, w, h)
        assert len(rows) == len(top)
        # The formal adapter returns the SAME lists. Preserve identity even for ties.
        row_id = {id(row): i for i, row in enumerate(rows)}
        kept = nms_top100([row for row in rows if row[5] >= CONF_FLOOR], torch)
        raw_id = [row_id[id(row)] for row in kept]
        k = top[raw_id]
        qi = q[k]
        prob = current['corners'].float().reshape(300, 4, 33).softmax(-1)
        stats = torch.cat([current['quality'].float().reshape(300, 1),
                           -torch.special.xlogy(prob, prob).sum(-1), prob.amax(-1)], 1)
        # Gather Top300 on the device, retain only the final candidates' feature rows.
        enc = sample(current['enc'], xy)
        hidden = current['hidden'][0].float()[q]
        visual = torch.cat([hidden, enc], 1)[k]
        assert torch.isfinite(visual).all() and torch.isfinite(stats).all()
        stem = current['stem']
        bank[stem] = kept
        np.savez(out/'features'/f'{stem}.npz', flat_id=flat[0].cpu().numpy(),
                 raw_to_top=top.cpu().numpy(), nms_to_raw=raw_id, query=qi.cpu().numpy(),
                 stats=stats[qi].cpu().numpy(), visual=visual.cpu().numpy())
        if len(bank) % 100 == 0:
            print('captured', len(bank), flush=True)

    handles.append(post.register_forward_hook(record))

    def checked():
        for x, targets in loader:
            assert x.shape == (1, 3, 1024, 1024)
            current.clear()
            current['stem'] = images[int(targets[0]['image_id'].item())]
            yield x, targets

    try:
        receipt = run_export(model, post, checked(), ann, out, torch=torch, repo_root=root)
    finally:
        for handle in handles:
            handle.remove()
    assert bank == json.loads((out/'final_ema_h600_nms70_top100.json').read_text())['rows']
    return receipt


if __name__ == '__main__':
    torch.set_num_threads(2)
    out = here/'capture'
    out.mkdir()
    (out/'features').mkdir()
    cfgfile = p/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
    cfg = YAMLConfig(str(cfgfile), device='cuda', output_dir=str(out), resume=None, tuning=None)
    ann = Path(cfg.yaml_cfg['val_dataloader']['dataset']['ann_file'])
    images = {int(r['id']): Path(r['file_name']).stem for r in json.loads(ann.read_text())['images']}
    folds = json.loads((root/'docs/evidence/r31_astra/split.json').read_text())['folds']
    assert len(images) == 600 and set(images.values()) == {r['stem'] for f in folds for r in f}
    final = p/'formal-final-20261209a'
    checkpoint = final/'final.pth'
    sha = _sha256(checkpoint)
    assert sha == '3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b'
    model = cfg.model
    ck = torch.load(checkpoint, weights_only=False, map_location='cpu')
    assert ck['last_epoch'] == 49 and ck['ema']['updates'] == 35000
    count = len(ck['ema']['module'])
    model.load_state_dict(ck['ema']['module'], strict=True)
    del ck
    start = time.monotonic()
    receipt = observe(model.cuda().eval(), cfg.postprocessor.cuda(), cfg.val_dataloader, images, out)
    torch.cuda.synchronize()
    old = json.loads((final/'final_export/final_ema_h600_score.json').read_text())
    summary = {k: receipt[k] for k in ('images', 'annotation_sha256', 'raw_top300_rows',
               'nms70_top100_rows', 'inference_seconds', 'raw_sha256', 'nms_sha256', 'protocol')}
    summary.update(checkpoint=str(checkpoint), checkpoint_sha256=sha, ema_tensors=count,
                   config=str(cfgfile), torch=torch.__version__, torchvision=torchvision.__version__,
                   gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20, device_to_scored_s=time.monotonic()-start,
                   feature_bytes=sum(f.stat().st_size for f in (out/'features').glob('*.npz')),
                   native_top300_exact=300*len(images), native_nms_exact=receipt['nms70_top100_rows'],
                   same_as_closeout={k: receipt[k] == old[k] for k in ('raw_sha256', 'nms_sha256', 'annotation_sha256')})
    (here/'capture.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)
