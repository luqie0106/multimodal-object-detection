"""Export fixed C1-X Final100 EMA on H600 for training-overlap diagnostics only."""
import argparse
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

import r34_x_full as T
from r11_deim import write_json
from r11_deim_runtime import cpu_state
from r4b_collect_candidates import digest


def validation_config():
    from engine.core import YAMLConfig
    cfg = T.read(T.R28_CONFIG)
    # Frozen original H600 loader, not the full-data training loader.
    cfg['train_dataloader']['num_workers'] = 0
    cfg['val_dataloader']['num_workers'] = 0
    result = YAMLConfig(str(T.R28_CONFIG))
    result.yaml_cfg = deepcopy(cfg)
    return result


def collect():
    import torch
    from r7_rtdetr import candidate_box
    p = T.plan()
    T.B.runtime(p)
    torch.set_num_threads(2)
    ident = T.identity(p, T.data(p))
    complete = T.read(T.RUN / 'complete.json')
    path = T.RUN / 'final100-ema.pth'
    T.require(complete['identity'] == ident and complete['epochs'] == 100 and
              complete['boundaries'] == 12500 and complete['selected'] == path.name and
              complete['slot'] == T.SLOT and digest(path) == complete['ema_sha256'], 'Incomplete fixed Final100')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    T.require(ck['last_epoch'] == 99 and ck['r34_identity'] == ident and ck['ema']['updates'] == 12500,
              'Wrong fixed endpoint state')
    cfg = validation_config()
    model = cfg.model.cpu().eval()
    model.load_state_dict(ck['ema']['module'], strict=True)
    T.assert_fp32(model.state_dict())
    T.B.verify_qkv_masks(model.state_dict(), ck['ema']['module'])
    fingerprint = sha256()
    for key, value in model.state_dict().items():
        T.require(torch.equal(value, ck['ema']['module'][key]), 'EMA reload differs: ' + key)
        fingerprint.update(key.encode()); fingerprint.update(value.contiguous().numpy().tobytes())
    del ck
    T.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One idle CUDA GPU required')
    model.cuda()
    stems = T.prepared(T.R11)['stems']['val']
    loader = cfg.val_dataloader
    images = loader.dataset.coco.imgs
    values, dims, records = {}, {}, []
    with torch.inference_mode():
        for samples, targets in loader:
            image_id = int(targets[0]['image_id'].item()); image = images[image_id]
            stem = Path(image['file_name']).stem
            w, h = image['width'], image['height']
            size = torch.stack([t['orig_size'] for t in targets]).cuda()
            raw = model(samples.cuda())
            T.require(size.tolist() == [[w, h]] and samples.shape == (1, 3, 1024, 1024) and
                      raw['pred_logits'].shape == (1, 300, 12) and raw['pred_boxes'].shape == (1, 300, 4)
                      and stem not in values, 'Native FP32 RGB1024 export contract differs')
            post = cpu_state(cfg.postprocessor(raw, size)[0])
            T.require(all(torch.isfinite(v).all() for v in post.values()), 'Nonfinite predictions')
            values[stem] = [row for (x,y,X,Y), label, score in zip(post['boxes'].tolist(),
                post['labels'].tolist(), post['scores'].tolist())
                if (row := candidate_box(label, (x/w,y/h,X/w,Y/h), score)) is not None]
            dims[stem] = [w,h]; records.append({'stem': stem, 'image_id': image_id})
    T.require(set(values) == set(stems) and len(stems) == 600, 'Exact H600 coverage required')
    dest = T.OUT / 'endpoint'
    T.require(not dest.exists(), 'Endpoint already exists; retain it, do not overwrite')
    tmp = T.OUT / ('endpoint.partial-' + uuid4().hex[:8]); tmp.mkdir()
    cache = tmp / 'candidates.json.gz'
    T.B.save_candidates(cache, {s: values[s] for s in stems})
    write_json(tmp / 'report.json', dict(protocol='mmd-r34-candidates-v1', split='H600',
        architecture='DEIMv2-DINOv3-X', candidate_family='deim', images=600, image_stems=stems,
        classes=list(T.CLASSES), preview=False, training_images=2000, h600_training_overlap=True,
        training_overlap=True, independent_generalization=False, checkpoint_selection_bias=False,
        selection='fixed Final100 EMA only; no validation selection', checkpoint_epoch=100,
        checkpoint_path=str(path), checkpoint_sha256=complete['ema_sha256'],
        complete_sha256=digest(T.RUN / 'complete.json'), candidate_sha256=digest(cache),
        loaded_ema_sha256=fingerprint.hexdigest(), identity=ident, slot=T.SLOT, dimensions=dims, records=records,
        inference={'precision':'FP32','loader':'official validation RGB square1024/ImageNet normalize',
                   'postprocess':'official flattened query-class top300; threshold0; clip boxes, no NMS'}))
    tmp.rename(dest)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    if os.name != 'nt' or Path.cwd().resolve() != T.ROOT or not __debug__:
        raise RuntimeError('Run from Windows repository root with assertions enabled')
    collect()
