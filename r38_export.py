"""Fixed Final100 EMA native full-image H600 export; portable scoring sidecar."""
import argparse
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import r38_train as T
from r11_deim import CLASSES, prepared, write_json
from r11_deim_runtime import assert_fp32, cpu_state


def collect(attempt):
    import torch
    from r7_rtdetr import candidate_box
    p, spec = T.plan()
    T.B.runtime(p)
    request = T.read(T.OUT / 'attempts' / attempt / 'request.json')
    T.require(request['attempt'] == attempt and request['gpu_authorized'] is True and
              request['r34_entire_production_completed'] is True, 'Authorized production-complete request required')
    ident = T.identity(p, spec)
    complete = T.read(T.RUN / 'complete.json')
    path = T.RUN / 'final100-ema.pth'
    T.require(complete['identity'] == ident and complete['epochs'] == 100 and complete['boundaries'] == 8800 and
              complete['selected'] == path.name and T.digest(path) == complete['ema_sha256'], 'Incomplete Final100')
    dest = T.OUT / 'endpoint'
    if dest.exists():
        old = T.read(dest / 'report.json')
        T.require(old['identity'] == ident and old['checkpoint_sha256'] == complete['ema_sha256'] and
                  old['candidate_sha256'] == T.digest(dest / 'candidates.json.gz'), 'Conflicting existing export')
        return
    ck = torch.load(path, map_location='cpu', weights_only=False)
    T.require(ck['last_epoch'] == 99 and ck['r38_identity'] == ident and ck['r38_counters'] == complete['counters'],
              'Wrong EMA endpoint')
    T.validate_counters(ck['r38_counters'], ck['ema']['updates'], 100)
    counters = dict(ck['r38_counters'])
    cfg = T.configuration(p, T.RUN, workers=0)
    model = cfg.model.cpu().eval()
    model.load_state_dict(ck['ema']['module'], strict=True)
    assert_fp32(model.state_dict())
    T.B.verify_qkv_masks(model.state_dict(), ck['ema']['module'])
    fingerprint = sha256()
    for key, value in model.state_dict().items():
        T.require(torch.equal(value, ck['ema']['module'][key]), 'EMA reload differs: ' + key)
        fingerprint.update(key.encode()); fingerprint.update(value.contiguous().numpy().tobytes())
    del ck
    T.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One idle CUDA GPU required')
    torch.set_num_threads(2)
    model.cuda()
    stems = prepared(T.ROOT / p['data_root'])['stems']['val']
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
                      raw['pred_logits'].shape == (1, 300, 12) and raw['pred_boxes'].shape == (1, 300, 4) and
                      stem not in values, 'Native FP32 RGB1024 export contract differs')
            post = cpu_state(cfg.postprocessor(raw, size)[0])
            T.require(all(torch.isfinite(v).all() for v in post.values()), 'Nonfinite predictions')
            values[stem] = [row for (x,y,X,Y), label, score in zip(post['boxes'].tolist(),
                post['labels'].tolist(), post['scores'].tolist())
                if (row := candidate_box(label, (x/w,y/h,X/w,Y/h), score)) is not None]
            dims[stem] = [w,h]; records.append({'stem': stem, 'image_id': image_id})
    T.require(set(values) == set(stems) and len(stems) == 600, 'Exact H600 coverage required')
    tmp = T.OUT / ('endpoint.partial-' + uuid4().hex[:8]); tmp.mkdir()
    cache = tmp / 'candidates.json.gz'
    T.B.save_candidates(cache, {stem: values[stem] for stem in stems})
    write_json(tmp / 'report.json', dict(protocol='mmd-r38-candidates-v1', split='H600',
        architecture='DEIMv2-DINOv3-X', candidate_family='deim', images=600, image_stems=stems,
        classes=list(CLASSES), preview=False, training_images=1400, checkpoint_epoch=100,
        h600_training_overlap=False, training_overlap=False, checkpoint_selection_bias=False,
        historical_h600_selection_bias=True, selection='fixed Final100 EMA; original public COCO initialization',
        checkpoint_path=str(path), checkpoint_sha256=complete['ema_sha256'],
        complete_sha256=T.digest(T.RUN / 'complete.json'), candidate_sha256=T.digest(cache),
        loaded_ema_sha256=fingerprint.hexdigest(), identity=ident, slot=spec['slot'], dimensions=dims, records=records,
        candidate_contract={'version':'mmd-native-rgb1024-v1','model':'R38-DEIMv2-X','weights':'Final100-EMA',
            'color':'RGB','input_size':[1024,1024],'precision':'FP32','topk':300,'nms':False,
            'coordinates':'clipped-original-normalized-cxcywh','normalization':'ImageNet'},
        scoring_requires_checkpoint=False, counters=counters, row_format=['class', 'cx', 'cy', 'w', 'h', 'confidence'],
        inference={'precision': 'FP32', 'loader': 'official validation RGB square1024/ImageNet normalize',
                   'postprocess': 'official flattened query-class top300; threshold0; clip boxes, no NMS'}))
    tmp.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True)
    a = parser.parse_args()
    T.require(T.ATTEMPT.fullmatch(a.attempt), 'Invalid launcher attempt')
    collect(a.attempt)
