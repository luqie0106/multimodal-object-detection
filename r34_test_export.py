"""Single cached Test1000 native export for the pre-frozen R34 production suite."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import time

from r32_production import checked, read, require, sha, ROOT


def load_freeze(path, digest):
    f = read(checked(path, digest))
    require(f['schema'] == 'mmd-r34-production-v1' and f['state'] == 'frozen', 'Frozen R34 recipe required')
    for name, h in f['code'].items():
        checked(ROOT / name, h)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    f = load_freeze(args.freeze, args.sha256)
    out = Path(f['native_cache'])
    if out.exists():
        rep = read(out / 'report.json')
        require(rep['checkpoint_sha256'] == f['model']['checkpoint_sha256'] and rep['freeze_sha256'] == args.sha256,
                'Existing export identity differs')
        checked(out / 'candidates.json.gz', rep['candidate_sha256'])
        print('Reused verified native Test1000 cache'); return
    import torch
    import r34_x_full as T
    import r34_export as E
    from r29_astra_production import sealed_identity, fingerprint
    from r29_astra_infer import tensor
    from r7_rtdetr import candidate_box
    from r24_data import save, write_predictions, packed, unpack, read as read_gz
    from r15_score import read_candidate_rows
    from PIL import Image

    start = time.monotonic()
    p = T.plan(); T.B.runtime(p); torch.set_num_threads(2)
    ident = T.identity(p, T.data(p))
    complete = read(checked(T.RUN / 'complete.json', f['model']['complete_sha256']))
    ref = read(checked(T.OUT / 'endpoint/report.json', f['model']['h600_report_sha256']))
    checkpoint = checked(Path(f['model']['checkpoint_path']), f['model']['checkpoint_sha256'])
    require(complete['identity'] == ident == ref['identity'] and complete['epochs'] == 100 and
            complete['ema_sha256'] == ref['checkpoint_sha256'] == sha(checkpoint), 'Final100 model identity differs')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(state['last_epoch'] == 99 and state['r34_identity'] == ident and state['ema']['updates'] == 12500,
            'Wrong endpoint clock')
    cfg = E.validation_config(); model = cfg.model.cpu().eval()
    model.load_state_dict(state['ema']['module'], strict=True)
    T.assert_fp32(model.state_dict()); T.B.verify_qkv_masks(model.state_dict(), state['ema']['module'])
    digest = sha256()
    for name, value in model.state_dict().items():
        require(torch.equal(value, state['ema']['module'][name]), 'EMA reload differs')
        digest.update(name.encode()); digest.update(value.contiguous().numpy().tobytes())
    require(digest.hexdigest() == ref['loaded_ema_sha256'], 'H600/Test model fingerprint differs')
    del state
    from engine.data.transforms import Compose
    ops = deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
    require([v['type'] for v in ops] == ['Resize', 'ConvertPILImage', 'Normalize'] and ops[0]['size'] == [1024, 1024],
            'Wrong official RGB1024 transform')
    transform = Compose(ops); post = cfg.postprocessor
    require(post.num_classes == 12 and post.num_top_queries == 300 and post.use_focal_loss and
            not post.remap_mscoco_category and not post.deploy_mode, 'Wrong native postprocessor')
    # Validate only the new label-free adapter against the already used official loader, no model forwards.
    ds = cfg.val_dataloader.dataset
    parity = []
    for i in range(0, len(ds), 75):
        native, target = ds[i]; image = ds.coco.imgs[ds.ids[i]]
        with Image.open(Path(ident['data']['visible']) / image['file_name']) as im:
            require(torch.equal(native, tensor(transform, im.convert('RGB'), torch)[0]) and
                    target['orig_size'].tolist() == list(im.size), 'Label-free adapter differs')
        parity.append(image['file_name'])
    identity, ids, stems = sealed_identity()
    assets = read(ROOT / 'mmd_r29_production_assets.json')
    require(assets['test_identity_sha256'] == f['test_identity_sha256'], 'Test identity differs')
    bind = {'freeze_sha256': args.sha256, 'checkpoint_sha256': sha(checkpoint),
            'test_identity_sha256': f['test_identity_sha256'], 'exporter_sha256': sha(__file__)}
    stage = out.with_name(out.name + '.partial'); stage.mkdir(parents=True, exist_ok=True)
    identity_path = stage / 'identity.json'
    if identity_path.exists():
        require(read(identity_path) == bind, 'Partial cache identity differs')
    else:
        save(identity_path, bind)
    shards = stage / 'shards'; shards.mkdir(exist_ok=True)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One CUDA device required')
    model.cuda(); rows = {}; computed = 0; reused = 0
    with torch.inference_mode():
        for name, stem in zip(ids, stems):
            target = shards / (stem + '.json.gz')
            expected = identity['files'][name]['sha256']
            if target.exists():
                record = read_gz(target); h = record.pop('payload_sha256')
                require(record['binding'] == bind and record['input_sha256'] == expected and
                        record['stem'] == stem and fingerprint(record) == h, 'Invalid partial shard')
                rows[stem] = unpack({stem: record['rows']})[stem]; reused += 1; continue
            image_path = checked(ROOT / assets['data_root'] / name, expected)
            with Image.open(image_path) as im:
                w, h = im.size; inputs = tensor(transform, im.convert('RGB'), torch).cuda()
            raw = model(inputs)
            require(raw['pred_logits'].shape == (1, 300, 12) and raw['pred_boxes'].shape == (1, 300, 4), 'Wrong native queries')
            result = post(raw, torch.tensor([[w, h]], device='cuda'))[0]
            require(all(torch.isfinite(v).all() for v in result.values()), 'Nonfinite raw prediction')
            values = []
            for label, (x, y, X, Y), score in zip(result['labels'].tolist(), result['boxes'].tolist(), result['scores'].tolist()):
                b = candidate_box(label, (x / w, y / h, X / w, Y / h), score)
                if b is not None:
                    values.append(b)
            rows[stem] = values
            record = dict(binding=bind, stem=stem, input_sha256=expected, rows=packed({stem: values})[stem])
            save(target, {**record, 'payload_sha256': fingerprint(record)}); computed += 1
    write_predictions(stage / 'candidates.json.gz', rows)
    read_candidate_rows(stage / 'candidates.json.gz', stems)
    save(stage / 'report.json', dict(protocol='mmd-r34-test-native-v1', split='Test1000', **bind,
        checkpoint_path=str(checkpoint), checkpoint_epoch=100, training_images=2000,
        h600_training_overlap=True, identity=ident, loaded_ema_sha256=digest.hexdigest(),
        image_stems=stems, images=len(stems), classes=list(T.CLASSES), rows=sum(map(len, rows.values())),
        candidate_sha256=sha(stage / 'candidates.json.gz'), computed_images=computed, reused_images=reused,
        inference=ref['inference'], cpu_tensor_parity_images=parity, native_topk=300, nms=False,
        runtime={n: version(n) for n in ('torch', 'torchvision', 'numpy', 'Pillow')},
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        seconds=time.monotonic() - start, completed_utc=datetime.now(timezone.utc).isoformat()))
    stage.rename(out)
    print(out / 'report.json')


if __name__ == '__main__':
    main()
