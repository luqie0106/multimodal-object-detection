"""R15 RF official training and native export, reusing the audited R12 lifecycle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import urllib.request

from e05_competition_eval import CLASSES
from r11_deim import ROOT, write_json
from r4b_collect_candidates import digest, save_candidates
import r12_rfdetr as legacy


def plan(a):
    p = json.loads(a.config.read_bytes())
    if p['schema'] != 'mmd-r15-rf-v1' or p['training_images'] not in (1400, 2000):
        raise ValueError('Invalid R15 RF recipe')
    return p


def data_root(p):
    return legacy.DATA if p['training_images'] == 1400 else ROOT / 'runs/data/mmd-r15-rf-full'


def prepare(a):
    p = plan(a)
    original = legacy.verify_data()
    spec = p['initialization']; weight = ROOT / spec['path']
    if not weight.exists():
        partial = weight.with_suffix('.download')
        if partial.exists():
            raise FileExistsError(partial)
        urllib.request.urlretrieve(spec['url'], partial)
        if hashlib.md5(partial.read_bytes()).hexdigest() != spec['md5']:
            raise ValueError('Official pretrained MD5 mismatch')
        partial.rename(weight)
    if hashlib.md5(weight.read_bytes()).hexdigest() != spec['md5']:
        raise ValueError('Pretrained MD5 mismatch')
    root = data_root(p)
    if p['training_images'] == 2000 and not root.exists():
        docs = [json.loads((legacy.DATA / s / '_annotations.coco.json').read_bytes()) for s in ('train', 'valid')]
        full = {'images': docs[0]['images'] + docs[1]['images'],
                'annotations': [], 'categories': docs[0]['categories']}
        for d in docs:
            for row in d['annotations']:
                full['annotations'].append({**row, 'id': len(full['annotations']) + 1})
        for split, doc in [('train', full), ('valid', docs[1])]:
            folder = root / split; folder.mkdir(parents=True)
            for image in doc['images']:
                source = ROOT / 'datasets/Train2000/visible' / image['file_name']
                os.link(source, folder / image['file_name'])
            write_json(folder / '_annotations.coco.json', doc)
        write_json(root / 'manifest.json', {
            'source_manifest_sha256': digest(legacy.DATA / 'manifest.json'),
            'training_images': 2000, 'h600_training_overlap': True,
            'stems': {'train': original['stems']['train'] + original['stems']['val'], 'val': original['stems']['val']},
            'annotations': {s: digest(root / s / '_annotations.coco.json') for s in ('train', 'valid')}})
    verify_data(p)
    print(json.dumps({'prepared': p['id'], 'weight_sha256': digest(weight)}))


def verify_data(p):
    original = legacy.verify_data()
    if p['training_images'] == 1400:
        return original
    root = data_root(p); m = json.loads((root / 'manifest.json').read_bytes())
    if m['source_manifest_sha256'] != digest(legacy.DATA / 'manifest.json'):
        raise ValueError('Full data source changed')
    if set(m['stems']['train']) != set(original['stems']['train']) | set(original['stems']['val']):
        raise ValueError('Full training IDs differ')
    for split, expected in m['annotations'].items():
        if digest(root / split / '_annotations.coco.json') != expected:
            raise ValueError('Full annotations changed')
    return m


def identity(a):
    p = plan(a); verify_data(p)
    weight = ROOT / p['initialization']['path']
    if hashlib.md5(weight.read_bytes()).hexdigest() != p['initialization']['md5']:
        raise ValueError('Initialization changed')
    return {'recipe': p, 'recipe_sha256': digest(a.config), 'run': a.name,
            'initialization_sha256': digest(weight), 'data_manifest_sha256': digest(data_root(p) / 'manifest.json'),
            'environment_sha256': digest(legacy.ENV / 'environment.json'),
            'source_sha256': {n: digest(ROOT / n) for n in ('r15_rf.py', 'r12_rf_runtime.py', 'mmd_r12_rf_source.json')}}


def inspect(a, complete=False):
    import torch
    from r12_rf_runtime import validate_checkpoint
    run = ROOT / 'runs/rgbdt' / a.name
    ck = torch.load(run / 'last.ckpt', map_location='cpu', weights_only=False)
    if ck['r12_identity'] != identity(a):
        raise ValueError('Run identity changed')
    validate_checkpoint(ck)
    epoch = int(ck['epoch']) + 1
    if not 1 <= epoch <= plan(a)['epochs'] or complete and epoch != plan(a)['epochs']:
        raise ValueError('Unexpected committed epoch')
    ema = next(v for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    result = {'completed_epochs': epoch, 'global_step': ck['global_step'],
              'optimizer_steps_max': max(float(v['step']) for v in ck['optimizer_states'][0]['state'].values()),
              'ema_updates': ema['latest_update_step'], 'checkpoint_sha256': digest(run / 'last.ckpt'),
              **ck['r12_telemetry']}
    write_json(run / 'inspection.json', result)
    return result


def fit(a):
    import torch
    from rfdetr import config
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from pytorch_lightning import seed_everything
    from r12_rf_runtime import callback_type, checkpoint_io_type
    legacy.environment(); p = plan(a); ident = identity(a)
    run = ROOT / 'runs/rgbdt' / a.name
    previous = inspect(a) if a.resume else None
    if not a.resume and run.exists():
        raise FileExistsError(run)
    if previous and previous['completed_epochs'] == p['epochs']:
        write_json(run / 'complete.json', inspect(a, True)); return
    if previous and a.interrupt_after_epoch and previous['completed_epochs'] >= a.interrupt_after_epoch:
        raise SystemExit(75)
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(p['train']['seed'], workers=True)
    mc = getattr(config, p['model'] + 'Config')(num_classes=12, resolution=p['resolution'],
        gradient_checkpointing=p['gradient_checkpointing'], pretrain_weights=str(ROOT / p['initialization']['path']), device='cuda')
    train = {**p['train'], 'epochs': p['epochs']}
    if a.resume:
        for key in ('lr', 'lr_encoder', 'weight_decay'): train.pop(key)
    tc = config.TrainConfig(**train, dataset_dir=str(data_root(p)), output_dir=str(run),
        batch_size=p['batch_size'], grad_accum_steps=p['grad_accum_steps'], class_names=list(CLASSES))
    if not a.resume:
        write_json(run / 'config.json', {'identity': ident, 'model': mc.model_dump(mode='json'), 'train': tc.model_dump(mode='json')})
    module = RFDETRModelModule(mc, tc)
    if module.model.class_embed.out_features != 13:
        raise ValueError('Foreground/reserved slot contract differs')
    data = RFDETRDataModule(mc, tc); data.setup('fit')
    # Official loader pads to an effective-batch multiple (1400 -> 1408).
    # Verify unique source dataset size, not the accumulation-aligned wrapper.
    if data.class_names != list(CLASSES) or len(data._dataset_train) != p['training_images']:
        raise ValueError('Class order or training size differs')
    class Boundary(callback_type()):
        def on_train_epoch_end(self, trainer, module):
            super().on_train_epoch_end(trainer, module)
            write_json(run / 'progress.json', {
                'completed_epochs': trainer.current_epoch + 1, 'target_epochs': p['epochs'],
                'global_step': trainer.global_step,
                'learning_rates': [group['lr'] for group in trainer.optimizers[0].param_groups],
                'metrics': {k: float(v.detach().cpu()) if hasattr(v, 'detach') else float(v)
                            for k, v in trainer.callback_metrics.items() if getattr(v, 'numel', lambda: 1)() == 1},
                'epoch_seconds': self.epochs,
                'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                'augmentation': 'official fixed-scale pipeline; no epoch-dependent augmentation shutdown'})
    boundary = Boundary(ident, a.stop_file, a.interrupt_after_epoch)
    trainer = build_trainer(tc, mc, accelerator='gpu', devices=1, extra_callbacks=[boundary])
    trainer.strategy.checkpoint_io = checkpoint_io_type()(trainer.strategy.checkpoint_io)
    torch.cuda.reset_peak_memory_stats()
    trainer.fit(module, data, ckpt_path=str(run / 'last.ckpt') if a.resume else None)
    done = inspect(a)
    if previous and (done['global_step'] <= previous['global_step'] or done['optimizer_steps_max'] <= previous['optimizer_steps_max']):
        raise ValueError('Resumed optimizer failed to advance')
    if done['completed_epochs'] < p['epochs']:
        raise SystemExit(75)
    write_json(run / 'complete.json', inspect(a, True))


def collect(a):
    import torch
    from rfdetr import RFDETR
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule
    from r12_rf_parity_evidence import cpu, callback_targets, plain
    from r12_rf_export_recovery import convert_detections
    done = inspect(a, complete=not a.preview); p = plan(a)
    run = ROOT / 'runs/rgbdt' / a.name
    checkpoint = run / ('last.ckpt' if a.weights == 'final' else 'checkpoint_best_ema.pth')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if a.weights == 'final':
        ema = next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
        state = {k.removeprefix('module.model.'): v for k, v in ema.items() if k.startswith('module.model.')}
    else:
        state = ck['model']
    model = RFDETR.from_checkpoint(checkpoint, trust_checkpoint=True, device='cuda')
    model.model.model.load_state_dict(state, strict=True)
    fingerprint = hashlib.sha256()
    for key, value in model.model.model.state_dict().items():
        if not torch.equal(value.cpu(), state[key].cpu()): raise ValueError('EMA state differs')
        fingerprint.update(key.encode()); fingerprint.update(value.cpu().contiguous().numpy().tobytes())
    model.model.model.to('cuda').eval()
    if list(model.class_names) != list(CLASSES): raise ValueError('Inference classes differ')
    conf = json.loads((run / 'config.json').read_bytes())
    tc = TrainConfig(**{**conf['train'], 'num_workers': 0, 'eval_batch_size': 1})
    data = RFDETRDataModule(model.model_config, tc); data.setup('validate'); loader = data.val_dataloader()
    annotation = json.loads((data_root(p) / 'valid/_annotations.coco.json').read_bytes())
    images = {x['id']: x for x in annotation['images']}
    wanted = set(verify_data(p)['stems']['val'][::25] if a.preview else verify_data(p)['stems']['val'])
    if a.output.exists(): raise FileExistsError(a.output)
    (a.output / 'images').mkdir(parents=True)
    values = {}; dimensions = {}; records = []
    with torch.inference_mode():
        for samples, targets in loader:
            image_id = int(targets[0]['image_id'].item()); image = images[image_id]
            stem = Path(image['file_name']).stem
            if stem not in wanted: continue
            if a.stop_file and a.stop_file.exists(): raise SystemExit(75)
            w, h = image['width'], image['height']
            sizes = torch.stack([t['orig_size'] for t in targets]).to('cuda')
            with torch.autocast('cuda', dtype=torch.float16):
                raw = model.model.model(samples.to('cuda'))
                post = model.model.postprocess(raw, sizes)[0]
            post = cpu(post)
            gt = callback_targets(list(targets), tc, loader.dataset)
            values[stem] = convert_detections(SimpleNamespace(xyxy=post['boxes'].float().numpy(),
                confidence=post['scores'].float().numpy(), class_id=post['labels'].numpy()), w, h)
            torch.save({'post': post, 'callback_targets': gt, 'image_id': image_id, 'orig_size': [h, w]}, a.output / 'images' / f'{stem}.pt')
            dimensions[stem] = [w, h]; records.append({'stem': stem, 'image_id': image_id})
    if set(values) != wanted: raise ValueError('Export coverage differs')
    save_candidates(a.output / 'candidates.json.gz', values)
    write_json(a.output / 'report.json', {'protocol': 'mmd-r15-candidates-v1', 'candidate_family': 'rf',
        'images': len(values), 'image_stems': list(values), 'classes': list(CLASSES), 'preview': a.preview,
        'training_images': p['training_images'], 'h600_training_overlap': p['training_images'] == 2000,
        'checkpoint_sha256': digest(checkpoint), 'checkpoint_path': str(checkpoint),
        'checkpoint_epoch': int(ck['epoch']) + 1, 'checkpoint_selection_bias': a.weights == 'best',
        'candidate_sha256': digest(a.output / 'candidates.json.gz'), 'dimensions': dimensions, 'records': records,
        'loaded_ema_sha256': fingerprint.hexdigest(), 'train_config': tc.model_dump(mode='json'),
        'identity': conf['identity'], 'complete': done,
        'inference': {'precision': 'native FP16 autocast', 'loader': 'official validation PIL aspect resize/normalize/padding',
                      'postprocess': 'official raw top300, clip/filter reserved12 and zero area; no NMS; threshold0'}})


def native_score(a):
    import torch
    from r12_rf_parity_evidence import compare_evaluators, pixel_predictions, plain
    from r11_candidate_eval import _read_rows
    report = json.loads((a.output / 'report.json').read_bytes())
    bank = _read_rows(a.output / 'candidates.json.gz'); posts = []; targets = []; converted = []
    for row in report['records']:
        stem = row['stem']; item = torch.load(a.output / 'images' / f'{stem}.pt', map_location='cpu', weights_only=False)
        posts.append(item['post']); targets.append(item['callback_targets'][0])
        converted.append(pixel_predictions(bank[stem], *report['dimensions'][stem]))
    tc = report['train_config']
    result = {k: compare_evaluators(v, targets, tc['eval_backend'], tc['eval_max_dets']) for k, v in [('full_post', posts), ('converted', converted)]}
    result['h600_training_overlap'] = report['h600_training_overlap']
    write_json(a.output / 'native-score.json', plain(result))
    if not all(result[k]['passed'] for k in ('full_post', 'converted')):
        raise ValueError('Native evaluator parity failed')
    report['native_score_artifact'] = {'path': 'native-score.json', 'sha256': digest(a.output / 'native-score.json')}
    write_json(a.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'fit', 'inspect', 'collect', 'native_score'))
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--name', default='unused')
    parser.add_argument('--resume', action='store_true'); parser.add_argument('--preview', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int, default=0)
    parser.add_argument('--weights', choices=('final', 'best'), default='final')
    parser.add_argument('--stop-file', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = globals()[args.mode](args)
    if result is not None: print(json.dumps(result))
