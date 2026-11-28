"""Pinned RF-DETR adapter. CPU prepare/environment; CUDA only via explicit fit/collect."""
import argparse
from hashlib import sha256
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from e05_competition_eval import Box, CLASSES, valid_box
from r11_deim import ROOT, DATA_ROOT as DEIM_DATA, prepared, write_json
from r4b_collect_candidates import digest, save_candidates
from r12_rf_runtime import validate_checkpoint

RECIPE = ROOT / 'mmd_r12_rfdetr.json'
DATA = ROOT / 'runs/data/mmd-r12-rf'
WEIGHTS = ROOT / 'weights/pretrained/rfdetr'
ENV = ROOT / '.r12-envs/rfdetr'


def recipe(profile):
    plan = json.loads(RECIPE.read_bytes())
    matches = [p for p in plan['smoke_profiles'] if p['id'] == profile]
    if len(matches) != 1: raise ValueError('Unknown RF profile: ' + profile)
    return plan, matches[0]


def verify_source(root, source):
    for name, expected in source['normalized_sha256'].items():
        actual = sha256((root / name).read_text(encoding='utf-8').rstrip().encode('utf-8')+b'\n').hexdigest()
        if actual != expected: raise ValueError('Pinned RF source differs: ' + name)


def environment():
    from r11_deim_setup import verify_torch
    verify_torch(Path(sys.executable))
    if metadata.version('rfdetr') != '1.12.1': raise ValueError('Requires rfdetr==1.12.1')
    saved = json.loads((ENV / 'environment.json').read_bytes())
    freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    if sha256(freeze.encode()).hexdigest() != saved['freeze_sha256']:
        raise ValueError('RF installed environment differs from Setup freeze')
    import rfdetr
    root = Path(rfdetr.__file__).resolve().parent.parent
    source = json.loads((ROOT / 'mmd_r12_rf_source.json').read_bytes())
    verify_source(root, source)
    # CPU construction validates train fields/API; no CUDA query or model allocation.
    from rfdetr.config import TrainConfig, RFDETRMediumConfig
    from rfdetr.training import build_trainer
    import inspect
    if 'extra_callbacks' not in inspect.signature(build_trainer).parameters:
        raise ValueError('Required additive callback API absent')
    plan, p = recipe('M-768-b2-a8')
    TrainConfig(**plan['train'], dataset_dir=str(DATA), output_dir='unused')
    RFDETRMediumConfig(resolution=p['resolution'], gradient_checkpointing=True)
    import torch
    if torch.cuda.is_initialized(): raise RuntimeError('CPU environment preflight unexpectedly initialized CUDA')
    print('R12_RF_ENVIRONMENT ' + json.dumps({'package': metadata.version('rfdetr'),
          'transformers': metadata.version('transformers'), 'source_commit': source['commit'],
          'cuda_initialized': False}))


def prepare():
    old = prepared(DEIM_DATA)
    if DATA.exists():
        manifest = json.loads((DATA / 'manifest.json').read_bytes())
        if manifest['deim_manifest_sha256'] != digest(DEIM_DATA / 'manifest.json'):
            raise ValueError('RF prepared data differs from frozen DEIM conversion')
        verify_data()
        return
    DATA.mkdir(parents=True)
    annotations = {}
    for source, dest in (('train', 'train'), ('val', 'valid')):
        doc = json.loads((DEIM_DATA / f'{source}.json').read_bytes())
        folder = DATA / dest; folder.mkdir()
        # Categories 0..11 remain explicit; all categories are annotated in Train1400.
        if {a['category_id'] for a in doc['annotations']} != set(range(12)):
            raise ValueError('Each fixed class must occur in the frozen split')
        for image in doc['images']:
            path = Path(old['dataset']) / 'visible' / image['file_name']
            if digest(path) != old['input_sha256'][path.stem]['image']:
                raise ValueError('RGB identity changed: ' + path.stem)
            try: os.link(path, folder / path.name)
            except OSError:
                # Images are small compared with Torch; cross-volume copies preserve exact bytes.
                shutil.copy2(path, folder / path.name)
        target = folder / '_annotations.coco.json'
        write_json(target, doc); annotations[str(target.relative_to(DATA))] = digest(target)
    write_json(DATA / 'manifest.json', {'schema': 'mmd-r12-rf-data-v1',
        'deim_manifest_sha256': digest(DEIM_DATA / 'manifest.json'),
        'classes': list(CLASSES), 'counts': {'train': 1400, 'valid': 600},
        'stems': old['stems'], 'input_sha256': old['input_sha256'],
        'annotations': annotations, 'selection': 'fixed final epoch; H600 excluded from fitting and checkpoint selection'})


def verify_data():
    m = json.loads((DATA / 'manifest.json').read_bytes())
    if m['counts'] != {'train': 1400, 'valid': 600} or m['classes'] != list(CLASSES):
        raise ValueError('RF data is not Train1400/H600')
    if len(set(m['stems']['train'])) != 1400 or len(set(m['stems']['val'])) != 600:
        raise ValueError('RF split image counts differ')
    if m['deim_manifest_sha256'] != digest(DEIM_DATA / 'manifest.json'):
        raise ValueError('RF data no longer matches the frozen R11 manifest')
    if set(m['stems']['train']) & set(m['stems']['val']): raise ValueError('RF split overlap')
    for name, expected in m['annotations'].items():
        if digest(DATA / name) != expected: raise ValueError('RF annotation identity changed')
    for split, stems in (('train', m['stems']['train']), ('valid', m['stems']['val'])):
        images = {p.stem: p for p in (DATA / split).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        if set(images) != set(stems): raise ValueError('RF image IDs differ')
        for stem, path in images.items():
            if digest(path) != m['input_sha256'][stem]['image']: raise ValueError('RF image bytes changed: ' + stem)
    return m


def compliance():
    path = WEIGHTS / 'compliance.json'
    c = json.loads(path.read_bytes())
    if c.get('approved') is not True or not str(c.get('evidence', '')).strip():
        raise ValueError('RF DINOv2/LVD-142M competition eligibility must be explicitly confirmed with evidence')
    if c.get('lineage') != 'DINOv2 LVD-142M + official COCO':
        raise ValueError('Compliance evidence must cover the full pretrained lineage')
    return digest(path)


def identity(a):
    plan, p = recipe(a.profile)
    m = verify_data()
    registry = json.loads((WEIGHTS / 'registry.json').read_bytes())
    entry = registry['weights'][p['model']]
    expected = plan['weights'][p['model']]
    if any(entry[k] != v for k, v in expected.items()) or digest(ROOT / entry['path']) != entry['sha256']:
        raise ValueError('RF pretrained identity changed')
    return {'profile': p, 'epochs': plan['epochs'], 'recipe_sha256': digest(RECIPE),
        'data_sha256': digest(DATA / 'manifest.json'), 'initialization': entry,
        'source': {name: digest(ROOT / name) for name in ('r12_rfdetr.py', 'r12_rf_runtime.py', 'mmd_r12_rf_source.json')},
        'environment_sha256': digest(ENV / 'environment.json'), 'compliance_sha256': compliance(),
        'run': a.name, 'training_images': len(m['stems']['train'])}


def inspect_checkpoint(a, complete=False):
    import torch
    run = ROOT / 'runs/rgbdt' / a.name
    checkpoint = torch.load(run / 'last.ckpt', map_location='cpu', weights_only=False)
    if checkpoint['r12_identity'] != identity(a): raise ValueError('RF checkpoint identity differs')
    validate_checkpoint(checkpoint)
    epoch = int(checkpoint['epoch']) + 1
    plan, _ = recipe(a.profile)
    if epoch != plan['epochs'] if complete else not 1 <= epoch <= plan['epochs']:
        raise ValueError('Unexpected RF committed epoch')
    states = checkpoint['optimizer_states'][0]['state']
    steps = max(float(v['step']) for v in states.values())
    ema = [v for v in checkpoint['callbacks'].values() if 'average_model_state_dict' in v]
    if len(ema) != 1 or steps <= 0 or ema[0]['latest_update_step'] <= 0:
        raise ValueError('Missing applied AdamW/EMA state')
    return {'completed_epochs': epoch, 'optimizer_steps_max': steps,
        'global_step': int(checkpoint['global_step']), 'ema_updates': ema[0]['latest_update_step'],
        'checkpoint_sha256': digest(run / 'last.ckpt'), **checkpoint['r12_telemetry']}


def fit(a):
    import torch
    environment()
    ident = identity(a)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    from rfdetr import config
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from r12_rf_runtime import callback_type, checkpoint_io_type
    from pytorch_lightning import seed_everything
    plan, p = recipe(a.profile)
    run = ROOT / 'runs/rgbdt' / a.name
    if not a.resume and run.exists(): raise FileExistsError(run)
    previous = inspect_checkpoint(a) if a.resume else None
    if previous and previous['completed_epochs'] == plan['epochs']:
        write_json(run / 'complete.json', inspect_checkpoint(a, complete=True))
        return
    if previous and a.interrupt_after_epoch and previous['completed_epochs'] >= a.interrupt_after_epoch:
        raise ValueError('Smoke resume stop must advance the epoch')
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(plan['train']['seed'], workers=True)
    # One official module owns model/loss/optimizer/scheduler; only lifecycle is project-specific.
    mc = getattr(config, p['model']+'Config')(num_classes=12, resolution=p['resolution'],
        gradient_checkpointing=p['gradient_checkpointing'],
        pretrain_weights=str(ROOT / ident['initialization']['path']), device='cuda')
    train = dict(plan['train'])
    if a.resume:
        # The pinned official resume hook inherits these settings from checkpoint args.
        for key in ('lr', 'lr_encoder', 'weight_decay'): train.pop(key)
    tc = config.TrainConfig(**train, dataset_dir=str(DATA), output_dir=str(run),
        batch_size=p['batch_size'], grad_accum_steps=p['grad_accum_steps'], class_names=list(CLASSES))
    write_json(run / 'r12_config.json', {'identity': ident, 'model': mc.model_dump(mode='json'), 'train': tc.model_dump(mode='json')})
    module = RFDETRModelModule(mc, tc)
    if module.model.class_embed.out_features != len(CLASSES) + 1:
        raise ValueError('Pinned RF 12-foreground plus reserved output-slot contract differs')
    data = RFDETRDataModule(mc, tc)
    data.setup('fit')
    if data.class_names != list(CLASSES): raise ValueError('Official loader changed class order')
    boundary = callback_type()(ident, a.stop_file, a.interrupt_after_epoch)
    trainer = build_trainer(tc, mc, accelerator='gpu', devices=1, extra_callbacks=[boundary])
    trainer.strategy.checkpoint_io = checkpoint_io_type()(trainer.strategy.checkpoint_io)
    torch.cuda.reset_peak_memory_stats()
    trainer.fit(module, data, ckpt_path=str(run / 'last.ckpt') if a.resume else None)
    final = inspect_checkpoint(a)
    if previous and (final['optimizer_steps_max'] <= previous['optimizer_steps_max'] or final['global_step'] <= previous['global_step']):
        raise ValueError('RF resumed optimizer/loop did not advance')
    if final['completed_epochs'] < plan['epochs']:
        raise SystemExit(75)
    write_json(run / 'complete.json', inspect_checkpoint(a, complete=True))


def convert_detections(detections, width, height):
    boxes = []
    if not (len(detections.xyxy) == len(detections.confidence) == len(detections.class_id)):
        raise ValueError('RF detections are not aligned')
    if len(detections.xyxy) > 300: raise ValueError('RF candidate budget changed')
    for xyxy, confidence, category in zip(detections.xyxy, detections.confidence, detections.class_id):
        x1, y1, x2, y2 = map(float, xyxy)
        category = float(category); confidence = float(confidence)
        if not all(math.isfinite(v) for v in (x1,y1,x2,y2,confidence,category)) or int(category) != category:
            raise ValueError('Invalid RF prediction')
        # The fixed official builder allocates num_classes+1 logits. Slot 12 has
        # no foreground category in this zero-based dataset; retain every foreground score.
        if int(category) == len(CLASSES): continue
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('RF pixel xyxy outside original image')
        box = Box(int(category), ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height), confidence)
        if not valid_box(box): raise ValueError('Invalid RF normalized candidate')
        boxes.append(box)
    return boxes


def collect(a):
    import torch
    from PIL import Image
    from rfdetr import RFDETR
    done = inspect_checkpoint(a, complete=not a.smoke_preview)
    if a.smoke_preview and done['completed_epochs'] != 2:
        raise ValueError('RF Smoke preview requires resumed epoch2')
    run = ROOT / 'runs/rgbdt' / a.name
    checkpoint = torch.load(run / 'last.ckpt', map_location='cpu', weights_only=False)
    model = RFDETR.from_checkpoint(run / 'last.ckpt', trust_checkpoint=True, device='cuda')
    # Official EMA payload wraps AveragedModel -> Lightning module -> detector.
    ema = next(v['average_model_state_dict'] for v in checkpoint['callbacks'].values() if 'average_model_state_dict' in v)
    state = {k[len('module.model.'):]: v for k,v in ema.items() if k.startswith('module.model.')}
    if not state: raise ValueError('Pinned EMA state layout differs')
    model.model.model.load_state_dict(state, strict=True)
    model.model.model.eval()
    if list(model.class_names) != list(CLASSES): raise ValueError('RF inference class order differs')
    m = verify_data(); stems = m['stems']['val'][::25] if a.smoke_preview else m['stems']['val']
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    paths = {p.stem: p for p in (DATA/'valid').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
    values, dimensions = {}, {}
    for stem in stems:
        if a.stop_file and a.stop_file.exists(): raise SystemExit(75)
        with Image.open(paths[stem]) as image:
            image = image.convert('RGB'); dimensions[stem] = list(image.size)
            detection = model.predict(image, threshold=0.0, include_source_image=False)
            values[stem] = convert_detections(detection, *image.size)
    cache = a.output/'candidates.json.gz'; save_candidates(cache, values)
    write_json(a.output/'report.json', {'protocol':'mmd-r12-rf-candidates-v1', 'candidate_family':'rf',
        'scope':'holdout', 'preview':a.smoke_preview, 'images':len(stems), 'image_stems':stems,
        'classes':list(CLASSES), 'dimensions':dimensions, 'training_images':1400,
        'checkpoint_sha256':done['checkpoint_sha256'], 'candidate_sha256':digest(cache),
        'identity':checkpoint['r12_identity'], 'inference':{'threshold':0.0,'max_rows':300,'nms':False,'weights':'final EMA','precision':'FP32','excluded_reserved_slot':12},
        'data_manifest_sha256':digest(DATA/'manifest.json'), 'row_format':'class, normalized cx cy w h, raw confidence',
        'selection':'fixed final epoch; independent RF H600 with historical ensemble selection bias'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('environment','preflight','prepare','fit','inspect','collect'))
    parser.add_argument('--name', default='mmd-r12-rf')
    parser.add_argument('--profile', default='M-768-b2-a8')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--complete', action='store_true')
    parser.add_argument('--smoke-preview', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int, choices=(1,2))
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.name): parser.error('Invalid run name')
    if a.mode == 'environment': environment()
    elif a.mode == 'preflight':
        environment(); identity(a); print('RF CPU source/data/weight/environment/compliance preflight passed')
    elif a.mode == 'prepare': prepare()
    elif a.mode == 'fit': fit(a)
    elif a.mode == 'inspect': print('R12_RF_CHECKPOINT '+json.dumps(inspect_checkpoint(a, a.complete)))
    elif a.mode == 'collect':
        if a.output is None: parser.error('collect requires --output')
        collect(a)


if __name__ == '__main__': main()
