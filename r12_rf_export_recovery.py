"""R12 post-training export; leaves the training adapter and checkpoint identity intact."""
import argparse
import math
from pathlib import Path
import r12_rfdetr as rf
from e05_competition_eval import Box, CLASSES, valid_box


def convert_detections(detections, width, height):
    if width <= 0 or height <= 0:
        raise ValueError('Invalid image dimensions')
    if not (len(detections.xyxy) == len(detections.confidence) == len(detections.class_id)) or len(detections.xyxy) > 300:
        raise ValueError('Invalid RF detection array lengths')
    boxes = []
    for xyxy, confidence, category in zip(detections.xyxy, detections.confidence, detections.class_id):
        x1,y1,x2,y2 = map(float, xyxy)
        confidence, category = float(confidence), float(category)
        if not all(map(math.isfinite, (x1,y1,x2,y2,confidence,category))) or category != int(category):
            raise ValueError('Invalid RF prediction')
        if not 0 <= category <= len(CLASSES) or not 0 <= confidence <= 1:
            raise ValueError('Invalid RF class or confidence')
        if x1 > x2 or y1 > y2:
            raise ValueError('Reversed RF box')
        if int(category) == len(CLASSES):
            continue
        x1, x2 = max(0., min(width, x1)), max(0., min(width, x2))
        y1, y2 = max(0., min(height, y1)), max(0., min(height, y2))
        if x1 == x2 or y1 == y2:
            continue
        box = Box(int(category), ((x1+x2)/(2*width),(y1+y2)/(2*height),(x2-x1)/width,(y2-y1)/height), confidence)
        if not valid_box(box):
            raise ValueError('Invalid RF normalized candidate')
        boxes.append(box)
    return boxes


def collect(a):
    import torch
    from PIL import Image
    from rfdetr import RFDETR
    done = rf.inspect_checkpoint(a, complete=True)
    if done['checkpoint_sha256'] != 'ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896':
        raise ValueError('Final RF checkpoint differs from completed R12 evidence')
    run = rf.ROOT / 'runs/rgbdt' / a.name
    last = torch.load(run / 'last.ckpt', map_location='cpu', weights_only=False)
    selected = run / ('last.ckpt' if a.weights == 'final' else 'checkpoint_best_ema.pth')
    model = RFDETR.from_checkpoint(selected, trust_checkpoint=True, device='cuda')
    if a.weights == 'final':
        ema = next(v['average_model_state_dict'] for v in last['callbacks'].values() if 'average_model_state_dict' in v)
        state = {k[len('module.model.'):]: v for k,v in ema.items() if k.startswith('module.model.')}
        if not state: raise ValueError('Pinned EMA state layout differs')
        model.model.model.load_state_dict(state, strict=True)
        metadata = {'completed_epochs': done['completed_epochs'], 'metric': None}
    else:
        best = torch.load(selected, map_location='cpu', weights_only=False)
        if not isinstance(best, dict) or 'model' not in best or 'epoch' not in best:
            raise ValueError('Unexpected official best EMA checkpoint format')
        metadata = {'checkpoint_epoch_raw': int(best['epoch']), 'checkpoint_keys': sorted(best.keys()),
                    'selection_metric': 'native validation EMA mAP50-95', 'one_based_epoch_interpretation': int(best['epoch']) + 1,
                    'selection_bias': 'H600 was used for checkpoint selection; not independent generalization evidence'}
    model.model.model.eval()
    if list(model.class_names) != list(CLASSES): raise ValueError('RF inference class order differs')
    m = rf.verify_data(); stems = m['stems']['val']
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    paths = {p.stem:p for p in (rf.DATA/'valid').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
    values, dimensions = {}, {}
    for stem in stems:
        if a.stop_file and a.stop_file.exists(): raise SystemExit(75)
        with Image.open(paths[stem]) as image:
            image = image.convert('RGB'); dimensions[stem] = list(image.size)
            values[stem] = convert_detections(model.predict(image, threshold=0.0, include_source_image=False), *image.size)
    cache = a.output/'candidates.json.gz'; rf.save_candidates(cache, values)
    rf.write_json(a.output/'report.json', {'protocol':'mmd-r12-rf-candidates-v1','candidate_family':'rf',
        'scope':'holdout','preview':False,'images':len(stems),'image_stems':stems,'classes':list(CLASSES),
        'dimensions':dimensions,'training_images':1400,'checkpoint_sha256':rf.digest(selected),
        'final_checkpoint_sha256':done['checkpoint_sha256'],'candidate_sha256':rf.digest(cache),
        'identity':last['r12_identity'],'selection':metadata,'data_manifest_sha256':rf.digest(rf.DATA/'manifest.json'),
        'inference':{'threshold':0.0,'max_rows':300,'nms':False,'weights':a.weights+' EMA','precision':'FP32',
                     'excluded_reserved_slot':12,'geometry':'clip to image, discard zero-area'}})


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--profile',required=True)
    p.add_argument('--weights',choices=('final','best'),required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-file',type=Path);a=p.parse_args();collect(a)
