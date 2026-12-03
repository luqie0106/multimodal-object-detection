"""Windows-only, CPU-only data/scale probe. Does not import a model or trainer."""
import os
import sys
if sys.platform != 'win32':
    raise SystemExit('Windows CPU only')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['HF_HUB_OFFLINE'] = '1'
import ctypes
k32 = ctypes.windll.kernel32
k32.GetCurrentProcess.restype = ctypes.c_void_p
handle = k32.GetCurrentProcess()
if not k32.SetPriorityClass(ctypes.c_void_p(handle), 0x4000):
    raise OSError('Cannot set BelowNormal priority')
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(2)
from PIL import Image
from crop import corner_windows, crop_target
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    recipe = json.loads((ROOT / 'mmd_r28_deimv2_x.json').read_bytes())
    source = ROOT / recipe['source_root']
    sys.path.insert(0, str(source))
    from engine.data.dataset.coco_dataset import CocoDetection
    from r12_deim_transforms import install
    install()
    from engine.data.transforms._transforms import ConvertBoxes, ConvertPILImage
    from torchvision.transforms import v2
    ann = ROOT / recipe['data_root'] / 'train.json'
    doc = json.loads(ann.read_bytes())
    assert len(doc['images']) == 1400 and len(doc['annotations']) == 10389
    dataset = CocoDetection(str(ROOT / 'datasets/Train2000/visible'), str(ann), transforms=None)
    by_id = defaultdict(list)
    for a in doc['annotations']:
        by_id[a['image_id']].append(a)
    by_image = {i['id']: i for i in doc['images']}
    # Novel resolution diagnostic: apparent minimum side, all original Train1400 GT.
    scales = {}
    for size in (1024, 1152, 1280, 1536):
        sides = []
        for a in doc['annotations']:
            i = by_image[a['image_id']]
            sides.append(min(a['bbox'][2] * size / i['width'], a['bbox'][3] * size / i['height']))
        scales[str(size)] = {'min_side_lt4': int((np.array(sides) < 4).sum()),
                             'min_side_lt8': int((np.array(sides) < 8).sum()),
                             'min_side_lt16': int((np.array(sides) < 16).sum()),
                             'quantiles': np.quantile(sides, [.01, .1, .5]).tolist()}
    # First four + densest four, selected from train annotations only.
    ids = list(dict.fromkeys(dataset.ids[:4] + sorted(dataset.ids, key=lambda x: (-len(by_id[x]), x))[:4]))
    checks = []
    pipeline = v2.Compose([v2.Resize((1024, 1024)), ConvertPILImage(dtype='float32', scale=True),
                           ConvertBoxes(fmt='cxcywh', normalize=True)])
    for image_id in ids:
        idx = dataset.ids.index(image_id)
        im, target = dataset.load_item(idx)
        original = target['boxes'].clone()
        for win in corner_windows(im.size):
            crop, out = crop_target(im, target, win)
            # Independent scalar oracle from official prepared boxes.
            expected = []
            labels = []
            for b, label in zip(original.tolist(), target['labels'].tolist()):
                q = [max(0, min(win[2]-win[0], b[0]-win[0])), max(0, min(win[3]-win[1], b[1]-win[1])),
                     max(0, min(win[2]-win[0], b[2]-win[0])), max(0, min(win[3]-win[1], b[3]-win[1]))]
                if q[2]-q[0] >= 1 and q[3]-q[1] >= 1:
                    expected.append(q); labels.append(label)
            assert np.allclose(out['boxes'].numpy(), np.array(expected).reshape(-1, 4), atol=1e-4, rtol=0)
            assert labels == out['labels'].tolist()
            assert torch.equal(original, target['boxes'])
            image_tensor, normalized = pipeline(crop, out)
            assert tuple(image_tensor.shape) == (3, 1024, 1024)
            assert torch.isfinite(image_tensor).all() and torch.isfinite(normalized['boxes']).all()
            xy = normalized['boxes'].as_subclass(torch.Tensor)
            assert ((xy >= 0) & (xy <= 1)).all()
            checks.append({'image_id': image_id, 'window': win, 'kept': len(labels)})
        del im, image_tensor
    # Empty-target / truncated-target behavior, without requiring a real empty crop.
    empty = dict(target)
    for key in ('boxes', 'labels', 'iscrowd', 'area'):
        empty[key] = target[key][:0]
    _, empty = crop_target(Image.new('RGB', (1920, 1080)), empty, (0, 0, 1200, 675))
    assert empty['boxes'].shape == (0, 4)
    assert not torch.cuda.is_initialized()
    result = {'status': 'PASS', 'platform': sys.platform, 'torch': torch.__version__, 'threads': torch.get_num_threads(),
              'interop_threads': torch.get_num_interop_threads(), 'priority_class': int(k32.GetPriorityClass(ctypes.c_void_p(handle))),
              'cuda_initialized': torch.cuda.is_initialized(), 'train_images': 1400, 'train_gt': 10389,
              'annotation_sha256': sha256(ann.read_bytes()).hexdigest(), 'scales': scales,
              'real_crop_checks': checks, 'empty_target_pass': True, 'seconds': perf_counter()-t,
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name('crop.py'))},
              'limits': 'Data contract only. No detector forward/backward, GPU memory/timing, AP or training pipeline admission.'}
    (args.out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
