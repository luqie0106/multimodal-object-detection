"""CPU acceptance of the real frozen DEIM sample/augmentation/worker path.

Uses real Train1400/H600 files and upstream transforms. Does not construct a
model, initialize CUDA, change probabilities, or launch any GPU work.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import gc
import inspect
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from r11_deim import ROOT, DATA_ROOT, UPSTREAM, REGISTRY, runtime, configuration, prepared, write_json
from r4b_collect_candidates import digest


@contextmanager
def branch_draws(mosaic, mixup):
    """Select branch draws at the two actual policy sites, not globally."""
    original = random.random
    def draw():
        caller = inspect.currentframe().f_back
        name = caller.f_code.co_name
        file = Path(caller.f_code.co_filename).name
        if name == 'stop_epoch_forward' and file == 'container.py':
            return 0.0 if mosaic else 1.0
        if name == 'apply_mixup' and file == 'dataloader.py':
            return 0.0 if mixup else 1.0
        return original()
    with patch.object(random, 'random', draw):
        yield


@contextmanager
def trace_transforms(transforms, calls):
    """Observe real methods; every replacement delegates to the original body."""
    def watch(op, method, body):
        name = type(op).__name__
        def observed(*args, **kwargs):
            calls[name][method] += 1
            result = body(*args, **kwargs)
            if method == 'make_params' and name == 'RandomIoUCrop' and result:
                calls[name]['nonempty_crop_params'] += 1
            return result
        return observed
    with ExitStack() as stack:
        for op in transforms:
            for method in ('forward', 'transform', 'make_params'):
                if hasattr(op, method):
                    stack.enter_context(patch.object(op, method, watch(op, method, getattr(op, method))))
            if type(op).__name__ == 'Mosaic':
                method = 'load_samples_from_dataset'
                stack.enter_context(patch.object(op, method, watch(op, method, getattr(op, method))))
        yield


def validate(images, targets, *, size, normalized, expected_batch):
    import torch
    if not isinstance(images, torch.Tensor) or images.dtype != torch.float32:
        raise ValueError('Images must be float32 tensors')
    if tuple(images.shape) != (expected_batch, 3, size, size):
        raise ValueError(f'Unexpected image shape: {tuple(images.shape)}')
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError('Images must be finite RGB in [0,1]')
    if len(targets) != expected_batch: raise ValueError('Image/target batch lengths differ')
    output=[]
    for target in targets:
        boxes, labels = target['boxes'], target['labels']
        if boxes.dtype != torch.float32 or boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) != len(labels):
            raise ValueError('Bounding-box/label shapes differ')
        if labels.dtype != torch.int64 or (labels.numel() and (labels.min() < 0 or labels.max() >= 12)):
            raise ValueError('Labels must be int64 project IDs 0..11')
        if not torch.isfinite(boxes).all(): raise ValueError('Nonfinite boxes')
        if len(boxes):
            if normalized:
                center, extent = boxes[:, :2], boxes[:, 2:]
                if (extent <= 0).any() or (center-extent/2 < -1e-5).any() or (center+extent/2 > 1+1e-5).any():
                    raise ValueError('Training boxes must be normalized positive cxcywh within image')
            else:
                if (boxes[:, 2:] <= boxes[:, :2]).any() or (boxes < -1e-4).any() or (boxes > size+1e-4).any():
                    raise ValueError('Validation boxes must be pixel XYXY within resized image')
        if 'area' in target and (not torch.isfinite(target['area']).all() or (target['area'] < 0).any()):
            raise ValueError('Invalid source area metadata')
        if 'mixup' in target and len(target['mixup']) != len(labels):
            raise ValueError('MixUp target field length differs')
        if 'mixup' in target and (not torch.isfinite(target['mixup']).all() or (target['mixup'] < 0).any() or (target['mixup'] > 1).any()):
            raise ValueError('Invalid MixUp ratios')
        output.append({'image_id':target['image_id'].reshape(-1).tolist(), 'boxes':len(boxes), 'mixup':'mixup' in target})
    return output


def uncovered(calls, names):
    missing=[]
    for name in names:
        row=calls[name]
        if name == 'Mosaic': good=row['load_samples_from_dataset'] > 0
        elif name == 'RandomIoUCrop': good=row['nonempty_crop_params'] > 0
        elif name == 'SanitizeBoundingBoxes': good=row['forward'] > 0
        else: good=row['transform'] > 0
        if not good: missing.append(name)
    return missing


def worker_iteration(loader, *, epoch, size, normalized):
    import torch
    # Use the original configured loader, original num_workers and installed
    # top-level initializer. Spawn is explicitly selected on every host.
    if loader.num_workers != 2: raise ValueError('Expected the frozen two-worker DataLoader')
    if normalized: loader.set_epoch(epoch)
    loader.multiprocessing_context = 'spawn'
    iterator = iter(loader)
    try:
        pids=[p.pid for p in iterator._workers]
        if len(pids)!=2 or any(pid is None for pid in pids): raise ValueError('Two real worker processes were not started')
        rows=[]
        for _ in range(2):
            images, targets = next(iterator)
            rows.append(validate(images, targets, size=size, normalized=normalized, expected_batch=loader.batch_size))
        return {'workers':loader.num_workers,'worker_pids':pids,'batches':rows,'context':'spawn','epoch':epoch}
    finally:
        iterator._shutdown_workers()
        del iterator
        gc.collect()


def run(a):
    import torch
    import torchvision
    from r12_deim_transforms import configure_workers
    if a.output.exists(): raise FileExistsError('Use a fresh diagnostic output directory: '+str(a.output))
    a.output.mkdir(parents=True)
    if torch.cuda.is_initialized(): raise RuntimeError('CPU acceptance must start without CUDA initialized')
    if torch.__version__ != '2.7.1+cu128' or torchvision.__version__ != '0.22.1+cu128':
        raise ValueError('This acceptance targets the actual Windows DEIM Torch/torchvision contract')
    plan,p=runtime(a)
    cfg,_,_=configuration(a,a.output)
    configure_workers(cfg)
    train,val=cfg.train_dataloader,cfg.val_dataloader
    ops=train.dataset._transforms.transforms
    names={type(op).__name__ for op in ops}
    expected={op['type'] for op in cfg.yaml_cfg['train_dataloader']['dataset']['transforms']['ops']}
    if names != expected: raise ValueError('Instantiated transform list differs from frozen config')
    mosaic=next(op for op in ops if type(op).__name__=='Mosaic')
    if mosaic.use_cache is not False or mosaic.probability != 1.0:
        raise ValueError('Frozen Mosaic dataset-loading path changed')
    calls=defaultdict(lambda:defaultdict(int));cases=[]
    policy=list(train.dataset._transforms.policy['epoch'])
    mix_epochs=list(train.collate_fn.mixup_epochs)
    stop=plan['epochs']-plan['no_aug_epoch']
    epochs=sorted(set((0,policy[0]-1,policy[0],plan['flat_epoch']-1,plan['flat_epoch'],stop-1,stop,plan['epochs']-1)))
    scenarios=[(e,True,True) for e in epochs]+[(policy[0],False,False),(policy[0],True,False),(policy[0],False,True)]
    with trace_transforms(ops,calls):
        for number,(epoch,mosaic_draw,mix_draw) in enumerate(scenarios):
            random.seed(20261127+number);torch.manual_seed(20261127+number)
            train.set_epoch(epoch)
            before=calls['Mosaic']['load_samples_from_dataset']
            with branch_draws(mosaic_draw,mix_draw):
                items=[train.dataset[(number*p['batch']+i)%len(train.dataset)] for i in range(p['batch'])]
                original=[len(item[1]['labels']) for item in items]
                images,targets=train.collate_fn(items)
            output=validate(images,targets,size=p['imgsz'],normalized=True,expected_batch=p['batch'])
            mosaic_expected=mosaic_draw and policy[0]<=epoch<policy[1]
            mosaic_ran=calls['Mosaic']['load_samples_from_dataset']>before
            if mosaic_ran != mosaic_expected: raise ValueError('Mosaic policy boundary/branch mismatch')
            mixed=mix_draw and mix_epochs[0]<=epoch<mix_epochs[-1]
            for i,row in enumerate(output):
                expected_count=original[i]+original[(i-1)%len(original)] if mixed else original[i]
                if row['mixup']!=mixed or row['boxes']!=expected_count:
                    raise ValueError('MixUp actual target merge differs from the selected branch')
            cases.append({'epoch':epoch,'mosaic':mosaic_ran,'mixup':mixed,'samples':output})
        # A finite sequence of genuine RNG draws covers native crop/colour/flip
        # application. It never modifies p, sampler_options, or the training recipe.
        attempts=0
        for seed in range(20261200,20261216):
            if not uncovered(calls,names): break
            attempts+=1;random.seed(seed);torch.manual_seed(seed);train.set_epoch(policy[0])
            with branch_draws(False,False):
                items=[train.dataset[(seed+i)%len(train.dataset)] for i in range(p['batch'])]
                images,targets=train.collate_fn(items)
            validate(images,targets,size=p['imgsz'],normalized=True,expected_batch=p['batch'])
        missing=uncovered(calls,names)
        if missing: raise ValueError('Finite real-transform coverage did not cover: '+','.join(missing))
    # Read validation samples directly before constructing any worker iterator.
    items=[val.dataset[i] for i in range(val.batch_size)]
    images,targets=val.collate_fn(items)
    validation=validate(images,targets,size=p['imgsz'],normalized=False,expected_batch=val.batch_size)
    # All observer wrappers are now gone, so Windows spawn pickles real upstream
    # objects and the production initializer rather than local test closures.
    workers_train=worker_iteration(train,epoch=policy[0],size=p['imgsz'],normalized=True)
    workers_val=worker_iteration(val,epoch=0,size=p['imgsz'],normalized=False)
    if torch.cuda.is_initialized(): raise RuntimeError('CPU data acceptance initialized CUDA')
    report={'protocol':'r12-deim-real-data-acceptance-v1','profile':p,'torch':torch.__version__,'torchvision':torchvision.__version__,
        'data_manifest_sha256':digest(a.data_root/'manifest.json'),'effective_config_sha256':digest(a.output/'effective_config.yml'),
        'recipe_sha256':digest(ROOT/'mmd_r11_deim.json'),'script_sha256':digest(Path(__file__)),
        'adapter_sha256':digest(ROOT/'r12_deim_transforms.py'),'runtime_sha256':digest(ROOT/'r11_deim.py'),
        'transform_calls':{name:dict(row) for name,row in calls.items()},'policy':policy,'mixup_epochs':mix_epochs,
        'boundary_cases':cases,'native_coverage_extra_seed_attempts':attempts,'validation':validation,
        'multiprocess_train':workers_train,'multiprocess_val':workers_val,'CUDA_initialized':False,
        'probabilities_changed':False,'model_constructed':False,'passed':True}
    write_json(a.output/'report.json',report)
    print('R12_DEIM_DATA_ACCEPTED '+str(a.output/'report.json'),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',default='L-1024-b2')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets/Train2000')
    parser.add_argument('--data-root',type=Path,default=DATA_ROOT)
    parser.add_argument('--upstream',type=Path,default=UPSTREAM)
    parser.add_argument('--registry',type=Path,default=REGISTRY)
    a=parser.parse_args()
    # Diagnostic process and its spawned children see no GPU; training is unchanged.
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    run(a)


if __name__=='__main__':main()
