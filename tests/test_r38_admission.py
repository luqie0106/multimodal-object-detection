"""No model download: native-source components, real torch loader and tiny CPU state.

Set R38_SOURCE_ROOT to the already-present pinned DEIMv2 checkout. AST isolation
avoids importing unrelated unavailable COCO/model packages; algorithms are the
unaltered native class/function bodies, with logging/distributed identity stubs.
This is component admission, not full-X/real-data or pinned Windows admission.
"""
import ast
from collections import defaultdict, deque
from copy import deepcopy
from functools import partial, lru_cache
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import typing
import unittest
from unittest.mock import patch

import numpy as np
import PIL
from PIL import Image, ImageDraw
import torch
from torch import nn
import torchvision
from torchvision import tv_tensors
from torchvision.transforms import v2 as V
from torchvision.transforms.v2 import functional as VF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r38_data import SlotSampler, SlotDataset, SlotCollate, SlotLoader
from research.r37_scale.crop import corner_windows, crop_target
from r11_deim_runtime import capture_rng, restore_rng, cpu_state, assert_fp32, tracked_schedule, epoch_function
from r38_cpu import equal_state

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('R38_SOURCE_ROOT', ROOT / 'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035'))
torch.set_num_threads(2)


def components(relative, names, extra=None):
    path = SOURCE / relative
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('Pinned native component missing')
    for node in selected:
        node.decorator_list = []
    namespace = dict(__name__=__name__, torch=torch, nn=nn, math=math, random=random, deepcopy=deepcopy, partial=partial,
        T=V, VT=V, VF=VF, F=VF, torchvision=torchvision, PIL=PIL, Image=Image, ImageDraw=ImageDraw,
        os=os, defaultdict=defaultdict, deque=deque, Any=typing.Any, Dict=typing.Dict,
        List=typing.List, Optional=typing.Optional, Iterable=typing.Iterable,
        BoundingBoxes=tv_tensors.BoundingBoxes, Mask=tv_tensors.Mask, Video=tv_tensors.Video,
        _boxes_keys=['format', 'canvas_size'], convert_to_tv_tensor=lambda tensor, key, box_format='xyxy', spatial_size=None:
            tv_tensors.BoundingBoxes(tensor, format=box_format.upper(), canvas_size=spatial_size),
        dist_utils=SimpleNamespace(de_parallel=lambda x:x, reduce_dict=lambda x:x, is_main_process=lambda:True))
    namespace.update(extra or {})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    for name in names:
        if isinstance(namespace[name],type):globals()[name]=namespace[name]
    return namespace


@lru_cache(maxsize=1)
def native_components():
    transforms = components('engine/data/transforms/_transforms.py', ['ConvertPILImage', 'ConvertBoxes'],
                            {'Image': tv_tensors.Image})
    # Same public torchvision hook alias as R12; installed runtime is 0.28, not 0.22.
    for name in ('ConvertPILImage', 'ConvertBoxes'):
        cls = transforms[name]
        cls.transform = cls._transform
    prep = components('engine/data/dataset/coco_dataset.py', ['ConvertCocoPolysToMask'])['ConvertCocoPolysToMask']
    collator = components('engine/data/dataloader.py', ['BaseCollateFunction', 'generate_scales', 'BatchImageCollateFunction'])['BatchImageCollateFunction']
    compose = components('engine/data/transforms/container.py', ['Compose'])['Compose']
    return transforms, prep, collator, compose


# Spawned workers import this module and reconstruct the exact AST class bindings.
NATIVE_COMPONENTS = native_components()


class SyntheticNative:
    """Generated RGB/labels only; actual native COCO target preparation and conversions."""
    def __init__(self, size=32):
        self.size, self.epoch = size, 0
        ops, prep, _, compose = native_components()
        self.prepare = prep(False)
        self._transforms = compose([V.Resize([32, 32]), ops['ConvertPILImage'](),
            V.Normalize([.485,.456,.406],[.229,.224,.225]), ops['ConvertBoxes']('cxcywh', True)])

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def load_item(self, index):
        image = Image.new('RGB', (80, 48), (index % 256, 100, 200))
        boxes = [] if index % 4 == 0 else [dict(bbox=[2, 3, 19, 13], category_id=2, area=247, iscrowd=0),
            dict(bbox=[30, 10, 42, 30], category_id=4, area=1260, iscrowd=0)]
        image, target = self.prepare(image, dict(image_id=index+1, annotations=boxes))
        target['boxes'] = tv_tensors.BoundingBoxes(target['boxes'], format='XYXY', canvas_size=(48, 80))
        return image, target

    def __getitem__(self, index):
        image, target = self.load_item(index)
        image, target, _ = self._transforms(image, target, self)
        return image, target


def synthetic_loader(size=32, workers=0):
    native = SyntheticNative(size)
    _, _, cls, _ = native_components()
    collator = cls(base_size=32, base_size_repeat=None, mixup_prob=1., mixup_epochs=[4, 50],
        copyblend_prob=1., copyblend_epochs=[4, 92], area_threshold=1, num_objects=1)
    return SlotLoader(SlotDataset(native, deepcopy(native._transforms)), batch_size=2,
        sampler=SlotSampler(size), collate_fn=SlotCollate(collator), num_workers=workers,
        persistent_workers=False)


class Meter:
    def __init__(self, *args, **kwargs):
        self.values=[]
    @property
    def global_avg(self):
        return sum(self.values)/max(1,len(self.values))


class Logger:
    def __init__(self, **kwargs): self.meters={}
    def add_meter(self, key, meter): self.meters[key]=meter
    def log_every(self, loader, *args): return iter(loader)
    def update(self, **kwargs):
        for key,value in kwargs.items(): self.meters.setdefault(key,Meter()).values.append(float(value))
    def synchronize_between_processes(self): pass


class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.linear=nn.Linear(3,4); self.dropout=nn.Dropout(.15)
    def forward(self, images, targets=None):
        # Exercise all three saved host RNG streams, plus a real parameter gradient.
        noise = random.random()*.001 + float(np.random.rand())*.001
        boxes=self.linear(self.dropout(images.mean((2,3))))+noise
        return {'pred_boxes':boxes}


class Loss(nn.Module):
    def forward(self, output, targets, **kwargs):
        return {'loss_bbox':output['pred_boxes'].square().mean()}


class Admission(unittest.TestCase):
    def setUp(self):
        random.seed(0);np.random.seed(0);torch.manual_seed(0)

    def test_100_epoch_exact_slots_and_corners(self):
        sampler=SlotSampler(1400)
        totals=[0]*4
        before=random.getstate()
        for epoch in range(100):
            sampler.set_epoch(epoch); tokens=list(sampler)
            self.assertEqual(len({t[0] for t in tokens}),1400)
            crop=[t for t in tokens if t[1]>=0]
            self.assertEqual(len(crop),350)
            for start in range(0,1400,2):
                self.assertEqual(tokens[start][1]>=0,tokens[start+1][1]>=0)
            for _,corner,_ in crop:totals[corner]+=1
        self.assertEqual(totals,[8750]*4)
        self.assertEqual(before,random.getstate())
        self.assertEqual(sum(1 for i in range(700) if (i+1)%8==0 or i==699),88)

    def test_corner_clipping_empty_and_subpixel(self):
        image=Image.new('RGB',(80,48))
        boxes=torch.tensor([[0,0,20,20],[45,20,70,40],[50,0,55,10],[49.5,4,70,7]],dtype=torch.float32)
        target=dict(boxes=tv_tensors.BoundingBoxes(boxes,format='XYXY',canvas_size=(48,80)),
            labels=torch.arange(4),iscrowd=torch.zeros(4,dtype=torch.int64),area=torch.ones(4),orig_size=torch.tensor([80,48]))
        before=deepcopy(target)
        for window in corner_windows(image.size):
            _,out=crop_target(image,target,window)
            x,y,r,b=window; expected=[]; labels=[]
            for label,(x0,y0,x1,y1) in enumerate(boxes.tolist()):
                clipped=[max(0,min(r-x,x0-x)),max(0,min(b-y,y0-y)),max(0,min(r-x,x1-x)),max(0,min(b-y,y1-y))]
                if clipped[2]-clipped[0]>=1 and clipped[3]-clipped[1]>=1:expected.append(clipped);labels.append(label)
            self.assertTrue(torch.equal(out['boxes'],torch.tensor(expected).reshape(-1,4)))
            self.assertEqual(out['labels'].tolist(),labels)
        self.assertTrue(equal_state(target,before))
        empty={**target,'boxes':tv_tensors.BoundingBoxes(torch.empty(0,4),format='XYXY',canvas_size=(48,80)),
               'labels':torch.empty(0,dtype=torch.long),'iscrowd':torch.empty(0,dtype=torch.long),'area':torch.empty(0)}
        _,out=crop_target(image,empty,corner_windows(image.size)[3])
        self.assertEqual(out['boxes'].shape,(0,4))

    def test_real_loader_native_collator_stage_boundaries(self):
        loader=synthetic_loader()
        for epoch in (0,3,4,49,50,83,91,92,99):
            loader.set_epoch(epoch);crops=natives=0;blends=0
            for images,targets in loader:
                self.assertEqual(images.shape,(2,3,32,32))
                self.assertTrue(torch.isfinite(images).all())
                for target in targets:
                    if int(target['r38_corner'])>=0:
                        crops+=1;self.assertNotIn('mixup',target);self.assertEqual(target['image_id'].numel(),1)
                    else:
                        natives+=1;blends+=int('mixup' in target)
            self.assertEqual((natives,crops),(24,8))
            self.assertEqual(blends>0,4<=epoch<92)

    def test_native_collator_exact_pass_through(self):
        loader=synthetic_loader();loader.set_epoch(4)
        tokens=list(loader.sampler);items=[loader.dataset[t] for t in tokens[:2]]
        state=capture_rng();expected=loader.collate_fn.native(deepcopy(items))
        restore_rng(state);actual=loader.collate_fn(deepcopy(items))
        self.assertTrue(equal_state(actual,expected))

    def test_native_mixup_has_distinct_partner_and_no_singleton(self):
        loader=synthetic_loader();loader.set_epoch(4)
        items=[loader.dataset[(1,-1,4)],loader.dataset[(2,-1,4)]]
        self.assertNotEqual(int(items[0][1]['image_id']),int(items[1][1]['image_id']))
        for label,(_,target) in enumerate(items,1):target['labels'].fill_(label)
        images,targets=loader.collate_fn(deepcopy(items))
        for target in targets:
            self.assertEqual(set(target['labels'].tolist()),{1,2})
            self.assertEqual(len(target['mixup']),4)
        self.assertFalse(torch.equal(images[0],items[0][0]))
        with self.assertRaises(ValueError):loader.collate_fn([items[0]])

    def test_production_crop_compose_and_empty_normalization(self):
        from r38_data import crop_compose
        native=SyntheticNative()
        Compose=native_components()[3]
        with patch.dict(sys.modules,{'engine.data.transforms':SimpleNamespace(Compose=Compose)}):
            crop=crop_compose(native)
        self.assertEqual([type(op).__name__ for op in crop.transforms],['Resize','ConvertPILImage','Normalize','ConvertBoxes'])
        dataset=SlotDataset(native,crop);dataset.set_epoch(4)
        image,target=dataset[(0,3,4)]
        self.assertEqual(image.shape,(3,32,32))
        self.assertEqual(target['boxes'].shape,(0,4))
        self.assertEqual(target['orig_size'].tolist(),[50,30])
        image,target=dataset[(1,3,4)]
        self.assertTrue((target['boxes']>=0).all() and (target['boxes']<=1).all())
        # Resize/cxcywh map back to the clipped source pixels exactly.
        decoded=torchvision.ops.box_convert(target['boxes'],'cxcywh','xyxy')*torch.tensor([50,30,50,30])
        _,source=native.load_item(1)
        _,expected=crop_target(Image.new('RGB',(80,48)),source,corner_windows((80,48))[3])
        torch.testing.assert_close(decoded,expected['boxes'].as_subclass(torch.Tensor),atol=1e-5,rtol=0)

    def test_spawn_workers_receive_epoch_schedule(self):
        loader=synthetic_loader(workers=2)
        for epoch in (3,4):
            loader.set_epoch(epoch)
            corners=[]
            for images,targets in loader:
                self.assertEqual(images.shape,(2,3,32,32))
                self.assertEqual([int(t['r38_epoch']) for t in targets],[epoch,epoch])
                corners.extend(int(t['r38_corner']) for t in targets)
            self.assertEqual(sum(c>=0 for c in corners),8)

    def test_mixed_slots_and_stale_worker_rejected(self):
        loader=synthetic_loader();loader.set_epoch(4)
        with self.assertRaises(ValueError):loader.dataset[(0,0,3)]
        items=[loader.dataset[(0,-1,4)],loader.dataset[(1,0,4)]]
        with self.assertRaises(ValueError):loader.collate_fn(items)

    def test_native_compose_epoch_policy(self):
        _,_,_,Compose=native_components()
        calls=[]
        def op(name):
            return type(name,(nn.Module,),{'forward':lambda self,sample:(calls.append(name) or sample)})()
        names=['Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop','Resize']
        compose=Compose([op(n) for n in names],policy={'name':'stop_epoch','epoch':[4,50,92],
            'ops':['Mosaic','RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop']},mosaic_prob=1.)
        expected={3:['Resize'],4:['Mosaic','RandomPhotometricDistort','Resize'],49:['Mosaic','RandomPhotometricDistort','Resize'],
            50:['RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop','Resize'],91:['RandomPhotometricDistort','RandomZoomOut','RandomIoUCrop','Resize'],92:['Resize']}
        for epoch,order in expected.items():
            calls.clear();compose(None,{},SimpleNamespace(epoch=epoch));self.assertEqual(calls,order)

    def test_rng_optimizer_fp32_ema_scheduler_scaler_resume(self):
        if not hasattr(torch.amp,'GradScaler'):
            self.skipTest('CPU GradScaler requires the installed py311 torch, not legacy fusion torch')
        ema_cls=components('engine/optim/ema.py',['ModelEMA'])['ModelEMA']
        scheduler_cls=components('engine/optim/lr_scheduler.py',['flat_cosine_schedule','FlatCosineLRScheduler'])['FlatCosineLRScheduler']
        native=components('engine/solver/det_engine.py',['train_one_epoch'],
            dict(MetricLogger=Logger,SmoothedValue=Meter,ModelEMA=ema_cls,SummaryWriter=object,GradScaler=object,Warmup=object,sys=sys))
        epoch_fn,_=epoch_function(SimpleNamespace(**native))
        def fresh():
            model=Tiny();opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.000125)
            for group in opt.param_groups:group['initial_lr']=group['lr']
            scheduler=tracked_schedule(scheduler_cls)(opt,lr_gamma=1.,iter_per_epoch=12,total_epochs=100,warmup_iter=36,flat_epochs=50,no_aug_epochs=8)
            return model,opt,ema_cls(model,decay=.99995,warmups=2000),scheduler,torch.amp.GradScaler('cpu')
        def epoch(objects,index):
            model,opt,ema,scheduler,scaler=objects
            loader=synthetic_loader(24);loader.set_epoch(index)
            epoch_fn(True,scheduler,model,Loss(),loader,opt,torch.device('cpu'),index,max_norm=.1,
                ema=ema,scaler=scaler,accumulate=8,print_freq=100)
        def snapshot(objects):
            model,opt,ema,scheduler,scaler=objects
            return cpu_state(dict(model=model.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),
                lr_scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=capture_rng()))
        objects=fresh();epoch(objects,3);state=snapshot(objects)
        self.assertEqual(state['ema']['updates'],2) # 8 + 4 tail, not discarded/underweighted
        self.assertEqual(state['lr_scheduler']['last_iter'],47)
        with tempfile.TemporaryDirectory(dir=ROOT/'runs') as folder:
            path=Path(folder)/'r38-state.pth';torch.save(state,path);saved=torch.load(path,weights_only=False)
            self.assertTrue(equal_state(saved,state))
        epoch(objects,4);uninterrupted=snapshot(objects)
        fresh_objects=fresh();model,opt,ema,scheduler,scaler=fresh_objects
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);ema.load_state_dict(saved['ema'])
        scheduler.load_state_dict(saved['lr_scheduler']);scaler.load_state_dict(saved['scaler']);restore_rng(saved['rng'])
        epoch(fresh_objects,4);resumed=snapshot(fresh_objects)
        self.assertTrue(equal_state(resumed,uninterrupted))
        self.assertEqual(resumed['ema']['updates'],4)
        for key in ('model','optimizer','ema'):assert_fp32(resumed[key])
        self.assertFalse(torch.cuda.is_initialized())

    def test_r38_amp_overflow_skips_ema_and_restores_counters(self):
        from r38_runtime import epoch_function as corrected_epoch, new_counters, validate_counters
        ema_cls=components('engine/optim/ema.py',['ModelEMA'])['ModelEMA']
        scheduler_cls=components('engine/optim/lr_scheduler.py',['flat_cosine_schedule','FlatCosineLRScheduler'])['FlatCosineLRScheduler']
        native=components('engine/solver/det_engine.py',['train_one_epoch'],
            dict(MetricLogger=Logger,SmoothedValue=Meter,ModelEMA=ema_cls,SummaryWriter=object,GradScaler=object,Warmup=object,sys=sys))
        epoch_fn,source=corrected_epoch(SimpleNamespace(**native))
        self.assertIn('optimizer = lr_scheduler.step(cur_iters + i, optimizer)',source)
        def fresh():
            model=Tiny();optimizer=torch.optim.AdamW(model.parameters(),lr=.00025)
            for group in optimizer.param_groups:group['initial_lr']=group['lr']
            scheduler=tracked_schedule(scheduler_cls)(optimizer,lr_gamma=.1,iter_per_epoch=12,total_epochs=100,
                warmup_iter=36,flat_epochs=50,no_aug_epochs=8)
            return model,optimizer,ema_cls(model,decay=.99995,warmups=2000),scheduler,torch.amp.GradScaler('cpu'),new_counters()
        def run(objects,epoch):
            model,optimizer,ema,scheduler,scaler,counters=objects
            loader=synthetic_loader(24);loader.set_epoch(epoch)
            epoch_fn(True,scheduler,model,Loss(),loader,optimizer,torch.device('cpu'),epoch,
                max_norm=.1,ema=ema,scaler=scaler,accumulate=8,counters=counters)
            validate_counters(counters,ema.updates)
        def snapshot(objects):
            model,opt,ema,schedule,scaler,counters=objects
            return cpu_state(dict(model=model.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),
                schedule=schedule.state_dict(),scaler=scaler.state_dict(),counters=dict(counters),rng=capture_rng()))
        objects=fresh();injected=[False]
        def overflow_once(grad):
            if not injected[0]:injected[0]=True;return torch.full_like(grad,float('inf'))
            return grad
        hook=objects[0].linear.weight.register_hook(overflow_once)
        run(objects,0);hook.remove()
        saved=snapshot(objects)
        self.assertEqual(saved['counters'],dict(boundary_attempts=2,optimizer_updates=1,amp_skips=1,ema_updates=1))
        self.assertEqual(saved['schedule']['last_iter'],11)
        self.assertEqual(max(float(v['step']) for v in saved['optimizer']['state'].values()),1)
        self.assertEqual(saved['scaler']['scale'],32768.)
        run(objects,1);expected=snapshot(objects)
        restored=fresh();model,opt,ema,schedule,scaler,counters=restored
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);ema.load_state_dict(saved['ema'])
        schedule.load_state_dict(saved['schedule']);scaler.load_state_dict(saved['scaler']);counters.update(saved['counters']);restore_rng(saved['rng'])
        run(restored,1);actual=snapshot(restored)
        self.assertTrue(equal_state(actual,expected))
        self.assertEqual(actual['counters'],dict(boundary_attempts=4,optimizer_updates=3,amp_skips=1,ema_updates=3))
        self.assertEqual(actual['schedule']['last_iter'],23)
        for key in ('model','optimizer','ema'):assert_fp32(actual[key])

    def test_production_recipe_and_launcher_contract(self):
        spec=json.loads((ROOT/'mmd_r38_c3.json').read_text())
        self.assertEqual((spec['batch_size'],spec['accumulate'],spec['checkpoint_epoch']),(2,8,100))
        script=(ROOT/'run_mmd_r38_windows.ps1').read_text()
        self.assertIn('if(!$GpuAuthorized -or !$R34EntireProductionCompleted -or $Attempt)',script)
        self.assertIn("$steps=@('smoke','epoch1','epoch2','fit','export','score')",script)
        self.assertIn('Local\\MMD-R5A-GPU',script)
        self.assertIn('-StdoutPath "$sd/stdout.log" -StderrPath "$sd/stderr.log"',script)
        self.assertNotIn('r34_x_full.py',script)


if __name__=='__main__':
    (ROOT/'runs').mkdir(exist_ok=True)
    unittest.main()
