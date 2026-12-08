"""Pinned official DEIM hooks exercised through the real torchvision 0.22 forward."""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import typing
import unittest
from unittest.mock import patch

import torch
import torchvision
from torchvision import tv_tensors
import torchvision.transforms.v2 as T
from torchvision.transforms.v2 import functional as F
from PIL import Image

import r12_deim_transforms as bridge

SOURCE=Path('runs/val/mmd-r11-source-audit/deim/engine/data/transforms/_transforms.py')
if not SOURCE.is_file(): SOURCE=Path('external/DEIM/engine/data/transforms/_transforms.py')


def fixture():
    # On target Windows use installed 0.22.1 itself. On the Mac execute its
    # unchanged official Transform source with real local tensor/PIL operations.
    if torchvision.__version__.split('+')[0]=='0.22.1': Base=T.Transform
    else:
        path=Path('runs/val/mmd-r12-tv0221/_transform.py')
        spec=importlib.util.spec_from_file_location('torchvision.transforms.v2._r12_0221_contract',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        Base=module.Transform
    mod=ModuleType('r12_deim_transform_fixture')
    mod.__dict__.update(torch=torch,torchvision=torchvision,T=SimpleNamespace(Transform=Base,Pad=T.Pad,RandomIoUCrop=T.RandomIoUCrop),
        F=F,PIL=__import__('PIL'),Any=typing.Any,List=typing.List,Dict=typing.Dict,Optional=typing.Optional,
        Image=tv_tensors.Image,Video=tv_tensors.Video,Mask=tv_tensors.Mask,BoundingBoxes=tv_tensors.BoundingBoxes,
        _boxes_keys=['format','canvas_size'],register=lambda **kw:lambda cls:cls,
        convert_to_tv_tensor=lambda t,key,box_format='xyxy',spatial_size=None:tv_tensors.BoundingBoxes(t,format=box_format,canvas_size=spatial_size))
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.ClassDef)],type_ignores=[]),str(SOURCE),'exec'),mod.__dict__)
    return mod


class TransformTests(unittest.TestCase):
    def test_real_0221_forward_reproduces_both_missing_hooks_then_preserves_geometry(self):
        mod=fixture();image=Image.new('RGB',(80,40),(128,64,32))
        boxes=tv_tensors.BoundingBoxes([[8.,4.,40.,20.]],format='XYXY',canvas_size=(40,80))
        for op,inpt in ((mod.ConvertPILImage(),image),(mod.ConvertBoxes(fmt='cxcywh',normalize=True),boxes)):
            with self.assertRaises(NotImplementedError):op(inpt)
        before=T.Transform.transform if hasattr(T.Transform,'transform') else T.Transform._transform
        bridge.adapt(mod);bridge.adapt(mod)
        tensor,target=mod.ConvertPILImage()(image,{'boxes':boxes,'labels':torch.tensor([11])})
        self.assertEqual(tuple(tensor.shape),(3,40,80));self.assertEqual(tensor.dtype,torch.float32)
        self.assertAlmostEqual(float(tensor[0,0,0]),128/255)
        _,converted=mod.ConvertBoxes(fmt='cxcywh',normalize=True)(tensor,target)
        torch.testing.assert_close(converted['boxes'],torch.tensor([[.3,.3,.4,.4]]))
        self.assertEqual(converted['labels'].tolist(),[11])
        self.assertIs(before,T.Transform.transform if hasattr(T.Transform,'transform') else T.Transform._transform)

    def test_pad_parameter_formula_and_worker_initializer(self):
        mod=fixture();bridge.adapt(mod)
        get_size=getattr(F,'get_size',getattr(F,'get_spatial_size',None))
        with patch.object(F,'get_size',get_size,create=True):
            op=mod.PadToSize((120,100))
            self.assertEqual(op.make_params([Image.new('RGB',(80,40))]),{'padding':[0,0,40,60]})
            op._fill={'others':0}
            self.assertEqual(op.transform(Image.new('RGB',(80,40)),{'padding':[0,0,40,60]}).size,(120,100))
        with patch.object(bridge,'install',return_value=[]) as install:
            bridge.initialize_worker(0)
        install.assert_called_once_with()
        cfg=SimpleNamespace(train_dataloader=SimpleNamespace(worker_init_fn=None),val_dataloader=SimpleNamespace(worker_init_fn=None))
        bridge.configure_workers(cfg)
        self.assertIs(cfg.train_dataloader.worker_init_fn,bridge.initialize_worker)
        self.assertIs(cfg.val_dataloader.worker_init_fn,bridge.initialize_worker)

    def test_unexpected_hook_or_worker_initializer_fails(self):
        mod=fixture();mod.ConvertBoxes.transform=lambda self,x,p:x
        with self.assertRaisesRegex(ValueError,'Unexpected DEIM transform override'):bridge.adapt(mod)
        cfg=SimpleNamespace(train_dataloader=SimpleNamespace(worker_init_fn=lambda _:None))
        with self.assertRaisesRegex(ValueError,'Unexpected existing'):bridge.configure_workers(cfg)


if __name__=='__main__':unittest.main()
