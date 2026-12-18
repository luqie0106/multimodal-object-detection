"""Reproduce the production import ordering without CUDA or any update."""
import importlib.util,os
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import nd_stage1_trainer as t
import quality as q
from engine.edgecrafter import decoder as ops
assert Path(ops.__file__).resolve()==(t.UP/'engine/edgecrafter/decoder.py').resolve()
assert Path(importlib.util.find_spec('train').origin).resolve()==(t.UP/'train.py').resolve()
cfg=q.cfg()
for item in ('val_dataloader','evaluator'):cfg.yaml_cfg.pop(item,None)
assert Path(cfg.yaml_cfg['train_dataloader']['dataset']['ann_file'])==t.A
native=cfg.train_dataloader
assert native.batch_size==2 and len(native)==350 and len(native.dataset)==700
assert set(native.dataset.ids)=={i['id'] for i in t.read(t.A)['images']}
from detail import Distill
assert Distill.__module__=='detail'
assert Distill.__init__.__globals__['JOB']==t.JOB
import reuse_test
