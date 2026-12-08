import ast
import importlib.util
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace, ModuleType
import typing
import unittest

import torch
from e05_competition_eval import Box
from r11_deim import coco_document, recipe, transfer
from r11_deim_runtime import assert_fp32, cpu_state, epoch_function, tracked_schedule


class DeimTests(unittest.TestCase):
    def test_profile_prefers_large_and_effective_batch_is_two(self):
        plan, p = recipe('L-1024-b2')
        self.assertEqual(plan['smoke_profiles'][0]['scale'], 'L')
        self.assertEqual(p['imgsz'], 1024)
        for profile in plan['smoke_profiles']:
            self.assertEqual(profile['batch'] * profile['accumulate'], 2)

    def test_coco_conversion_preserves_geometry_and_zero_based_class(self):
        doc = coco_document([(7, Path('nonsquare.jpg'), 800, 400)],
                            lambda _: [Box(11, (.5, .5, .2, .4))])
        self.assertEqual(doc['annotations'][0]['bbox'], [320., 120., 160., 160.])
        self.assertEqual(doc['annotations'][0]['category_id'], 11)
        self.assertEqual(doc['categories'][11]['name'], 'tricycle')

    def test_precision_rejects_r7_failure_but_accepts_valid_anchor_sentinels(self):
        state = {'decoder.anchors': torch.tensor([[[.5, .5, .2, .2], [float('inf')]*4]]),
                 'decoder.valid_mask': torch.tensor([[[True], [False]]]),
                 'bn.running_var': torch.ones(2)}
        assert_fp32(state, 'model')
        bad = dict(state, **{'bn.running_var': torch.tensor([float('inf')])})
        with self.assertRaises(ValueError): assert_fp32(bad, 'model')
        bad = dict(state, **{'bn.running_var': torch.ones(2).half()})
        with self.assertRaises(ValueError): assert_fp32(bad, 'model')
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'state.pth'
            torch.save(cpu_state(state), p)
            loaded = torch.load(p, map_location='cpu')
            assert_fp32(loaded, 'model')

    def test_scheduler_restores_position_and_rejects_changed_schedule(self):
        class Base:
            def __init__(self, optimizer, **spec):
                self.base_lrs = [g['lr'] for g in optimizer.param_groups]
                self.min_lrs = [v*.5 for v in self.base_lrs]
            def step(self, current_iter, optimizer): return optimizer
        opt = SimpleNamespace(param_groups=[{'lr': .001}])
        Schedule = tracked_schedule(Base)
        a = Schedule(opt, total_epochs=100); a.step(1399, opt)
        b = Schedule(opt, total_epochs=100); b.load_state_dict(a.state_dict())
        self.assertEqual(b.last_iter, 1399)
        with self.assertRaises(ValueError):
            Schedule(opt, total_epochs=2).load_state_dict(a.state_dict())

    def test_pinned_epoch_accumulates_optimizer_scaler_and_ema(self):
        # Execute the real pinned epoch body with a CPU toy model, not a new trainer.
        path = Path('runs/val/mmd-r11-source-audit/deim/engine/solver/det_engine.py')
        if not path.is_file():
            path = Path('external/DEIM/engine/solver/det_engine.py')
        self.assertTrue(path.is_file(), 'Pinned source snapshot is required for this integration test')
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train_one_epoch')
        class Logger:
            def __init__(self, **kw): self.meters = {}
            def add_meter(self, *args): pass
            def log_every(self, data, *args): return iter(data)
            def update(self, **kw):
                self.meters.update({k: SimpleNamespace(global_avg=float(v)) for k, v in kw.items()})
            def synchronize_between_processes(self): pass
        module = ModuleType('deim_epoch_fixture')
        module.__dict__.update(torch=torch, Iterable=typing.Iterable, math=math, sys=sys,
            MetricLogger=Logger, SmoothedValue=lambda **kw: None,
            dist_utils=SimpleNamespace(reduce_dict=lambda d: d))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path.resolve()), 'exec'), module.__dict__)
        fn, _ = epoch_function(module)
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.w = torch.nn.Parameter(torch.ones(1))
            def forward(self, samples, targets=None): return {'pred_boxes': samples*self.w}
        model = Model(); optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        class Scaler:
            def __init__(self): self.steps = self.updates = 0
            def scale(self, loss): return loss
            def unscale_(self, opt): pass
            def step(self, opt): self.steps += 1; opt.step()
            def update(self): self.updates += 1
        class EMA:
            def __init__(self): self.updates = 0
            def update(self, model): self.updates += 1
        scaler, ema = Scaler(), EMA()
        loader = [(torch.ones(1), [{}]) for _ in range(4)]
        criterion = lambda out, target, **kw: {'loss_bbox': out['pred_boxes'].square().mean()}
        criterion.train = lambda: None
        scheduler = SimpleNamespace(step=lambda i, opt: opt)
        fn(True, scheduler, model, criterion, loader, optimizer, torch.device('cpu'), 0,
           scaler=scaler, ema=ema, accumulate=2, max_norm=.1)
        self.assertEqual((scaler.steps, scaler.updates, ema.updates), (2, 2, 2))
        self.assertEqual(int(optimizer.state[model.w]['step']), 2)


if __name__ == '__main__': unittest.main()
