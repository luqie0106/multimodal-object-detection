"""Exercise the exact patched upstream epoch on real torch2.1 CPU, including tail accumulation."""
import argparse
import ast
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Iterable
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r39_model_cpu import selective_modules


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(2)
    selective_modules(a.src)
    from engine.misc.logger import MetricLogger, SmoothedValue
    from engine.misc import dist_utils
    from engine.optim.ema import ModelEMA
    from r39_runtime import epoch_function, schedule_class, capture_rng, cpu_state, restore
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from r39_c4 import write_json
    original = a.src/'engine/solver/det_engine.py'
    fn = next(n for n in ast.parse(original.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'train_one_epoch')
    upstream = types.ModuleType('r39_test_epoch')
    # Annotations use postponed evaluation; implementation and real logger unchanged.
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
    ast.fix_missing_locations(code)
    upstream.__dict__.update(torch=torch, math=math, sys=sys, MetricLogger=MetricLogger,
                             SmoothedValue=SmoothedValue, dist_utils=dist_utils, Iterable=Iterable)
    exec(compile(code, str(original), 'exec'), upstream.__dict__)
    epoch, text = epoch_function(upstream)
    assert 'torch.amp.GradScaler' not in text and 'torch.cuda.amp.autocast(dtype=torch.float16' in text

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.))
        def forward(self, images, targets=None):
            value = self.weight*images
            return {'pred_boxes': value, 'value': value}

    class Loss(torch.nn.Module):
        def forward(self, output, targets, **kwargs):
            return {'loss_mal': ((output['value']-targets[0]['expected'])**2).mean()}

    class Schedule:
        def __init__(self):
            self.calls = []
        def step(self, index, optimizer):
            self.calls.append(index)
            return optimizer

    report = {'torch': torch.__version__, 'runs': [], 'gpu_amp': 'not tested; disabled real CUDA GradScaler on CPU'}
    for use_scaler in (False, True):
        model = Model()
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        ema = ModelEMA(model, decay=.9999, warmups=0)
        scheduler = Schedule()
        batches = [(torch.tensor([float(i)]), [{'expected': torch.tensor([0.])}]) for i in range(1,6)]
        scaler = torch.cuda.amp.GradScaler(enabled=False) if use_scaler else None
        result = epoch(True, scheduler, model, Loss(), batches, opt, torch.device('cpu'), 0,
                       max_norm=0, ema=ema, scaler=scaler, accumulate=2, print_freq=100)
        # Three updates: two averages over2 microbatches; final remainder average over1.
        expected = 1. * (1-.01*2*((1+4)/2)) * (1-.01*2*((9+16)/2)) * (1-.01*2*25)
        assert abs(float(model.weight)-expected) < 1e-7
        assert ema.updates == 3 and scheduler.calls == [0,1,2,3,4]
        report['runs'].append({'disabled_scaler_branch':use_scaler,'weight':float(model.weight),
                               'expected':expected,'ema_updates':ema.updates,'scheduler_calls':scheduler.calls,
                               'metrics':result})
    # Real scalar model/AdamW/EMA exercises the whole1400image b1a16 clock,
    # including the final8image accumulation group, then full-state resume.
    groups = []
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=.000125, weight_decay=0)
    torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[500])
    schedule = schedule_class(FlatCosineLRScheduler)(opt, lr_gamma=1, iter_per_epoch=1400,
        total_epochs=100, warmup_iter=4200, flat_epochs=50, no_aug_epochs=12)
    ema = ModelEMA(model, decay=.9999, warmups=0)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    hook = opt.register_step_pre_hook(lambda optimizer,args,kwargs: groups.append(
        {'lr':optimizer.param_groups[0]['lr'],'gradient':float(model.weight.grad)}))
    batches = [(torch.ones(1), [{'expected':torch.tensor([0.])}]) for _ in range(1400)]
    epoch(True, schedule, model, Loss(), batches, opt, torch.device('cpu'), 0,
          max_norm=0, ema=ema, scaler=None, accumulate=16, print_freq=1400)
    hook.remove()
    assert len(groups) == 88 and ema.updates == 88 and schedule.last_iter == 1399
    assert abs(groups[0]['lr']-.000125*(16/4200)**2) < 1e-20
    # Constant loss derivative per sample means final8 gradient is not halved.
    assert groups[-1]['gradient'] > 1.9
    state = {k:cpu_state(v.state_dict()) for k,v in {'model':model,'optimizer':opt,'ema':ema,
                'lr_scheduler':schedule,'scaler':scaler}.items()}
    state['rng'] = capture_rng()
    new = Model(); newopt = torch.optim.AdamW(new.parameters(),lr=.000125,weight_decay=0)
    torch.optim.lr_scheduler.MultiStepLR(newopt,milestones=[500])
    newsched = schedule_class(FlatCosineLRScheduler)(newopt,lr_gamma=1,iter_per_epoch=1400,total_epochs=100,
        warmup_iter=4200,flat_epochs=50,no_aug_epochs=12)
    objects = {'model':new,'optimizer':newopt,'ema':ModelEMA(new,decay=.9999,warmups=0),
               'lr_scheduler':newsched,'scaler':torch.cuda.amp.GradScaler(enabled=False)}
    restore(objects,state)
    assert torch.equal(new.weight,model.weight) and objects['ema'].updates == 88
    assert torch.equal(newopt.state_dict()['state'][0]['exp_avg'], opt.state_dict()['state'][0]['exp_avg'])
    newsched.step(1415,newopt)
    assert abs(newopt.param_groups[0]['lr']-.000125*(1416/4200)**2) < 1e-20
    zero = schedule_class(FlatCosineLRScheduler)(newopt,lr_gamma=1,iter_per_epoch=1400,total_epochs=100,
        warmup_iter=0,flat_epochs=50,no_aug_epochs=12)
    zero.step(0,newopt)
    assert newopt.param_groups[0]['lr'] == .000125
    report['clock'] = {'boundaries':88,'tail_images':8,'first_actual_update_lr':groups[0]['lr'],
        'tail_mean_gradient':groups[-1]['gradient'],'last_iter':1399,'zero_warmup_first_lr':newopt.param_groups[0]['lr'],
        'fresh_optimizer_ema_scheduler_restore':True}

    # Deterministic overflow simulation tests control flow only, not real CUDA AMP.
    class SkipOnce:
        def __init__(self): self.scale_value,self.calls = 8.,0
        def scale(self,loss): return loss
        def get_scale(self): return self.scale_value
        def step(self,optimizer):
            self.calls += 1
            if self.calls > 1: optimizer.step()
        def update(self):
            if self.calls == 1: self.scale_value /= 2
    net = Model(); optimizer = torch.optim.AdamW(net.parameters(),lr=.001)
    averaged = ModelEMA(net,decay=.9999,warmups=0)
    fake = SkipOnce()
    epoch(True,Schedule(),net,Loss(),batches[:32],optimizer,torch.device('cpu'),0,
          max_norm=0,ema=averaged,scaler=fake,accumulate=16,print_freq=100)
    assert fake.calls == 2 and averaged.updates == 1 and float(optimizer.state[net.weight]['step']) == 1
    report['overflow_simulation'] = {'attempted_boundaries':2,'actual_optimizer_steps':1,'ema_updates':1,
                                     'real_cuda_amp':'pending, scaler fixture only'}
    report['cuda_initialized'] = torch.cuda.is_initialized()
    assert not report['cuda_initialized']
    report['passed'] = True
    write_json(a.output, report)


if __name__ == '__main__':
    main()
