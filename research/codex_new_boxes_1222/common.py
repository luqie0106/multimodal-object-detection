"""Shared TX-only data, blind candidate publication and full CPU checkpoints."""
import gzip
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = Path(__file__).resolve().parents[1]
OUT = D/'out'
ROOT = Path.home()/'projects/mmd'
FST = ROOT/'runs/research/dot62-sensor-fst-20261221a'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and Path.cwd() == ROOT
torch.set_num_threads(1)
sys.path[:0] = [str(FST), str(ROOT)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(FST/'points.py') == '11801eb2ad945e17ece3c05e4e1da3c3b77ed3cf914e26fdb300313c07b8635e'
assert sha(FST/'source-seal.json') == '7f4ba439efcf2bba3b058f3fad35bf7cedb0eb2ffb9b20b1d80e51e08199c43a'
from points import train, val, labels
import e05_competition_eval as E
from r9_cpu.d2_rt_duplicates_lib import nms

files = train + val
seal = json.loads((FST/'source-seal.json').read_bytes())
index = {p.stem: i for i, p in enumerate(files)}
seen = set()


def tokens(lo):
    p = FST/'cache'/f'patch-{lo}.npz'
    if lo not in seen:
        assert sha(p) == seal['cache_files'][p.name]
        seen.add(lo)
    with np.load(p, allow_pickle=False) as data:
        assert data['stems'].tolist() == [a.stem for a in files[lo:lo+20]]
        return torch.from_numpy(data['x']).float()


def write(path, obj):
    body = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
    if path.suffix == '.gz':
        body = gzip.compress(body, compresslevel=1, mtime=0)
    with path.open('xb') as f:
        f.write(body)
    return sha(path)


def resources(start):
    return dict(elapsed_s=time.monotonic()-start, cpu_s=time.process_time(),
                rss_kib=resource.getrusage(0).ru_maxrss, cuda=torch.cuda.is_initialized())


def advance(models, opt, losses, step, total, rate):
    lr = rate * min((step+1)/35, 1.) * (.55+.45*math.cos(math.pi*step/total))
    opt.param_groups[0]['lr'] = lr
    opt.zero_grad(set_to_none=True)
    z = torch.stack(losses)
    assert z.dtype == torch.float32 and torch.isfinite(z).all()
    z.sum().backward()
    norm = [float(nn.utils.clip_grad_norm_(m.parameters(), 5, error_if_nonfinite=True))
            for m in models.values()]
    check = step in (0, total, total//12, total//5)
    if check:
        before = [[p.detach().clone() for p in m.parameters()] for m in models.values()]
    opt.step()
    if check:
        diff = [max((p.detach()-q).abs().max().item() for p, q in zip(m.parameters(), prev))
                for m, prev in zip(models.values(), before)]
        assert min(diff)>0 and min(norm)>0
        print('effective', step+1, lr, z.detach().tolist(), norm, diff)
    return [*z.detach().tolist(), *norm, lr]


def checkpoint(folder, model, opt, epoch, steps, inputs, history):
    # All sampler shuffles use local, epoch-derived seeds. No EMA or AMP.
    path = folder/f'epoch-{epoch}.pt'
    tmp = path.with_suffix('.pending')
    assert not path.exists()
    torch.save(dict(epoch=epoch, steps=steps, model=model.state_dict(),
                    optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(),
                    inputs=inputs, history=history, seed=46, ema=None), tmp)
    tmp.rename(path)
    return sha(path)


def restore(path, model, opt, inputs):
    z = torch.load(path, weights_only=True, map_location='cpu')
    assert inputs == z['inputs'] and z['seed'] == 46
    model.load_state_dict(z['model'], strict=True)
    opt.load_state_dict(z['optimizer'])
    torch.set_rng_state(z['torch_rng'])
    assert len(opt.state)==len(list(model.parameters()))
    assert all(int(v['step'])==z['steps'] and all(torch.isfinite(t).all() for t in v.values())
               for v in opt.state.values())
    assert all(torch.isfinite(t).all() for t in model.parameters())
    print('restored', path.name, z['steps'], len(opt.state), os.getpid())
    return z


def publish(folder, banks, checkpoint_file, start):
    receipt = {}
    for k, bank in banks.items():
        assert set(bank)=={p.stem for p in val}
        assert all(len(rows)<=300 and all(E.valid_box(E.Box(int(c),tuple(b[:4]),b[4]))
                   and 0<=c<12 and b[4]>=.001 for c,*b in rows) for rows in bank.values())
        path = folder/f'{k}.json.gz'
        receipt[k] = dict(sha256=write(path, bank), rows=sum(map(len,bank.values())))
    write(folder/'sealed.json', dict(arms=receipt, images=len(val), checkpoint=sha(checkpoint_file),
          labels_read=False, resources=resources(start)))
    print('sealed', receipt, resources(start))
