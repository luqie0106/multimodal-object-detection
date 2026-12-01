"""CUDA-AMP diagnostic of a trained RGB+IR D-FINE checkpoint on REAL training batches (never holdout): gradient norms of every fusion part,
per-scale offset distribution in input pixels, gate and validity statistics, non-finite counts. One optimizer-free forward/backward per batch."""
import argparse, json, sys
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument("--dfine-src", type=Path, required=True); p.add_argument("--config", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--batches", type=int, default=6); p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
sys.path[:0] = [str(a.dfine_src), str(Path(__file__).resolve().parent)]
import dfine_rgbir_model  # noqa: F401
from src.core import YAMLConfig
from src.misc import dist_utils

cfg = YAMLConfig(str(a.config), resume=None, tuning=None)
model = cfg.model.cuda().train()
state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
model.load_state_dict(state["ema"]["module"] if "ema" in state else state["model"])  # the EMA weights are what the candidates are exported from
crit = cfg.criterion.cuda()
loader = cfg.train_dataloader
loader.set_epoch(5)
offs, gates = {}, {}
def hook(i, fz):
    def f(m, inp, out):
        offs.setdefault(i, []).append((torch.tanh(out.float()) * fz.limit * [8, 16, 32][i]).detach().flatten().cpu())
    def g(m, inp, out):
        gates.setdefault(i, []).append(torch.sigmoid(out.float()).detach().flatten().cpu())
    return f, g
for i, fz in enumerate(model.fusion.fuse):
    f, g = hook(i, fz); fz.offset.register_forward_hook(f); fz.gate.register_forward_hook(g)
res = {"grad": [], "nonfinite_loss": 0}
SCALE = 1024.0  # fixed loss scale, divided back out below (a GradScaler cannot unscale twice without a step)
for k, (x, t) in enumerate(loader):
    if k == a.batches: break
    x = x.cuda(); t = [{kk: (v.cuda() if torch.is_tensor(v) else v) for kk, v in d.items()} for d in t]
    model.zero_grad()
    with torch.autocast("cuda"):
        out = model(x, t)
    loss = sum(crit(out, t, epoch=5, step=k, global_step=k, epoch_step=100).values())
    res["nonfinite_loss"] += int(not torch.isfinite(loss))
    (loss * SCALE).backward()
    g = {}
    for i, fz in enumerate(model.fusion.fuse):
        for nm in ("proj", "offset", "weight", "gate"):
            g[f"s{i}.{nm}"] = float(sum((q.grad / SCALE).norm() ** 2 for q in getattr(fz, nm).parameters() if q.grad is not None) ** .5)
    g["ir_encoder"] = float(sum((q.grad / SCALE).norm() ** 2 for q in model.fusion.ir.parameters() if q.grad is not None) ** .5)
    g["nonfinite_grads"] = int(sum((not torch.isfinite(q.grad).all()) for q in model.fusion.parameters() if q.grad is not None))
    res["grad"].append(g)
res["offset_px"] = {f"s{i}": {"abs_mean": float(torch.cat(v).abs().mean()), "abs_p95": float(torch.cat(v).abs().quantile(.95)), "abs_max": float(torch.cat(v).abs().max()),
                              "bound": cfg.yaml_cfg["DFINERGBIR"]["max_shift_px"]} for i, v in offs.items()}
res["gate"] = {f"s{i}": {"mean": float(torch.cat(v).mean()), "p05": float(torch.cat(v).quantile(.05)), "p95": float(torch.cat(v).quantile(.95))} for i, v in gates.items()}
res["fusion_weights"] = {f"s{i}": {"proj_abs_mean": float(fz.proj.weight.abs().mean()), "offset_bias": [round(float(b), 3) for b in fz.offset.bias.flatten().cpu()]} for i, fz in enumerate(model.fusion.fuse)}
a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "grad"}, indent=0)[:1500]); print("grad_batch0", json.dumps(res["grad"][0])); print("grad_last", json.dumps(res["grad"][-1]))
