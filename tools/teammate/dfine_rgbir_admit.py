"""CPU lifecycle admission for DFINERGBIR on the real D-FINE-L (no CUDA, no GPU time, one real RGB+IR training sample, 640 input).

Checks, each printed and written to --out as json:
  1 pretrained inheritance: which keys of the COCO checkpoint do NOT load into the 12-class model (must be class heads only)
  2 zero-init equivalence: fused model output == RGB-only model output (pretrained weights, eval mode)
  3 real loss: criterion(outputs, targets) on one real Train2000 sample (train mode, denoising on), finite
  4 gradient path after real backward AND after optimizer steps (scientific notation, nothing rounded to zero)
  5 AdamW updates on all trainable params: loss over steps, IR/offset/gate/proj weight change
  6 IR is actually used: output difference between real IR and zeroed IR after the steps
  7 checkpoint round trip: save state_dict, rebuild, strict load, identical eval outputs
Not covered (needs the data pipeline or a GPU): same-geometry augmentation of the two modalities, memory, speed, detection quality.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dfine-src", type=Path, required=True)
p.add_argument("--config", required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--dataset", type=Path, default=Path("D:/mmd-data"))
p.add_argument("--train-list", type=Path, default=Path(".e02-split/multimodal_train_70.txt"))
p.add_argument("--size", type=int, default=640)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
sys.path[:0] = [str(a.dfine_src), str(Path(__file__).resolve().parent)]
from dfine_rgbir import DFINERGBIR  # noqa: E402
from src.core import YAMLConfig  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
res = {}


def build():
    return YAMLConfig(a.config, num_classes=12, HGNetv2={"pretrained": False})


# 1 pretrained inheritance
cfg = build()
base = cfg.model
ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
cur = base.state_dict()
shape_mismatch = sorted(k for k, v in state.items() if k in cur and cur[k].shape != v.shape)
not_in_model = sorted(k for k in state if k not in cur)
not_in_ckpt = sorted(k for k in cur if k not in state)
base.load_state_dict({k: v for k, v in state.items() if k in cur and k not in shape_mismatch}, strict=False)
res["inheritance"] = {"ckpt_keys": len(state), "model_keys": len(cur), "shape_mismatch": shape_mismatch, "ckpt_only": not_in_model[:10],
                      "n_ckpt_only": len(not_in_model), "model_only": not_in_ckpt[:10], "n_model_only": len(not_in_ckpt)}
print("1 inheritance:", json.dumps({k: (v if not isinstance(v, list) else v[:6]) for k, v in res["inheritance"].items()}))

# one real sample: first train stem with 2-6 boxes and both modalities
stems = [Path(x.strip().replace("\\", "/")).stem for x in a.train_list.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
for s in stems:
    lab = a.dataset / "labels" / f"{s}.txt"
    rows = [l.split() for l in lab.read_text(encoding="utf-8").splitlines() if l.strip()]
    vis = next((a.dataset / "visible" / f"{s}{e}" for e in (".jpg", ".png") if (a.dataset / "visible" / f"{s}{e}").exists()), None)
    ir = a.dataset / "infrared" / (vis.name if vis else "")
    if vis and ir.exists() and 2 <= len(rows) <= 6:
        break
img = lambda path: torch.from_numpy(__import__("numpy").asarray(Image.open(path).convert("RGB").resize((a.size, a.size)), dtype="float32").copy() / 255).permute(2, 0, 1)
x = torch.cat([img(vis), img(ir)], 0)[None]
targets = [{"labels": torch.tensor([int(r[0]) for r in rows]), "boxes": torch.tensor([[float(v) for v in r[1:5]] for r in rows])}]
res["sample"] = {"stem": s, "n_gt": len(rows), "x_shape": list(x.shape)}
print("sample:", res["sample"])

# 2 zero-init equivalence (pretrained, eval)
m = DFINERGBIR(base, max_shift_px=(32, 32, 32))
base.eval(); m.eval()
with torch.no_grad():
    ob, of = base(x[:, :3]), m(x)
res["init_equivalence_max_abs_diff"] = max((ob[k] - of[k]).abs().max().item() for k in ("pred_logits", "pred_boxes"))
print("2 init equivalence max|diff|:", res["init_equivalence_max_abs_diff"])

# 3-5 real loss, gradients, optimizer steps
crit = cfg.criterion
fusion_params = dict(m.fusion.named_parameters())
opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=1e-4)
m.train()
steps = []
watch = {"proj": m.fusion.fuse[0].proj.weight, "ir_stem": m.fusion.ir.stem[0][0].weight, "offset": m.fusion.fuse[0].offset.weight,
         "weight": m.fusion.fuse[0].weight.weight, "gate": m.fusion.fuse[0].gate.weight}
before = {k: v.detach().clone() for k, v in watch.items()}
for i in range(a.steps):
    out = m(x, [dict(t) for t in targets])
    ld = crit(out, [dict(t) for t in targets], epoch=0, step=i, global_step=i, epoch_step=100)
    loss = sum(ld.values())
    opt.zero_grad()
    loss.backward()
    rec = {"loss": float(loss), "finite": bool(torch.isfinite(loss)),
           "grad_abs_sum": {k: float(v.grad.abs().sum()) if v.grad is not None else None for k, v in watch.items()},
           "backbone_params_with_grad": int(sum(bool(q.grad is not None and q.grad.abs().sum() > 0) for q in base.backbone.parameters())),
           "backbone_params_trainable": int(sum(q.requires_grad for q in base.backbone.parameters()))}
    opt.step()
    steps.append(rec)
    print(f"step {i}: loss {rec['loss']:.4f} grads " + " ".join(f"{k}={v:.3e}" for k, v in rec["grad_abs_sum"].items() if v is not None)
          + f" | backbone grads {rec['backbone_params_with_grad']}/{rec['backbone_params_trainable']}")
res["steps"] = steps
res["weight_change_abs_sum"] = {k: float((watch[k].detach() - before[k]).abs().sum()) for k in watch}
print("5 weight change:", {k: f"{v:.3e}" for k, v in res["weight_change_abs_sum"].items()})

# 6 IR used
m.eval()
with torch.no_grad():
    o1 = m(x)
    x0 = x.clone()
    x0[:, 3:] = 0
    o0 = m(x0)
res["ir_zero_vs_real_max_abs_diff"] = {k: (o1[k] - o0[k]).abs().max().item() for k in ("pred_logits", "pred_boxes")}
print("6 IR zero vs real:", res["ir_zero_vs_real_max_abs_diff"])

# 7 checkpoint round trip
tmp = a.out.with_suffix(".pt")
torch.save(m.state_dict(), tmp)
m2 = DFINERGBIR(build().model, max_shift_px=(32, 32, 32))
res["roundtrip_load"] = str(m2.load_state_dict(torch.load(tmp, map_location="cpu"), strict=True))
m2.eval()
with torch.no_grad():
    o2 = m2(x)
res["roundtrip_max_abs_diff"] = max((o1[k] - o2[k]).abs().max().item() for k in ("pred_logits", "pred_boxes"))
res["checkpoint_bytes"] = tmp.stat().st_size
tmp.unlink()
print("7 round trip:", res["roundtrip_load"], res["roundtrip_max_abs_diff"])
a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
