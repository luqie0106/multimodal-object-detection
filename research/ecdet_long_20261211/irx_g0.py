"""One admission on the first actual batch. No warm start / extra update."""
import json
import math
import time
import torch


def arm(solver, output):
    model = solver.model
    convs = model.backbone.backbone.patch_embed.convs
    stem = convs[0]
    w = stem.ir_conv.weight
    old_ema = solver.ema.update  # already gated on a successful native optimizer step
    group, = [g for g in solver.optimizer.param_groups if any(p is w for p in g["params"])]
    key = "backbone.backbone.patch_embed.convs.0.ir_conv.weight"
    if (group["lr"] != 5e-5 or len(group["params"]) != 1 or
            w.count_nonzero().item() or key not in solver.ema.module.state_dict()):
        raise RuntimeError("IR initialization/group/EMA contract failed")
    receipt = {"ir_name":key, "ir_lr":group["lr"], "start_unix":time.time(),
               "effective_update_included_in_50000":True}

    @torch.no_grad()
    def compare(m, args):
        x = args[0]
        assert x.shape == (2, 6, 1024, 1024) and x.dtype == torch.float32
        modes = [(t,t.training) for t in m.modules()]
        m.eval()
        try:
            with torch.autocast("cuda", enabled=False):
                convs[0] = stem.base
                rgb = m.forward(x[:,:3])
                convs[0] = stem
                irx = m.forward(x)
                for k in ("pred_logits","pred_boxes"):
                    if rgb[k].dtype != torch.float32 or irx[k].dtype != torch.float32:
                        raise RuntimeError("G0 comparison requires FP32")
                    torch.testing.assert_close(irx[k], rgb[k], rtol=1e-5, atol=1e-6)
                    receipt[k+"_max_abs"] = float((irx[k]-rgb[k]).abs().amax())
                receipt["exact"] = all(receipt[k+"_max_abs"] == 0 for k in ("pred_logits","pred_boxes"))
        finally:
            convs[0] = stem
            for t, mode in modes:
                t.training = mode

    def check_grad(opt, args, kwargs):
        norm = float(w.grad.norm()) if w.grad is not None else 0.
        if not (math.isfinite(norm) and norm>0 and group["lr"]==5e-5):
            raise RuntimeError("First IR update missing or invalid")
        receipt["post_clip_ir_gradient_norm"] = norm

    def check_ema(*args, **kwargs):
        old_ema(*args, **kwargs)
        solver.ema.update = old_ema
        handle.remove()
        before.remove()
        dw = float(w.detach().norm())
        ema_w = float(solver.ema.module.state_dict()[key].norm())
        if (solver.ema.updates != 1 or not 0<dw<math.inf or not 0<ema_w<math.inf
            or "post_clip_ir_gradient_norm" not in receipt or "exact" not in receipt):
            raise RuntimeError("first IR/EMA update failed")
        receipt.update(status="pass", update=1, ema_updates=1, ir_delta_l2=dw, ema_ir_l2=ema_w,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        tmp = output/"g0.tmp"
        tmp.write_text(json.dumps(receipt, indent=2)+"\n")
        tmp.replace(output/"g0.json")
        print("R12-IRX G0",receipt,flush=True)
    handle = model.register_forward_pre_hook(compare)
    before = solver.optimizer.register_step_pre_hook(check_grad)
    solver.ema.update = check_ema
