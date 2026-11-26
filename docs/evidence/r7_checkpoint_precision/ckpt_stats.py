"""Read-only checkpoint statistics. CKPTS env var: ';'-separated paths relative to the repo root. CPU only."""
import json, os, sys, torch
os.chdir(r"C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
out = []
for p in filter(None, os.environ["CKPTS"].split(";")):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    row = {"path": p, "bytes": os.path.getsize(p), "epoch": ck.get("epoch"), "updates": ck.get("updates")}
    holder = ck.get("ema") or ck.get("model")
    sd = holder.state_dict() if holder is not None else {}
    nonfinite = {k: int((~v.float().isfinite()).sum()) for k, v in sd.items() if v.is_floating_point() and not v.float().isfinite().all()}
    rv = {k: v.float()[v.float().isfinite()].max().item() for k, v in sd.items() if k.endswith("running_var") and v.numel() and v.float().isfinite().any()}
    row.update(ema_dtype=str(next((v.dtype for v in sd.values() if v.is_floating_point()), None)), ema_nonfinite_tensors=nonfinite,
               ema_running_var_max=max(rv.values()) if rv else None, ema_running_var_argmax=max(rv, key=rv.get) if rv else None)
    st = (ck.get("optimizer") or {}).get("state") or {}
    z = zm = tot = 0; dt = set()
    for s in st.values():
        if "exp_avg_sq" in s:
            v, m = s["exp_avg_sq"], s["exp_avg"]; dt.add(str(v.dtype)); zero = v == 0
            z += int(zero.sum()); zm += int((zero & (m != 0)).sum()); tot += v.numel()
    row.update(optimizer_dtype=sorted(dt), optimizer_params=tot, exp_avg_sq_zero_fraction=z / tot if tot else None,
               exp_avg_sq_zero_with_nonzero_exp_avg_fraction=zm / tot if tot else None)
    out.append(row)
print(json.dumps(out, indent=1))
