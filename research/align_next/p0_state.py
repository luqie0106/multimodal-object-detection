"""CPU-only checkpoint edits and diagnostics for the bounded P0 EMA/BN study.

All input checkpoints are read-only. Derived checkpoint files belong under the
experiment output tree on Tianxuan and can be discarded after their export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite_state_distance(left, right) -> dict:
    import torch
    sums: dict[str, list[float]] = {}
    for key, x in left.items():
        y = right.get(key)
        if not torch.is_tensor(x) or not torch.is_tensor(y) or x.shape != y.shape:
            continue
        if not x.is_floating_point() or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
            continue
        group = "BN_buffers" if ".running_" in key or key.endswith("num_batches_tracked") else "parameters_and_other_buffers"
        slot = sums.setdefault(group, [0.0, 0.0, 0.0])
        xd, yd = x.double(), y.double()
        slot[0] += float((xd - yd).square().sum())
        slot[1] += float(yd.square().sum())
        slot[2] += int(x.numel())
    return {k: {"relative_l2": math.sqrt(v[0] / max(v[1], 1e-30)), "absolute_l2": math.sqrt(v[0]),
                "numel": int(v[2])} for k, v in sums.items()}


def load(path: Path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("ema"), dict) or not isinstance(state["ema"].get("module"), dict):
        raise ValueError(f"unexpected EMA checkpoint structure: {path}")
    return state


def same_nonfinite_pattern(left, right) -> bool:
    import torch
    if left.shape != right.shape:
        return False
    finite_left, finite_right = torch.isfinite(left), torch.isfinite(right)
    nan_left, nan_right = torch.isnan(left), torch.isnan(right)
    inf_left, inf_right = torch.isinf(left), torch.isinf(right)
    if not (torch.equal(finite_left, finite_right) and torch.equal(nan_left, nan_right) and torch.equal(inf_left, inf_right)):
        return False
    if bool(inf_left.any()) and not torch.equal(torch.signbit(left[inf_left]), torch.signbit(right[inf_right])):
        return False
    return True


def save_derived(state, source: Path, out: Path, label: str, metadata: dict) -> None:
    import torch
    source_sha = sha(source)
    if out.exists():
        checkpoint = out / "final-ema.pth"
        receipt_path = out / "complete.json"
        if not checkpoint.is_file() or not receipt_path.is_file():
            raise RuntimeError(f"existing derived output is incomplete; preserving it: {out}")
        receipt = json.loads(receipt_path.read_text())
        if (receipt.get("diagnostic") != label or receipt.get("derived_from_sha256") != source_sha or
                sha(checkpoint) != receipt.get("final_ema_sha256") or
                any(receipt.get(k) != v for k, v in metadata.items())):
            raise RuntimeError(f"existing derived output receipt differs; preserving it: {out}")
        return
    out.mkdir(parents=True)
    checkpoint = out / "final-ema.pth"
    torch.save(state, checkpoint)
    receipt = {"status": "complete", "exit_code": 0, "updates": int(state["ema"].get("updates", 0)),
               "ema_updates": int(state["ema"].get("updates", 0)), "final_ema_sha256": sha(checkpoint),
               "derived_from_sha256": source_sha, "diagnostic": label, **metadata}
    (out / "complete.json").write_text(json.dumps(receipt, indent=2))
    (out / "identity.json").write_text(json.dumps({"diagnostic": label, **metadata}, indent=2))


def make(args) -> dict:
    import torch
    mother_path, c0_path = args.mother.resolve(strict=True), args.c0.resolve(strict=True)
    mother, c0 = load(mother_path), load(c0_path)
    ms, cs = mother["ema"]["module"], c0["ema"]["module"]
    if set(ms) != set(cs):
        raise RuntimeError("mother and C0 EMA state keys differ")
    if any(ms[k].shape != cs[k].shape for k in ms if torch.is_tensor(ms[k]) and torch.is_tensor(cs[k])):
        raise RuntimeError("mother and C0 EMA state tensor shapes differ")

    target = load(c0_path)
    ts = target["ema"]["module"]
    bn_keys = [k for k, v in ts.items() if torch.is_tensor(v) and
               (".running_mean" in k or ".running_var" in k or k.endswith("num_batches_tracked"))]
    if not bn_keys:
        raise RuntimeError("no BatchNorm running-statistic buffers found")
    if any(not torch.is_tensor(ms[k]) or ms[k].shape != ts[k].shape for k in bn_keys):
        raise RuntimeError("BatchNorm buffers do not align between mother and C0")
    for key in bn_keys:
        ts[key] = ms[key].clone()
    bn_out = args.out / "c0_bn_mother"
    bn_meta = {"source_mother": str(mother_path), "source_c0": str(c0_path), "bn_buffer_count": len(bn_keys),
               "bn_keys_sha256": hashlib.sha256("\n".join(bn_keys).encode()).hexdigest()}
    save_derived(target, c0_path, bn_out, "c0_bn_mother", bn_meta)

    target = load(c0_path)
    ts = target["ema"]["module"]
    changed, preserved_nonfinite = 0, 0
    alpha = float(args.alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0,1]")
    for key, cv in list(ts.items()):
        mv = ms[key]
        if not torch.is_tensor(cv) or not torch.is_tensor(mv) or not cv.is_floating_point():
            continue
        if not bool(torch.isfinite(cv).all()) or not bool(torch.isfinite(mv).all()):
            if not same_nonfinite_pattern(cv, mv):
                raise RuntimeError(f"non-finite state differs between mother and C0: {key}")
        finite = torch.isfinite(cv) & torch.isfinite(mv)
        blended = ((1.0 - alpha) * cv.float() + alpha * mv.float()).to(dtype=cv.dtype)
        ts[key] = torch.where(finite, blended, cv)
        changed += int(finite.sum())
        preserved_nonfinite += int((~finite).sum())
    interp_out = args.out / "c0_interp"
    interp_meta = {"source_mother": str(mother_path), "source_c0": str(c0_path), "alpha_mother": alpha,
                   "interpolated_finite_float_values": changed, "preserved_shared_nonfinite_values": preserved_nonfinite,
                   "diagnostic_only": True}
    save_derived(target, c0_path, interp_out, "c0_interp", interp_meta)

    return {"mother_sha256": sha(mother_path), "c0_sha256": sha(c0_path), "mother_ema_updates": mother["ema"].get("updates"),
            "c0_ema_updates": c0["ema"].get("updates"), "bn_buffer_count": len(bn_keys),
            "interpolated_finite_float_values": changed, "preserved_shared_nonfinite_values": preserved_nonfinite,
            "mother_vs_c0": finite_state_distance(ms, cs), "derived": [str(bn_out), str(interp_out)]}


def report(args) -> dict:
    import torch
    mother = load(args.mother.resolve(strict=True))["ema"]["module"]
    c0_ema = load(args.c0.resolve(strict=True))["ema"]["module"]
    raw_path = args.raw.resolve(strict=True)
    raw_state = torch.load(raw_path, map_location="cpu", weights_only=False)
    raw = raw_state.get("model") if isinstance(raw_state, dict) else None
    if not isinstance(raw, dict):
        raise ValueError(f"raw state lacks model mapping: {raw_path}")
    if set(raw) != set(mother):
        raise RuntimeError("raw model and mother EMA state keys differ")
    bn = lambda sd: {k: v for k, v in sd.items() if torch.is_tensor(v) and
                     (".running_mean" in k or ".running_var" in k or k.endswith("num_batches_tracked"))}
    return {"mother_vs_c0_ema": finite_state_distance(c0_ema, mother),
            "raw_vs_mother_ema": finite_state_distance(raw, mother),
            "raw_vs_c0_ema": finite_state_distance(raw, c0_ema),
            "bn_raw_vs_mother": finite_state_distance(bn(raw), bn(mother)),
            "bn_ema_vs_mother": finite_state_distance(bn(c0_ema), bn(mother)),
            "raw_sha256": sha(raw_path), "mother_ema_updates": load(args.mother.resolve(strict=True))["ema"].get("updates"),
            "raw_training_provenance": raw_state.get("provenance", {})}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("derive")
    m.add_argument("--mother", type=Path, required=True)
    m.add_argument("--c0", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--alpha", type=float, default=.5)
    r = sub.add_parser("raw-report")
    r.add_argument("--mother", type=Path, required=True)
    r.add_argument("--c0", type=Path, required=True)
    r.add_argument("--raw", type=Path, required=True)
    a = p.parse_args()
    result = make(a) if a.cmd == "derive" else report(a)
    print(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
