"""Eight fixed fold-0 images per completed score-only arm; no optimization."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.query_ir import runtime as R


def summary(x):
    import torch
    x = x.detach().float().flatten()
    return {"count": x.numel(), "mean": float(x.mean()), "rms": float(x.square().mean().sqrt()),
            "q": {str(q): float(torch.quantile(x, q)) for q in (0., .01, .1, .5, .9, .99, 1.)}}


def main(a):
    R.tx_only()
    R.gpu_guard(a.root, a.release)
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    results = {}
    for source in ("ir", "rgb"):
        parent = a.root / "runs/research/query_ir_20261208/night-01" / source
        complete = json.loads((parent / "train/complete.json").read_text())
        checkpoint = parent / "train/final.pt"
        if complete["updates"] != 3000 or R.sha(checkpoint) != complete["final_sha256"]:
            raise ValueError("Historical final checkpoint mismatch")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = saved["identity"]["config"]
        # The reused dependency shim has no import spec; make its second setup
        # discoverable without importing/installing an external evaluator.
        compat = sys.modules.get("faster_coco_eval")
        if compat is not None and getattr(compat, "__spec__", None) is None:
            from importlib.machinery import ModuleSpec
            compat.__spec__ = ModuleSpec("faster_coco_eval", loader=None, is_package=True)
        model, criterion, cfg, ctx, identity = R.setup(a.root, a.out / source, config, "cuda")
        model.head.load_state_dict(saved["head"])
        model.eval()
        ds = R.dataset(a.root, ctx, "train-valid")
        ids, plan, _ = R.subset_indices(a.root, ds, dict(config, split="valid"))
        records = {r["stem"]: r for r in plan["records"]}
        names = {idx: Path(ds.coco.loadImgs(ds.ids[idx])[0]["file_name"]).stem for idx in ids}
        chosen = ids[:8]  # identical bounded prefix of the existing export; no result-based selection
        rows = []
        with torch.no_grad():
            for idx in chosen:
                donor_id = next(j for j in ids if records[names[j]]["group"] != records[names[idx]]["group"])
                rgb, ir, target = R.tensor_item(ds, idx, "cuda")
                drgb, dir_, _ = R.tensor_item(ds, donor_id, "cuda")
                outputs = {}
                for mode in model.MODES:
                    out, detail, state = model(rgb, ir, mode, donor=dir_ if source == "ir" else drgb)
                    outputs[mode] = out["pred_logits"].detach()
                    row = {"stem": names[idx], "mode": mode, "mother_logit": summary(state["mother"]["pred_logits"])}
                    if detail is not None:
                        labels = torch.zeros_like(detail["aux_logits"])
                        labels[0, target["labels"].long().unique()] = 1
                        row.update(null=summary(detail["null_probability"]), accepted=summary(detail["accepted"]),
                                   delta_logits=summary(detail["delta_logits"]),
                                   aux_bce=float(F.binary_cross_entropy_with_logits(detail["aux_logits"], labels*.9+.05)),
                                   valid_fraction=float(state["valid"].mean()))
                        row["delta_to_mother_rms"] = row["delta_logits"]["rms"] / max(row["mother_logit"]["rms"], 1e-12)
                    rows.append(row)
                for row in rows[-4:]:
                    mode = row["mode"]
                    row["logits_minus_real"] = summary(outputs[mode]-outputs["real"])
                    row["scores_minus_real"] = summary(outputs[mode].sigmoid()-outputs["real"].sigmoid())
                    qreal = set(outputs["real"].sigmoid().flatten().topk(300).indices.tolist())
                    qmode = set(outputs[mode].sigmoid().flatten().topk(300).indices.tolist())
                    row["top300_query_class_symmetric_difference"] = len(qreal ^ qmode)
        updates = [json.loads(line) for line in (parent / "train/updates.jsonl").read_text().splitlines()]
        train = {}
        for name, window in (("first100", updates[:100]), ("last100", updates[-100:])):
            train[name] = {key: float(np.mean([x[key] for x in window])) for key in ("null_mean", "delta_rms", "grad_norm")}
            train[name]["losses"] = {key: float(np.mean([x["losses"][key] for x in window])) for key in window[0]["losses"]}
        results[source] = {"checkpoint_sha256": R.sha(checkpoint), "fixed_images": [names[idx] for idx in chosen],
                           "updates_sha256": R.sha(parent / "train/updates.jsonl"), "training": train, "rows": rows}
        R.write(a.out / "partial.json", results)
        model.close()
        del model, criterion, saved, state, detail, outputs, out
        torch.cuda.empty_cache()
    R.write(a.out / "results.json", {"scope": "Eight fixed Train1400 fold0 images per Final score-only arm; descriptive mechanism evidence only",
            "arms": results, "seconds": time.monotonic()-t0})
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    raise SystemExit(main(p.parse_args()))
