"""ECDet-X Final50 BN sensitivity only. GPU entry requires the existing queue lock."""
import argparse
import copy
import fcntl
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

SEED = 20261212
FINAL_SHA = "3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b"


@contextmanager
def bn_only(bns, moments=None):
    """Only for a fresh eval model. No writes at all in the current-batch arm."""
    saved = {}
    try:
        for name, m in bns.items():
            if m.training or not m.track_running_stats:
                raise ValueError(f"Expected tracked BN in eval: {name}")
            saved[m] = (m.running_mean, m.running_var)
            if moments is None:
                m.track_running_stats = False  # also suppresses num_batches_tracked
                m.training = True
            else:
                mu, var = moments[name][:2]
                m.running_mean, m.running_var = mu.to(m.running_mean), var.to(m.running_var)
        yield
    finally:
        for m, buffers in saved.items():
            m.training, m.track_running_stats = False, True
            m.running_mean, m.running_var = buffers


def merge(parts, eps):
    """Empirical variance of all activations, not an average of batch variances."""
    counts, variances, means = zip(*parts)
    means, variances = torch.stack(means).double(), torch.stack(variances).double()
    w = means.new_tensor(counts)[:, None] / sum(counts)
    mu = (w * means).sum(0)
    between = (w * (means - mu).square()).sum(0)
    var = (w * variances).sum(0) + between
    logs = (variances + eps).log() / 2
    sd_log = (w * (logs - (w * logs).sum(0)).square()).sum(0).sqrt()
    return mu, var, (between / (var + eps)).sqrt(), sd_log


def collect(bns, loader, forward):
    parts = {name: [] for name in bns}

    def observe(layer, inputs):
        x = inputs[0]
        var, mean = torch.var_mean(x.float(), dim=(0, 2, 3), correction=0)
        parts[layer].append((x.numel() // x.shape[1], var, mean))

    hooks = [m.register_forward_pre_hook(lambda m, args, n=n: observe(n, args))
             for n, m in bns.items()]
    try:
        for x, _ in loader:
            forward(x)
    finally:
        for h in hooks:
            h.remove()
    return parts


def describe(bns, moments, reference=None):
    rows = {}
    for n, m in bns.items():
        a, b = (m.running_mean, m.running_var) if reference is None else reference[n][:2]
        mu, var, rms, sd = moments[n]
        displacement = (mu - a).abs() / (b + m.eps).sqrt()
        scale = (((var + m.eps) / (b + m.eps)).log() / 2).abs()
        rows[n] = [v.median().item() for v in (rms, sd, displacement, scale)]
    return rows


def order(n):
    a = random.Random(SEED).sample(range(n), n)
    b = a.copy()
    b[1::2] = a[3::2] + a[1:2]  # every image keeps its batch slot but changes partner
    return a, b


def batches(dataset, collate, indices, workers=2):
    return torch.utils.data.DataLoader(dataset, sampler=indices, collate_fn=collate,
                                       batch_size=2, num_workers=workers,
                                       generator=torch.Generator().manual_seed(SEED))


def evaluate(loader, ann, forward, post, trace=None):
    # formal-scripts-07.run_export requires b1; use the same native conversions at b2.
    import e05_competition_eval as ev
    from ecdet_adapter import native_to_rows, nms_top100
    from export_final_h600 import CONF_FLOOR

    images = {r["id"]: r for r in ann["images"]}
    truth, predictions = {i: [] for i in sorted(images)}, {}
    for r in ann["annotations"]:
        i = r["image_id"]
        w, h = images[i]["width"], images[i]["height"]
        x, y, a, b = r["bbox"]
        truth[i].append(ev.Box(r["category_id"], ((x+a/2)/w, (y+b/2)/h, a/w, b/h)))
    if trace is not None:
        # B1 replay of preprocessing and post only: never rerun the detector at b1.
        ds = loader.dataset
        position = {i: j for j, i in enumerate(ds.ids)}
        affected = {r["image_id"] for r in ann["annotations"] if r["category_id"] == 11}
    for x, targets in loader:
        out = forward(x)
        raw = {k: out[k].float() for k in ("pred_logits", "pred_boxes")}
        if not all(torch.isfinite(t).all() for t in raw.values()):
            raise FloatingPointError("non-finite prediction")
        wh = torch.stack([t["orig_size"] for t in targets]).to(raw["pred_boxes"])
        for j, (t, result) in enumerate(zip(targets, post(raw, wh), strict=True)):
            i = t["image_id"].item()
            w, h = images[i]["width"], images[i]["height"]
            if i in predictions or t["orig_size"].tolist() != [w, h]:
                raise ValueError(f"duplicate image or mismatched W/H: {i}")
            rows = [r for r in native_to_rows(result, w, h) if r[5] >= CONF_FLOOR]
            kept = nms_top100(rows, torch)
            predictions[i] = [ev.Box(r[0], tuple(r[1:5]), r[5]) for r in kept]
            if trace is not None:
                if i in affected:
                    single, item = loader.collate_fn([ds[position[i]]])
                    if item[0]["image_id"].item() != i or not torch.equal(single[0], x[j]):
                        raise ValueError("preprocessing or identity differs at b1")
                    ind = post({k:v[j:j+1] for k,v in raw.items()}, wh[j:j+1])[0]
                    one = [r for r in native_to_rows(ind, w, h) if r[5] >= CONF_FLOOR]
                    if nms_top100(one, torch) != kept:
                        trace["post_mismatch"].append(i)
                    trace["checked"].append(i)
                trace["tricycle"][i] = [r for r in kept if r[0] == 11]
    # score_competition uses stable confidence sort: fix image order for tied scores.
    return ev.score_competition(truth, {i: predictions[i] for i in truth})


def check_budget(elapsed, peak_mib, projected):
    if peak_mib > 6144 or max(elapsed, projected) > 900:
        raise RuntimeError(f"S0 stopped: {elapsed=:.1f}s {projected=:.1f}s {peak_mib=:.0f} MiB")


def check_partner_control(a, b):
    # A fresh frozen eval with different partners must be stable at the relevant IoUs too.
    gaps = [100 * (b["mAP50-95"] - a["mAP50-95"])]
    gaps += [100 * (b["by_iou"][k] - a["by_iou"][k]) for k in ("0.75", "0.90", "0.95")]
    if max(map(abs, gaps)) > 0.10:
        raise RuntimeError(f"b2 eval control changed with partner: {gaps} pp")
    return gaps


@torch.inference_mode()
def run(out_dir, full=False, trace_b2=False, paired=None):
    start = time.monotonic()
    root = Path.cwd()
    lock = root / "runs/ops/mmd-next-stage-20261209.gpu.lock"
    fd = int(os.environ["MMD_GPU_LOCK_FD"])
    if not os.path.samestat(os.fstat(fd), lock.stat()):
        raise RuntimeError("expected inherited queue GPU lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    p = root / "runs/research/ecdet_x_migration_20261209"
    src = p / "source-guarded-04/ecdetseg"
    sys.path[:0] = [str(src), str(p / "formal-scripts-07"), str(root)]
    from engine.core import YAMLConfig
    from admission_core import data_contract
    from export_final_h600 import _sha256

    out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1 if trace_b2 or paired else 2)
    cfg = YAMLConfig(str(p / "config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"),
                     device="cuda", output_dir=str(out_dir), resume=None, tuning=None)
    data_contract(cfg, src)
    ckpt = p / "formal-final-20261209a/final.pth"
    if _sha256(ckpt) != FINAL_SHA:
        raise ValueError("expected Train1400 Final50 checkpoint")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if state["last_epoch"] != 49 or state["ema"]["updates"] != 35000:
        raise ValueError("not continuous Final50 EMA")
    model = cfg.model
    model.load_state_dict(state["ema"]["module"], strict=True)
    del state
    model.cuda().eval()  # never deploy(): fuses away BN
    post = cfg.postprocessor.cuda().eval()
    bns = {n: m for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}
    if not bns:
        raise RuntimeError("no unfused BatchNorm2d")
    val, train = cfg.val_dataloader, cfg.train_dataloader
    ds = val.dataset
    ann = json.loads(Path(ds.ann_file).read_text())
    a, b = order(len(ds))
    report = dict(seed=SEED, checkpoint=FINAL_SHA, bn_count=len(bns), scores={},
                  statistics_columns=["rms_batch_mean", "sd_log_batch_std", "mean_shift", "log_std_shift"])

    def save():
        report.update(seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        (out_dir / "s0.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")

    count, clock, total = 0, time.monotonic(), 4*600 + 1400 + 2*256

    def forward(x):
        nonlocal count
        if list(x.shape) != [2, 3, 1024, 1024]:
            raise ValueError(x.shape)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = model(x.cuda())
        count += 2
        if count == 2 or count % 64 == 0:
            torch.cuda.synchronize()
            now = time.monotonic()
            projected = (clock-start) + (now-clock)*total/count if (full or paired) and count >= 64 else 0
            check_budget(now-start, torch.cuda.max_memory_reserved()/2**20, projected)
        return result

    if trace_b2:
        audit = {"checked": [], "post_mismatch": [], "tricycle": {}}
        report["scores"]["eval2"] = evaluate(batches(ds, val.collate_fn, a, 1), ann, forward, post, audit)
        (out_dir / "tricycle.json").write_text(json.dumps(audit, allow_nan=False))
        report.update(trace_only=True, inputs=count, b1_same_input=len(audit["checked"]),
                      b1_post_differences=audit["post_mismatch"])
        save()
        return

    workers = 1 if paired else 2

    def score(label, indices):
        metrics = evaluate(batches(ds, val.collate_fn, indices, workers), ann, forward, post)
        report["scores"][label] = metrics
        save()
        return metrics["mAP50-95"]*100

    # Same training identities, no H600 examples: reuse only the validation transforms.
    clean = copy.copy(train.dataset)
    clean._transforms = ds._transforms
    ids = order(len(clean))[0]
    if not full and not paired:
        # Bounded preflight, no AP. Exclude initialization and first forward from rate.
        prefix = iter(batches(ds, val.collate_fn, a[:66]))
        x, targets = next(prefix)
        pred = forward(x)
        sizes = torch.stack([t["orig_size"] for t in targets]).float().cuda()
        post({k: pred[k].float() for k in ("pred_logits", "pred_boxes")}, sizes)
        torch.cuda.synchronize()
        tick = time.monotonic()
        for x, _ in prefix:
            forward(x)
        torch.cuda.synchronize()
        projected = tick-start + (time.monotonic()-tick)*total/64
        with bn_only(bns):
            forward(x)
        collect(bns, batches(clean, val.collate_fn, ids[:2]), forward)
        for epoch in (0, 24):
            train.set_epoch(epoch)
            collect(bns, batches(train.dataset, train.collate_fn, ids[:2]), forward)
        torch.cuda.synchronize()
        report.update(probe_only=True, probe_images=count, projected_forward_s=projected)
        save()
        check_budget(report["seconds"], report["reserved_mib"], projected)
        return

    if paired:
        # B2-A trace already reproduced all 120 cells of the old stopped run.
        if _sha256(paired) != "b46ed27fa7936f5eccdb76daaa716b576840724a77ae8958b2a6024c4be523c2":
            raise ValueError("expected the frozen trace-01 b2-A reference")
        reference = json.loads(paired.read_text())["scores"]["eval2"]
        report.update(protocol="S0-paired-v2", eval2_a_source="trace-01/s0.json")
        report["scores"]["eval2"] = reference
        base = reference["mAP50-95"] * 100
        other = score("eval2_b", b)
        report["partner_control_pp"] = check_partner_control(reference, report["scores"]["eval2_b"])
    else:
        base = other = score("eval2", a)
        if abs(base - 56.65179608) > 0.10:
            raise RuntimeError("b2 baseline outside 0.10 pp of historical b1; inspect before continuing")
    with bn_only(bns):
        report["eval_minus_batch_pp"] = [base-score("bn2_a", a), other-score("bn2_b", b)]

    chunks = collect(bns, batches(clean, val.collate_fn, ids, workers), forward)
    pooled = {n: merge(chunks[n], m.eps) for n, m in bns.items()}
    subset = {n: merge(chunks[n][:128], m.eps) for n, m in bns.items()}
    del chunks
    report["clean1400_vs_running"] = describe(bns, pooled)
    save()
    for epoch, label in [(0, "mosaic"), (24, "ordinary")]:
        train.set_epoch(epoch)
        chunks = collect(bns, batches(train.dataset, train.collate_fn, ids[:256], workers), forward)
        aug = {n: merge(chunks[n], m.eps) for n, m in bns.items()}
        report[label + "256_vs_clean256"] = describe(bns, aug, subset)
        save()
    with bn_only(bns, pooled):
        report["clean_minus_eval_pp"] = score("clean_calibrated", a)-base
    report.update(complete=True, inputs=count)
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new run directory; queue only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace-b2", action="store_true", help="fixed eval only; save class 11 rows")
    mode.add_argument("--paired", type=Path, help="S0-v2 only; frozen trace-01/s0.json")
    mode.add_argument("--full", action="store_true", help="all S0 arms; default: 74-image probe only, no AP")
    args = parser.parse_args()
    run(args.out, args.full, args.trace_b2, args.paired)
