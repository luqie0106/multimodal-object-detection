"""Read-only B700 V1 ledger diagnosis. No fit, inference, new policy or AP."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import resource
import sys
import time

import numpy as np


def check(p, expected):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"identity mismatch: {p}")


def xyxy(a):
    return np.concatenate((a[:, 1:3] - a[:, 3:5] / 2, a[:, 1:3] + a[:, 3:5] / 2), axis=1)


def overlaps(p, g):
    p, g = xyxy(p), xyxy(g)
    lt, rb = np.maximum(p[:, None, :2], g[None, :, :2]), np.minimum(p[:, None, 2:], g[None, :, 2:])
    i = np.maximum(rb - lt, 0).prod(2)
    u = (p[:, 2:] - p[:, :2]).prod(1)[:, None] + (g[:, 2:] - g[:, :2]).prod(1)[None] - i
    return np.divide(i, u, where=u > 0, out=np.zeros_like(i))


def matched(iou, compatible, t):
    # Same stable per-image, per-class highest-IoU-unused rule as score_oof.py.
    ma = np.zeros(iou.shape[0], dtype=bool)
    take = np.zeros(iou.shape[1], dtype=bool)
    for j in range(len(ma)):
        q = np.flatnonzero((iou[j] >= t) & compatible[j] & ~take)
        if len(q):
            k = q[iou[j, q].argmax()]
            ma[j], take[k] = True, True
    return ma, take


def stats(scores):
    return dict(zip(("min", "p05", "median", "p95", "max"),
                    [float(x) for x in np.percentile(scores, [0, 5, 50, 95, 100])])) if len(scores) else {}


def main(out, lab):
    t0, c0 = time.monotonic(), time.process_time()
    paths = out / "result"
    terminal = out / "complete.json"
    check(terminal, "0e06a7cdbe33820aab81e2fc8b302245e9b111c49de4765beed0acdda2fe3ae9")
    receipt = json.loads(terminal.read_bytes())
    for f in ("REAL-oof.json", "reference.json", "fit_bank.npz", "report.json"):
        check(paths / f, receipt["assets"][f]["sha256"])
    check(lab, "3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a")
    real = json.loads((paths / "REAL-oof.json").read_bytes())
    ref = json.loads((paths / "reference.json").read_bytes())
    official = json.loads((paths / "report.json").read_bytes())
    with np.load(paths / "fit_bank.npz", allow_pickle=False) as z:
        names, rows, valid = z["stems"].tolist(), z["rows"], z["valid"]
    assert len(names) == 700 and names == list(ref) == list(real)
    ann = json.loads(lab.read_bytes())
    images = {m["id"]: m for m in ann["images"]}
    ground = {Path(m["file_name"]).stem: [] for m in images.values()}
    for o in ann["annotations"]:
        x, y, w, h = o["bbox"]
        m = images[o["image_id"]]
        W, H = m["width"], m["height"]
        ground[Path(m["file_name"]).stem].append([o["category_id"], (x+w/2)/W, (y+h/2)/H, w/W, h/H])
    assert sum(len(x) for x in ground.values()) == 5296
    ts = ("0.5", "0.75", "0.9", "0.95")
    tally = {t: Counter() for t in ts}
    score = {a: [] for a in ("REF", "REAL")}
    yt = {a: {t: [] for t in ts} for a in score}
    class_count, gate = Counter(), Counter()
    per_frame = []
    for i, stem in enumerate(names):
        g = np.asarray(ground[stem], np.float64).reshape(-1, 5)
        raw = rows[i][valid[i]]
        rr = np.asarray(ref[stem], np.float64).reshape(-1, 6)
        p = real[stem]
        a = np.asarray(p["active"], np.float64).reshape(-1, 6)
        j = np.asarray(p["audit"]["seed"], np.int64)
        k = np.asarray(p["audit"]["kind"], np.int64)
        assert len(a) == len(j) == len(k) and valid[i, j].all()
        audit = p["audit"]["gate"]
        assert sum(audit["selected"]) == len(a)
        gate.update(dict(seeds=len(raw), foreground_seeds=audit["gate_allowed"][0],
                         under_10=len(a)<10, under_20=len(a)<20, at_100=len(a)==100,
                         empty=len(a)==0, skipped_hypotheses_top100=audit["skipped_by_top100"]))
        per_frame.append(len(a))
        gate.update(audit["duplicates"])
        old_class = rows[i][j, 0]
        class_count.update(dict(flipped=int((a[:, 0] != old_class).sum()),
                                original_flipped=int(((a[:, 0] != old_class)&(k==0)).sum()),
                                generated_flipped=int(((a[:, 0] != old_class)&(k==1)).sum())))
        # Cached active and REF sequences are stable descending; if REF is prepended
        # from stable upstream order apply exactly the scorer's stable order.
        ix = np.argsort(-a[:, 5], kind="stable")
        a, old_class = a[ix], old_class[ix]
        rr = rr[np.argsort(-rr[:, 5], kind="stable")]
        for tag, m in (("REF", rr), ("REAL", a)):
            score[tag].extend(m[:, 5].tolist())
        aa, bb, raw_ious = overlaps(a, g), overlaps(rr, g), overlaps(raw, g)
        same_a = a[:, :1] == g[None, :, 0]
        same_b = rr[:, :1] == g[None, :, 0]
        same_raw = raw[:, :1] == g[None, :, 0]
        same_old = old_class[:, None] == g[None, :, 0]
        plausible = ((raw_ious >= .50) & same_raw).any(1).sum()
        gate["raw_class_correct_witness_seeds"] += int(plausible)
        gate["min_witness_seeds_labelled_background"] += max(int(plausible)-len(g), 0)
        for t in ts:
            z = float(t)
            pa, pb = aa >= z, bb >= z
            ca, cb = (pa & same_a).any(0), (pb & same_b).any(0)
            either = pa.any(0)
            sa = ((raw_ious >= z) & same_raw).any(0)
            fa, ga = matched(aa, same_a, z)
            fb, gb = matched(bb, same_b, z)
            lost = gb & ~ga
            assert not (lost & (ca & ~either)).any()
            tally[t].update(dict(ref_gt_hits=int(gb.sum()), active_hits=int(ga.sum()),
                rescue=int((ga & ~gb).sum()), damage=int(lost.sum()),
                damage_no_selected_geometry=int((lost & ~either).sum()),
                no_selected_geometry_but_native_correct=int((lost & ~either & sa).sum()),
                damage_geometry_but_class_mismatch=int((lost & either & ~ca).sum()),
                damage_same_class_geometry_but_greedy_conflict=int((lost & ca).sum()),
                raw_same_class_gt_coverage=int(sa.sum()), ref_same_class_gt_coverage=int(cb.sum()),
                active_same_class_gt_coverage=int(ca.sum()), active_any_class_gt_coverage=int(either.sum()),
                selected_seed_label_would_cover=int((pa & same_old).any(0).sum()),
                active_relabel_only_lost_cover=int(((pa & same_old).any(0) & ~ca).sum()),
                active_relabel_only_added_cover=int((ca & ~(pa & same_old).any(0)).sum())))
            yt["REF"][t].extend(fb.tolist())
            yt["REAL"][t].extend(fa.tolist())
    for t in ts[1:]:
        for k, a in (("TP", "active_hits"), ("rescued", "rescue"), ("damaged", "damage"), ("baseline", "ref_gt_hits")):
            assert tally[t][a] == official["formal_risk"]["REAL_active"][t][k], (k,t)
    ranked = {}
    for a, s in score.items():
        s = np.asarray(s)
        ids = np.argsort(-s, kind="stable")
        ranked[a] = {t: dict(tp_score=stats(s[np.asarray(yt[a][t])]),
                    fp_score=stats(s[~np.asarray(yt[a][t])]),
                    first1000_tp=int(np.asarray(yt[a][t])[ids[:1000]].sum())) for t in ts}
        ranked[a]["all_rows"] = len(s)
    print(json.dumps(dict(tallies=tally, gating=gate, selected_class=class_count,
                          output_boxes_per_frame=stats(per_frame), ranked=ranked,
                          reference="exact B700 V1 existing REF and REAL only",
                          resources=dict(wall_s=time.monotonic()-t0, cpu_s=time.process_time()-c0,
                                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                         gpu_s=0)), indent=2))


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:3]))
