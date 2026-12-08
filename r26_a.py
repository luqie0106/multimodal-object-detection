"""R26-A: GT-free fixed per-edge reweighting, with separate post-hoc diagnostics."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from r24_data import read, save, unpack, write_predictions
from r26_data import band
from e05_competition_eval import Box, valid_box
from r9_cpu.util import iou_matrix


def strict_permutation(records, seed):
    """Exact multiset preserving permutation; same class/size, never same scene."""
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for i, r in enumerate(records):
        buckets[(r["category"], r["band"])].append(i)
    result = np.arange(len(records))
    for key, ids in buckets.items():
        groups = defaultdict(list)
        for i in rng.permutation(ids):
            groups[records[i]["scene"]].append(int(i))
        scene_order = list(groups); rng.shuffle(scene_order)
        ordered = [i for s in scene_order for i in groups[s]]
        shift = max(map(len, groups.values()))
        if shift * 2 > len(ids):
            raise ValueError(f"Cannot construct strict distribution shuffle in bucket {key}; no weakened control")
        donor = ordered[shift:] + ordered[:shift]
        for i, j in zip(ordered, donor):
            assert records[i]["scene"] != records[j]["scene"]
            result[i] = j
    assert len(set(result)) == len(result)
    return result


def collect_features(root):
    import torch
    root = Path(root)
    man = read(root / "data/manifest.json")
    index = read(root / "A/associations/index.json")
    wi = index["W_index"]
    records, association = [], {}
    for s in man["holdout"]:
        data = torch.load(str(root / "A/native" / (s + ".pt")), map_location="cpu", weights_only=False)
        assoc = read(root / "A/associations" / (s + ".json.gz"))
        association[s] = assoc["rows"]
        for r in assoc["rows"]:
            members = np.asarray(r["members"])
            a = np.asarray(r["anchor"]); wh = np.tile(a[2:] - a[:2], 2)
            other = members[members[:, 3] != wi]
            other_xy = np.average(other[:, 4:8], axis=0, weights=other[:, 1]) if len(other) else a
            r["feature_ids"] = []
            for j, rid in enumerate(r["raw_ids"]):
                if rid < 0:
                    continue
                top = data["candidate_top300_index"][rid]
                q = int(data["top300_query"][top]); c = int(data["top300_category"][top])
                assert c == r["category"]
                stat = {k: v[q].numpy().tolist() for k, v in data["stats"].items()}
                row = dict(stem=s, scene=man["scenes"][s], category=c, band=band(a, man["dims"][s]),
                           candidate_id=r["candidate_id"], member=j, raw_id=rid, query_id=q, anchor=a.tolist(),
                           xy=members[j, 4:8].tolist(), score=float(data["rows"][rid][5]),
                           lqe_delta=float(data["lqe_delta"][q, c]), support_count=len(members),
                           geometry=(np.abs(members[j, 4:8] - other_xy) / wh).tolist(),
                           uncertainty=(np.asarray(stat["std"]) / wh).tolist(), stats=stat)
                r["feature_ids"].append(len(records)); records.append(row)
    return man, records, association


def multipliers(records, values, cfg):
    values = np.asarray(values, float)
    result = np.ones_like(values)
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[(r["category"], r["band"])].append(i)
    for ids in groups.values():
        v = values[ids]
        med = np.median(v, axis=0)
        # A homogeneous or zero-width bin remains exactly identity.
        result[ids] = np.clip((med + 1e-6) / (v + 1e-6), cfg["multiplier_min"], cfg["multiplier_max"])
    return result


def edge_fuse(anchor, members, member_ids, multipliers_):
    """Anchor-relative algebra preserves original float32 WBF rounding at multiplier=1."""
    anchor = np.asarray(anchor, float)
    m = np.asarray(members, float)
    change = np.zeros((len(m), 4))
    for j, factor in zip(member_ids, multipliers_):
        change[j] = m[j, 1] * (factor - 1)
    if not np.any(change):
        return anchor.copy()
    return anchor + (change * (m[:, 4:8] - anchor)).sum(0) / (m[:, 1].sum() + change.sum(0))


def fuse_case(root, cfg, mode):
    man, records, assoc = collect_features(root)
    root = Path(root)
    base = unpack(read(root / "data/baseline.json.gz"))
    if mode == "Identity":
        pred = base
    else:
        values = np.asarray([r["geometry" if mode == "Geometry" else "uncertainty"] for r in records])
        if mode == "Distribution-shuffle":
            values = values[strict_permutation(records, cfg["seed"])]
        factors = multipliers(records, values, cfg["A"])
        pred = {}
        for s, rows in assoc.items():
            pred[s] = []
            for r, old in zip(rows, base[s]):
                ids = r["feature_ids"]
                xy = edge_fuse(r["anchor"], r["members"], [records[i]["member"] for i in ids], factors[ids])
                if np.array_equal(xy, np.asarray(r["anchor"])):
                    b = old
                else:
                    x1, y1, x2, y2 = np.clip(xy, 0, 1)
                    b = Box(old.category, ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), old.confidence)
                    if not valid_box(b):
                        b = old
                pred[s].append(b)
    path = root / "A/cases" / mode / "predictions.json.gz"
    write_predictions(path, pred)
    save(path.parent / "inference.json", dict(mode=mode, mapping="fixed median-ratio clip[.5,2], no H600 label fit",
         native_members=len(records), score_class_order_unchanged=True))


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 1e-12 and np.std(y) > 1e-12 else 0.


def diagnose(root, cfg):
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge
    root = Path(root)
    man, records, _ = collect_features(root)
    truth = unpack(read(root / "data/truth.json.gz"))
    X, U, Y, scenes, labels, desc = [], [], [], [], [], []
    for r in records:
        gt = np.asarray([b.xyxy for b in truth[r["stem"]] if b.category == r["category"]]).reshape(-1, 4)
        if not len(gt):
            continue
        a = np.asarray(r["anchor"]); q = iou_matrix(a[None], gt)[0]
        if q.max() < .5:
            continue
        target = gt[q.argmax()]
        dims = np.asarray(man["dims"][r["stem"]]); wh = a[2:] - a[:2]
        score = np.clip(r["score"], 1e-6, 1-1e-6)
        for e in range(4):
            pixel_std = r["stats"]["std"][e] * dims[e % 2]
            error = abs(r["xy"][e] - target[e]) * dims[e % 2]
            geo = [*np.log(wh * dims + .5), np.log(score / (1-score)),
                   *r["geometry"], np.log1p(r["support_count"]), *np.eye(12)[r["category"]], *np.eye(4)[e]]
            X.append(geo + [r["lqe_delta"]]); U.append(np.log(pixel_std + .5)); Y.append(np.log(error + .5))
            scenes.append(r["scene"]); labels.append((r["category"], r["band"], e, min(r["support_count"], 5)))
            desc.append([pixel_std, pixel_std**2, r["stats"]["width80"][e] * dims[e % 2],
                         r["stats"]["entropy"][e], r["stats"]["concentration"][e], error])
    X, U, Y, scenes, labels, desc = map(np.asarray, (X, U, Y, scenes, labels, desc))
    if len(set(scenes)) < 5:
        raise ValueError("Insufficient scene support for the frozen diagnostic")
    folds = list(GroupKFold(5).split(X, groups=scenes))
    def partial(features):
        ur, yr = np.zeros(len(U)), np.zeros(len(Y))
        for tr, te in folds:
            mu, sd = features[tr].mean(0), features[tr].std(0) + 1e-6
            a, b = (features[tr] - mu) / sd, (features[te] - mu) / sd
            ur[te] = U[te] - Ridge(alpha=1).fit(a, U[tr]).predict(b)
            yr[te] = Y[te] - Ridge(alpha=1).fit(a, Y[tr]).predict(b)
        return ur, yr
    ur, yr = partial(X)
    no_lqe = partial(X[:, :-1])
    rho = correlation(ur, yr)
    strata = {}
    for col, name in enumerate(("class", "size", "edge", "support_count_capped5")):
        strata[name] = {str(k): dict(edges=int((labels[:, col] == k).sum()),
                                   partial_corr=correlation(ur[labels[:, col] == k], yr[labels[:, col] == k]))
                        for k in np.unique(labels[:, col])}
    fold_corr = [correlation(ur[te], yr[te]) for _, te in folds]
    report = dict(edges=len(Y), matched_member_rows=len(Y)//4, raw_log_corr=correlation(U, Y),
                  partial_corr_score_geometry=correlation(*no_lqe), partial_corr_score_geometry_lqe=rho,
                  fold_partial_corr=fold_corr, strata=strata,
                  summaries={k: dict(mean=float(desc[:, i].mean()), median=float(np.median(desc[:, i])),
                                     corr_abs_error=correlation(desc[:, i], desc[:, -1]))
                             for i, k in enumerate(("std_pixels", "variance_pixels2", "width80_pixels", "entropy", "concentration", "absolute_error_pixels"))},
                  meets_reference=rho >= cfg["A"]["information_reference"],
                  continue_minimal_fusion=rho >= cfg["A"]["information_stop"] and sum(v > 0 for v in fold_corr) >= 4,
                  protocol="Original V10 anchor binds same-class GT at IoU>=.5; member absolute edge error; no clipping. Five scene folds residualize log(std_px+.5) and log(error_px+.5), fixed Ridge alpha1. Research diagnostic only; no weights fitted.",
                  limitations="Native dispersion is not calibrated uncertainty; LQE already sees top4 probabilities. H600 historical/Best87/232-scene selection remains.")
    save(root / "A/diagnostic.json", report)
    return report
