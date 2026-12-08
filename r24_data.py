"""R24 fixed data contract. Candidate preparation is CPU-only; no detector is run."""
from pathlib import Path
import gzip
import hashlib
import json
import inspect
import os

import numpy as np
from PIL import Image
from e05_competition_eval import Box, read_labels, score_competition, valid_box
from r9_cpu.util import iou_matrix

V10_MAP = .5846211900083598
MODES = ("G", "I", "GI", "GI-shuffle")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    p = Path(path)
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix == ".gz" else raw)


def save(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode()
    if p.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, p)


def packed(bank):
    return {s: [[int(b.category), *map(float, b.xywh), float(b.confidence)] for b in rows]
            for s, rows in bank.items()}


def unpack(raw):
    return {s: [Box(int(b[0]), tuple(b[1:5]), float(b[5])) for b in rows] for s, rows in raw.items()}


def prediction_bytes(bank):
    # Exact R20/R23 serialization, including whitespace and gzip mtime.
    return gzip.compress(json.dumps(packed(bank), allow_nan=False).encode(), mtime=0)


def write_predictions(path, bank):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(prediction_bytes(bank))
    os.replace(tmp, p)


def image_path(root, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = Path(root) / "visible" / (stem + ext)
        if p.is_file():
            return p
    raise FileNotFoundError(f"RGB image missing: {stem} in {root}/visible")


def scene_split(stems, scenes, seed, fraction):
    groups = sorted({scenes[s] for s in stems})
    if len(groups) < 2:
        raise ValueError("At least two Train1400 scenes required")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    val = {groups[i] for i in order[:max(1, int(round(len(groups) * fraction))) ]}
    result = {s: ("val" if scenes[s] in val else "train") for s in stems}
    assert {scenes[s] for s in stems if result[s] == "train"}.isdisjoint(val)
    return result


def shortlist(members, names):
    """WBF member rows: weighted score at col1, source index col3. GT-free."""
    families = ["Y" if n not in ("R", "D", "F", "W") else n for n in names]
    by = {}
    for i, row in enumerate(members):
        by.setdefault(families[int(row[3])], []).append(i)
    for fam in by:
        by[fam].sort(key=lambda i: (-float(members[i][1]), i))
        by[fam] = by[fam][:2]
    first = [v[0] for v in by.values()]
    first.sort(key=lambda i: (-float(members[i][1]), i))
    rest = sorted([i for v in by.values() for i in v[1:]], key=lambda i: (-float(members[i][1]), i))
    return (first + rest)[:8]


def crop_extent(options, context=1.2):
    xy = np.asarray(options)
    lo, hi = xy[:, :2].min(0), xy[:, 2:].max(0)
    center = (lo + hi) / 2
    half = np.maximum(hi - lo, 1e-6) * context / 2
    return np.r_[center - half, center + half]


def to_crop(xy, extent, size):
    extent = np.asarray(extent)
    return (np.asarray(xy) - extent[[0, 1, 0, 1]]) / np.tile(extent[2:] - extent[:2], 2) * size


def from_crop(xy, extent, size):
    extent = np.asarray(extent)
    return np.asarray(xy) / size * np.tile(extent[2:] - extent[:2], 2) + extent[[0, 1, 0, 1]]


def geometry(record, dims):
    opts = np.asarray(record["options"], np.float32)
    anchor = np.asarray(record["anchor"], np.float32)
    wh = np.maximum(anchor[2:] - anchor[:2], 1e-6)
    relative = (opts - anchor) / np.tile(wh, 2)
    sizes = (opts[:, 2:] - opts[:, :2]) / wh
    pixel = np.log1p(wh * np.asarray(dims)) / 10
    onehot = np.eye(12, dtype=np.float32)[record["category"]]
    return np.c_[relative, sizes, np.tile(np.r_[pixel, onehot], (len(opts), 1))].astype(np.float32)


def _quality(options, gt):
    return iou_matrix(np.asarray(options), np.asarray(gt).reshape(1, 4))[:, 0]


def synthetic_records(stem, scene, gt_boxes, seed, cfg):
    rng = np.random.default_rng(seed)
    gx = np.asarray([b.xyxy for b in gt_boxes]).reshape(-1, 4)
    gc = np.asarray([b.category for b in gt_boxes])
    records = []
    for gi, g in enumerate(gt_boxes):
        target = np.clip(np.asarray(g.xyxy), 0, 1)
        wh = np.maximum(target[2:] - target[:2], 1e-6)
        candidates = []
        for _ in range(cfg["synthetic_pool"] + 1):
            b = rng.choice(cfg["jitter_scales"])
            jitter = np.clip(rng.laplace(0, b, 4), -cfg["jitter_clip"], cfg["jitter_clip"])
            xy = np.clip(target + jitter * np.tile(wh, 2), 0, 1)
            if np.all(xy[2:] > xy[:2]):
                candidates.append(xy)
        if len(candidates) < 9:
            raise ValueError(f"Insufficient valid synthetic boxes: {stem}/{gi}")
        anchor = candidates[0]
        chosen = rng.choice(np.arange(1, len(candidates)), 8, replace=False)
        opts = np.vstack([anchor, np.asarray(candidates)[chosen]])
        rec = dict(stem=stem, scene=scene, candidate_id=gi, category=int(g.category), anchor=anchor.tolist(),
                   options=opts.tolist(), target=target.tolist(), quality=_quality(opts, target).tolist(),
                   positive=bool(_quality([anchor], target)[0] >= .5), kind="positive")
        records.append(rec)
        # Every three positive groups add one negative group: exactly 25% (rounded up per image).
        if gi % 3 == 0:
            typ = (gi // 3) % 3
            cat = int(g.category)
            neg = opts.copy()
            if typ == 0:  # Explicit wrong class: overlap an actual object, never a same-class positive.
                choices = [c for c in range(12) if iou_matrix(neg, gx[gc == c]).max(initial=0) < .1]
                if not choices:
                    raise ValueError(f"Cannot construct wrong-class negative: {stem}")
                cat = choices[int(rng.integers(len(choices)))]; kind = "wrong_class"
            else:
                kind = "background" if typ == 1 else "weak_overlap"
                for attempt in range(1000):
                    center = rng.uniform(0, 1, 2)
                    dim = np.minimum(wh * rng.uniform(.5, 1.5, 2), .8)
                    box = np.r_[np.maximum(center - dim / 2, 0), np.minimum(center + dim / 2, 1)]
                    q = iou_matrix(box[None], gx[gc == cat]).max(initial=0)
                    if (typ == 1 and q < .1) or (typ == 2 and .1 <= q < .5):
                        neg = np.tile(box, (9, 1)); break
                else:
                    # A weak-overlap negative may be geometrically impossible; require background instead.
                    if typ == 2:
                        kind = "background"
                        for _ in range(1000):
                            lo = rng.uniform(0, .9, 2); box = np.r_[lo, lo + .05]
                            if iou_matrix(box[None], gx).max(initial=0) < .1:
                                neg = np.tile(box, (9, 1)); break
                        else:
                            raise ValueError(f"No background found: {stem}")
                    else:
                        raise ValueError(f"No negative found: {stem}")
            qmat = iou_matrix(neg, gx[gc == cat])
            quality = qmat.max(1) if qmat.shape[1] else np.zeros(9)
            if kind == "wrong_class":
                quality[:] = 0
            records.append(dict(stem=stem, scene=scene, candidate_id=f"neg-{gi}", category=cat,
                                anchor=neg[0].tolist(), options=neg.tolist(), target=neg[0].tolist(),
                                quality=quality.tolist(), positive=False, kind=kind))
    return records


def prepare(cfg, smoke=False):
    """Run in a dedicated CPU process: legacy research imports explicitly disable CUDA."""
    from r23_claude_oracle import fuse_track, emit
    import r14_astra_research as R
    import r15_score as P
    from postproc_eval import fuse, submit
    root = Path(cfg["cache_root"]) / ("smoke-data" if smoke else "data")
    data_code=hashlib.sha256("\n".join(inspect.getsource(f) for f in (scene_split,shortlist,synthetic_records,prepare)).encode()).hexdigest()
    if (root / "manifest.json").exists():
        manifest = read(root / "manifest.json")
        assert manifest["config"] == cfg, "Data cache config changed; use a new cache root"
        assert manifest["data_code_sha256"] == data_code, "Data construction changed; preserve this cache and use a new cache root"
        return manifest
    index = read(cfg["asset_index"])
    for key in ("train_manifest", "manifest", "scene_groups"):
        rec = index["h600"][key]
        assert sha(rec["path"]) == rec["sha256"], rec["path"]
    assert sha(cfg["reference"]) == cfg["reference_sha256"]
    scenes = read(cfg["scene_index"])["scene_groups"]
    train = [Path(line).stem for line in Path(index["h600"]["train_manifest"]["path"]).read_text(encoding="utf-8-sig").split()]
    assert len(set(train)) == len(train) == 1400
    d = R.load()
    assert not set(train) & set(d["stems"])
    split = scene_split(train, scenes, cfg["seed"], cfg["val_scene_fraction"])
    # Keep both internal partitions and >=2 scenes in a process Smoke.
    if smoke:
        train = ([s for s in train if split[s] == "train"][:10] + [s for s in train if split[s] == "val"][:10])
    saved_all = unpack(read(cfg["reference"]))
    holdout = d["stems"][:10] if smoke else d["stems"]
    rep_path = Path("runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/best/report.json")
    rep = read(rep_path); assert P.eligibility(rep)["fusion_eligible"]
    cand = rep_path.parent / "candidates.json.gz"
    assert sha(cand) == read(cfg["recipe"])["deimv2"]["candidate_sha256"] == rep["candidate_sha256"]
    d["banks"]["W"] = P.read_candidate_rows(cand, d["stems"])
    names, ws = R.components(d, dict(Y=3.5, R=2, D=2, F=4)); names += ["W"]; ws += [4]
    banks = {n: ({s: R.nms(d["banks"][n][s], .7) for s in holdout} if n in ("F", "W") else d["banks"][n]) for n in names}
    records, dims, images, inputs = {}, {}, {}, {}
    baseline, truth = {}, {}
    budget_coord = {}
    full_best_sum = budget_best_sum = base_sum = 0.
    improved_full = improved_budget = 0
    for s in holdout:
        t = fuse_track([banks[n][s] for n in names], .75, ws, .001)
        full = emit(t["xyxy"], t["score"], t["label"])
        assert full == fuse([banks[n][s] for n in names], .75, ws)
        base = submit(full, 0); assert base == saved_all[s]
        baseline[s] = base; truth[s] = d["truth"][s]; dims[s] = d["dims"][s]
        ids = [i for i, b in enumerate(full) if b in base]
        assert [full[i] for i in ids] == base
        rows, oracle = [], []
        for j, f in enumerate(ids):
            pick = shortlist(t["members"][f], names)
            opts = np.vstack([t["xyxy"][f], t["members"][f][pick, 4:8]])
            rows.append(dict(stem=s, scene=scenes[s], candidate_id=j, category=int(t["label"][f]),
                             anchor=t["xyxy"][f].tolist(), options=opts.tolist()))
            # The only new GT diagnostic allowed: fixed 9-option budget Oracle retention.
            gt = [g for g in truth[s] if g.category == base[j].category]
            anchor = np.asarray(base[j].xyxy)
            gx = np.asarray([g.xyxy for g in gt]).reshape(-1,4)
            q = iou_matrix(anchor[None], gx)[0]
            if len(q) and q.max()>0:
                g = gx[int(q.argmax())]
                bq = _quality(opts, g); fq = _quality(np.vstack([anchor, t["members"][f][:, 4:8]]), g)
                full_best_sum += float(fq.max() - q.max()); budget_best_sum += float(bq.max() - q.max())
                base_sum += float(q.max()); improved_full += int(fq.max() > q.max()); improved_budget += int(bq.max() > q.max())
                xy = opts[int(bq.argmax())]
            else:
                xy = anchor
            x1, y1, x2, y2 = xy
            oracle.append(Box(base[j].category, ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), base[j].confidence))
        records[s] = rows; budget_coord[s] = oracle
    for i, s in enumerate(train):
        labels = Path(cfg["data_root"]) / "labels" / (s + ".txt")
        gt, _ = read_labels(labels)
        records[s] = synthetic_records(s, scenes[s], gt, cfg["seed"] + i, cfg)
        inputs[str(labels)] = sha(labels)
    for s in train + holdout:
        p = image_path(cfg["data_root"], s)
        with Image.open(p) as im:
            size = list(im.size)
        if s in dims:
            assert list(dims[s]) == size
        dims[s] = size; images[s] = str(p); inputs[str(p)] = sha(p)
        save(root / "records" / (s + ".json"), records[s])
    write_predictions(root / "baseline.json.gz", baseline)
    write_predictions(root / "truth.json.gz", truth)
    if not smoke:
        assert sha(root / "baseline.json.gz") == cfg["reference_sha256"]
    baseline_metrics = score_competition(truth, baseline)
    if not smoke:
        assert abs(baseline_metrics["mAP50-95"] - V10_MAP) < 1e-12
    budget_metrics = score_competition(truth, budget_coord)
    shuffle_plan={}
    if not smoke:
        for partition in ("train","val","holdout"):
            ss=holdout if partition=="holdout" else [s for s in train if split[s]==partition]
            descriptors=[]
            for s in ss:
                for r in records[s]:
                    wh=np.asarray(r["anchor"])[2:]-np.asarray(r["anchor"])[:2]
                    side=np.sqrt(np.prod(wh*np.asarray(dims[s])))
                    descriptors.append(dict(scene=r["scene"],category=r["category"],band=0 if side<32 else 1 if side<96 else 2))
            donors,expanded=shuffle_donors(descriptors,cfg["seed"])
            shuffle_plan[partition]=dict(groups=len(donors),expanded=expanded,sha256=hashlib.sha256(np.asarray(donors,dtype=np.int64).tobytes()).hexdigest())
    input_files = [cfg["recipe"], cfg["asset_index"], cfg["scene_index"], cfg["reference"], str(rep_path), str(cand)]
    for a in d["sources"].values():
        input_files.append(a["candidate"]["path"])
    for p in set(input_files):
        inputs[p] = sha(p)
    manifest = dict(schema="mmd-r24-data-v1",data_code_sha256=data_code, config=cfg, smoke=smoke, train=train, holdout=holdout,
                    partition={s: split[s] for s in train}, scenes={s: scenes[s] for s in train+holdout},
                    dims=dims, images=images, inputs=inputs, record_sha256={s:sha(root/"records"/(s+".json")) for s in train+holdout},
                    cross_historical_scenes=sorted({scenes[s] for s in train} & {scenes[s] for s in holdout}),shuffle_plan=shuffle_plan,
                    baseline_sha256=sha(root/"baseline.json.gz"), baseline_metrics=baseline_metrics,
                    budget_oracle=dict(metrics=budget_metrics, full_improved_groups=improved_full,
                                       budget_improved_groups=improved_budget, summed_iou_gain_retained=budget_best_sum/max(full_best_sum,1e-12),
                                       note="Fixed budget diagnostic only. Never submit GT-selected coordinates."))
    save(root / "manifest.json", manifest)
    return manifest


def shuffle_donors(records, seed):
    """Partition-local group permutation; no labels/quality. Same class, expand size only."""
    rng = np.random.default_rng(seed)
    scenes = np.asarray([r["scene"] for r in records])
    by_class,by_band={},{}
    for i,r in enumerate(records):
        by_class.setdefault(r["category"],[]).append(i)
        by_band.setdefault((r["category"],r["band"]),[]).append(i)
    candidates={}
    donors, expanded = [], 0
    for i, r in enumerate(records):
        key=(r["category"],r["band"],r["scene"])
        if key not in candidates:
            pool=np.asarray(by_band[(r["category"],r["band"])],int)
            ids=pool[scenes[pool]!=r["scene"]];wide=False
            if not len(ids):
                pool=np.asarray(by_class[r["category"]],int)
                ids=pool[scenes[pool]!=r["scene"]];wide=True
            candidates[key]=(ids,wide)
        ids,wide=candidates[key];expanded+=int(wide)
        if not len(ids):
            raise ValueError(f"No cross-scene same-class visual donor for {r}; cannot silently weaken shuffle control")
        donors.append(int(rng.choice(ids)))
    return donors, expanded
