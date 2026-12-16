#!/usr/bin/env python3
"""SIB-0: frozen B700 coverage necessity audit. No image, model, fit or score."""
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FROZEN = "889e2461692d6d2cc58e86a6bc4cbfe56900fc62"
TH = (.75, .90, .95)
SOURCE = {
    "F0": ("runs/research/r19-lf-e0-20261215a/inputs/B.json", "75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc"),
    "R": ("runs/research/r20-lgf-20261215a/R/B.json.gz", "a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7"),
    "D": ("runs/research/r20-lgf-20261215a/D/B.json.gz", "51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0"),
    # The verified digest below covers decompressed bytes. Only original P0 is decoded.
    "W0": ("runs/research/rf2-a-to-f-20261216a-report-repair/predictions.json.gz", "66609726ee245c38cdf5c8baa5619ee78adf51c6fb70e3a79a6cf5a205d57018"),
    "B": ("runs/research/c3r-20261214a/B.json", "3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a"),
    "scenes": ("runs/val/mmd-r4a-scene-reviewed.json", "2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2"),
}
HELPERS = {
    "e05_competition_eval.py": "22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2",
    "r9_cpu/d2_rt_duplicates_lib.py": "57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394",
    "r9_cpu/util.py": "5bfadeed3aa9f94b0005b3cc026cba26840b723330c09bcccc5c044e73a92208",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(name, obj):
    path = OUT / name
    with path.with_suffix(".tmp").open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    path.with_suffix(".tmp").rename(path)
    return sha(path.read_bytes())


def load(k):
    p, wanted = SOURCE[k]
    raw = gzip.decompress((ROOT / p).read_bytes()) if k == "W0" else (ROOT / p).read_bytes()
    assert sha(raw) == wanted, k
    if k == "W0":
        text = raw.decode()
        pos = re.search(r'"P0"\s*:\s*(?=\{)', text)
        assert pos is not None
        return json.JSONDecoder().raw_decode(text, pos.end())[0]
    return json.loads(gzip.decompress(raw) if p.endswith(".gz") else raw)


def clipped(a):
    return tuple(min(1., max(0., v)) for v in a)


def area(a):
    return max(0., a[2] - a[0]) * max(0., a[3] - a[1])


def cap(a, g):
    x1,y1,x2,y2 = clipped(g)
    halves = [(x1,y1,min(x2,a[0]),y2), (max(x1,a[2]),y1,x2,y2),
              (x1,y1,x2,min(y2,a[1])), (x1,max(y1,a[3]),x2,y2)]
    return max(map(area, halves)) / area(g)


def describe(events, cats, scenes, fold):
    ec = Counter(c for s,c in events)
    eg = Counter(scenes[s] for s,c in events)
    ef = Counter(fold[s] for s,c in events)
    cs = {i: {scenes[s] for s,c in events if c == i} for i in range(12)}
    m = max(eg.values(), default=0)
    return dict(image_class=len(events), images=len({s for s,c in events}),
                scenes=len(eg), largest_scene_opportunities=m,
                largest_scene_fraction=m/len(events) if events else 0.,
                by_class={n:dict(image_class=ec[i], scenes=len(cs[i])) for i,n in enumerate(cats)},
                by_fold=[ef[i] for i in range(5)])


def survey():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and len(os.sched_getaffinity(0)) == 1
    assert all(sha((ROOT / k).read_bytes()) == v for k,v in HELPERS.items())
    import numpy as np
    from e05_competition_eval import CLASSES as C, Box, valid_box, top_predictions, iou
    from r9_cpu.d2_rt_duplicates_lib import nms
    from r9_cpu.util import iou_matrix

    def unpack(raw):
        assert isinstance(raw, dict) and len(raw) == 700 and all(len(v)<=300 for v in raw.values())
        return {s:[Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows]
                for s,rows in raw.items()}

    def stream(k):
        data = load(k)
        bank = unpack(data.get("rows",data))
        # Reuse the R20 producer exactly; require legality for the coverage reference.
        return {s:[b for b in nms([q for q in rows if q.confidence >= .001], .70)
                   if valid_box(b)] for s,rows in bank.items()}

    f0 = stream("F0")
    names = list(f0)
    req = {}
    for s,rows in f0.items():
        group = {}
        for b in top_predictions(rows):
            a = clipped(b.xyxy)
            if b.confidence >= .5 and area(a)>0:
                group.setdefault(b.category, (a,b.confidence))
        req[s] = group
    seal = write("requests.json", {"scope":"B700 unlabelled", "protocol":FROZEN,
        "requests":{s:[[i,*a,p] for i,(a,p) in row.items()] for s,row in req.items()}})
    print("unlabelled requests sealed", sum(map(len,req.values())), seal, flush=True)

    ref = unpack(load("W0"))
    assert set(ref)==set(names) and all(len(v)==100 and top_predictions(v)==v for v in ref.values())
    bank = [f0, stream("R"), stream("D"), ref]
    assert all(set(q)==set(names) for q in bank)
    annot = load("B")
    im = {r["id"]:(Path(r["file_name"]).stem, r["width"], r["height"]) for r in annot["images"]}
    assert len(im)==700 and set(names)=={x[0] for x in im.values()} and len(annot["annotations"])==5296
    assert tuple(r["name"] for r in sorted(annot["categories"],key=lambda r:r["id"]))==C
    all_groups = load("scenes")["scene_groups"]
    scenes = {s:all_groups[s] for s in names}
    assert len(set(scenes.values()))==290
    gt = {s:[] for s in names}
    for r in annot["annotations"]:
        s,W,H = im[r["image_id"]]
        x,y,w,h = r["bbox"]
        g = Box(r["category_id"], ((x+w/2)/W,(y+h/2)/H,w/W,h/H))
        assert 0 <= g.category < len(C) and area(g.xyxy)>0 and all(map(math.isfinite,g.xyxy))
        gt[s].append(g)
    # Exact B-branch R20 fold assignment; no resampling and no score call.
    counts = Counter()
    for s in names:
        counts[scenes[s]] += len(gt[s])
    keys = sorted(counts)
    np.random.default_rng(20261220).shuffle(keys)
    totals = [0]*5
    fold_for_group = {}
    for k in sorted(keys,key=counts.get,reverse=True):
        j = int(np.argmin(totals))
        fold_for_group[k] = j
        totals[j] += counts[k]
    fold = {s:fold_for_group[scenes[s]] for s in names}
    assert sorted(totals)==[1059,1059,1059,1059,1060]

    seen = {t:set() for t in TH}
    status = Counter()
    by_class = defaultdict(Counter)
    excluded = Counter()
    for s,rows in req.items():
        for c,(a,p) in rows.items():
            lab = [g.xyxy for g in gt[s] if g.category==c]
            q = [iou(a,g) for g in lab]
            kind = "seed_mismatch" if not q or max(q)<.50 else (
                "true_seed_no_other_gt" if len(q)==1 else "true_seed_with_other_gt")
            status[kind] += 1
            by_class[c][kind] += 1
            if kind != "true_seed_with_other_gt":
                continue
            seed = max(range(len(q)),key=q.__getitem__)  # original label order breaks ties
            others = np.asarray([g for i,g in enumerate(lab) if i!=seed])
            legal = np.asarray([b.xyxy for stream_ in bank for b in stream_[s] if b.category==c]).reshape(-1,4)
            oldbest = iou_matrix(legal, others).max(axis=0,initial=0.)
            bounded = np.asarray([cap(a,g) for g in others])
            assert np.all((bounded>=0.) & (bounded<=1.+1e-12))
            for t in TH:
                oldgap = oldbest<t
                if np.any(oldgap & (bounded>=t)):
                    seen[t].add((s,c))
                elif np.any(oldgap):
                    excluded[t] += 1
    union = set.union(*seen.values())
    summary = describe(union,C,scenes,fold)
    eligible = [n for i,n in enumerate(C) if i not in (7,11) and summary["by_class"][n]["scenes"]>=5]
    checks = dict(image_classes_40=len(union)>=40, scenes_20=summary["scenes"]>=20, regular_classes_3=len(eligible)>=3)
    assert sum(status.values())==sum(map(len,req.values()))
    out = dict(protocol=FROZEN,execution_source=os.environ["FROZEN_SHA"],
        scope=dict(images=len(names),scenes=len(set(scenes.values())),gt=sum(map(len,gt.values())),
                   W0_rows=sum(map(len,ref.values())),fold_gt=totals),
        inputs=SOURCE,helpers=HELPERS,requests_sha256=seal,
        requests_total=sum(status.values()),seed_status=status,
        seed_status_by_class={n:by_class[i] for i,n in enumerate(C)},
        native_pool_rows=[sum(map(len,q.values())) for q in bank],
        union=summary,by_iou={str(t):describe(seen[t],C,scenes,fold) for t in TH},
        old_gap_but_no_geometric_opportunity={str(t):excluded[t] for t in TH},
        supported_regular_classes=eligible,checks=checks,
        decision="PASS_SIB0_PROPOSAL_ONLY" if all(checks.values()) else "STOP_SIB0",
        no_request_subset_from_gt=True, no_ap=True)
    print(out["decision"],summary["image_class"],summary["scenes"],eligible,write("sib0.result.json",out),flush=True)


if __name__ == "__main__":
    survey()
