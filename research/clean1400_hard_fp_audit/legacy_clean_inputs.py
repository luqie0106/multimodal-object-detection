"""Pinned inputs for the independent Clean1400 study. No Test1000 or Full banks."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

BASE = Path("runs/research/clean1400-base-s0-20261218a/output")
ALIGN = Path("runs/research/align_next_p1_corrected_20261209")
TARGET = (4, 6, 8)
FLOOR = .05


def check(ok, why):
    if not ok:
        raise ValueError(why)


def verified(path, digest):
    data = Path(path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, str(path))
    return data


def read(path, digest):
    raw = verified(path, digest)
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def clean(root):
    predictions = read(root / BASE / "Clean1400-25.json.gz",
                       "3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4")
    check(len(predictions) == 600 and sum(map(len, predictions.values())) == 59973
          and max(map(len, predictions.values())) <= 100, "S0 scope")
    return predictions


def truth(root):
    return read(root / "runs/val/mmd-r9b/joint-v1/truth.json.gz",
                "3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d")["truth"]


def iou(a, b):
    x, y, w, h = a[1:5]
    X, Y, W, H = b[1:5]
    area = (max(0, min(x+w/2, X+W/2) - max(x-w/2, X-W/2))
            * max(0, min(y+h/2, Y+H/2) - max(y-h/2, Y-H/2)))
    return area / (w*h + W*H - area)


def norm_gt(record):
    w, h = record["width"], record["height"]
    for box in record["boxes"]:
        l, t, r, b = box["xyxy"]
        yield [box["class_id"], (l+r)/(2*w), (t+b)/(2*h), (r-l)/w, (b-t)/h]


def select(rows, labels):
    # At most one of each polarity per (image, class). No GT for inference.
    used = set()
    for idx in sorted(range(len(rows)), key=lambda i: -rows[i][5]):
        p = rows[idx]
        if p[0] not in TARGET or p[5] < FLOOR:
            continue
        if any(g[0] == p[0] and iou(p, g) >= .5 for g in labels):
            y = 1
        elif all(iou(p, g) < .1 for g in labels):
            y = -1
        else:
            continue
        if (p[0], y) not in used:
            used.add((p[0], y))
            yield idx, p, y


def training(root, holdout):
    records = read(root / ALIGN / "plan.json",
                   "8fbac5c75d662c69bbab4e2a407660a37a2eca0f4b451c14e5bc3a63f1583ac7")["records"]
    bank = read(root / "runs/research/r19-lf-e0-20261215a/inputs/B.json",
                "75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc")["rows"]
    plan = {r["stem"]: r for r in records}
    check(len(plan) == 1400 and len(bank) == 700 and bank.keys() <= plan.keys()
          and not plan.keys() & holdout.keys(), "B700 split")
    examples = [(s, i, p, y) for s in sorted(bank)
                for i, p, y in select(bank[s], list(norm_gt(plan[s])))]
    check(Counter((p[0], y) for _, _, p, y in examples) ==
          {(4, 1): 142, (4, -1): 439, (6, 1): 141, (6, -1): 261,
           (8, 1): 166, (8, -1): 454}, "B700 polarity counts")
    return examples


def query(predictions):
    return [(s, i, p, None) for s, rows in predictions.items() for i, p in enumerate(rows)
            if p[0] in TARGET and p[5] >= FLOOR]
