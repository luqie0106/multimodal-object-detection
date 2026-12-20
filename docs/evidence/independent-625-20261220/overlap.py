"""Run python overlap.py > overlap.csv in a checkout with both archived commits."""
import csv
import subprocess
import sys
from collections import Counter
from io import BytesIO

import numpy as np

YOLO = "e3ab2a18798f88de0c51386740f520b7285ae07c:docs/evidence/yolo26m-p2-special-20261220/"
MAIN = "a02e5403962c6763da6282def9f69d8952cc1d89:docs/evidence/candidate-retention-20261220/"
POOLS = ["P13E2", "P2E2"]


def bank(name):
    blob = subprocess.check_output(["git", "show", YOLO + name + ".npz"])
    return np.load(BytesIO(blob))


def rows(name):
    data = subprocess.check_output(["git", "show", MAIN + name + ".csv"])
    return list(csv.DictReader(data.decode().splitlines()))


m = bank("native-gt-mask")
st, cl = m["stems"], m["class_id"]
keys = list(zip(st, cl))
ids = [f"H600-{i:04d}" for i in range(len(st))]
ledger = {r["gt_id"]: r for r in rows("p3-gt-iou75-ledger")}
assert len(ledger) == len(ids) == 4028
assert all(int(ledger[g]["category"]) == c for g, c in zip(ids, cl))
assert np.allclose(m["thresholds"], np.arange(50, 100, 5) / 100)
counts = Counter(st)


def hits(name):
    with bank(name) as b:
        order = [(s, j) for s in b["stems"] for j in range(counts[s])]
        assert order == list(zip(st, m["gt_index"]))
        return b["winners"] >= 0


a = [hits(pool + "-A") for pool in POOLS]
for mask, col in zip(a, ["A_P13_hit", "A_P2_hit"]):
    assert np.array_equal(mask[:, 5], [int(ledger[g][col]) for g in ids])
miss = ~(a[0] | a[1])
both = a[0] & a[1]
p, s = [m[t + "_e40_proposal"] for t in ["p2", "stock"]]
routes = {r["gt_id"]: r["full_cover_routes"].split(";") for r in rows("gt-iou75-native-top100")}
assert np.array_equal(p[:, 5] & miss[:, 5], ["YOLO_P2_E40" in routes.get(g, []) for g in ids])
g = np.array(["GUIDED_HARD" in routes.get(k, []) for k in ids])
code = p[:, 5] + 2 * s[:, 5] + 4 * g
n5 = np.array([len(routes.get(x, [])) for x in ids]) + s[:, 5]
h2 = np.array([int(ledger[k]["stock_E10_raw_same_class_cov75"]) for k in ids], bool)
known = np.array([int(ledger[k]["stock_E10_native_TP75"]) for k in ids], bool)
# A different GT of the same class and image, not a guaranteed inference-time exemplar.
kc = Counter(k for k, x in zip(keys, known) if x)
support = np.array([kc[k] > int(x) for k, x in zip(keys, known)])
other = ~np.isin(cl, [0, 2])
events = rows("observed-s0-winner-events-iou75")
single, joint = [], []
for pool in POOLS:
    gained = {r["gt_id"] for r in events if r["pool"] == pool and r["event"] == "gained"}
    single.append(np.array([k in gained for k in ids]))
    joint.append(hits("follow-" + pool + "-joint_e40"))

out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["iou", "group", "n", "small", "both_A_hit50", "both_A_miss50", "both_A_hit70",
              "classes", "images", "other_H2_TP75", "other_H2_TP75_excl_person_animal",
              "non_person_animal", "P_matched", "M_matched", "PMjoint_P13", "PMjoint_P2",
              "H2_raw75", "PMG_only_one_of_five", "any_single_gain_P13", "any_single_gain_P2",
              "unique5_any_gain_P13", "unique5_any_gain_P2"])
for j in [0, 5, 8, 9]:
    subsets = [("miss", miss[:, j]), ("P_or_M", miss[:, j] & (p[:, j] | s[:, j]))]
    if j == 5:
        for k in range(8):
            name = "".join(x for i, x in enumerate("PMG") if k >> i & 1) or "none"
            subsets.append((name, miss[:, j] & (code == k)))
        subsets.append(("PMG_union", miss[:, j] & (code > 0)))
        subsets.append(("M_outside_original4", miss[:, j] & s[:, j] & (n5 == 1)))
    for name, sel in subsets:
        row = [m["thresholds"][j], name, sel.sum(), m["small_letterbox_equiv_1024"][sel].sum(),
               both[sel, 0].sum(), miss[sel, 0].sum(), both[sel, 4].sum(), len(set(cl[sel])),
               len(set(st[sel])), support[sel].sum(), (other & support & sel).sum(), other[sel].sum()]
        row.extend(m[t + "_e40_matched"][sel, j].sum() for t in ["p2", "stock"])
        row.extend(x[sel, j].sum() for x in joint)
        if j == 5:
            row.extend([h2[sel].sum(), (sel & (n5 == 1) & (code > 0)).sum()])
            row.extend(x[sel].sum() for x in single)
            row.extend(x[sel & (n5 == 1) & (code > 0)].sum() for x in single)
        else:
            row.extend(["NA"] * 6)
        out.writerow(row)
