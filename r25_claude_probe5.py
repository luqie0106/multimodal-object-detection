"""R25 Claude probe5 (tianxuan CPU): noise-floor / sign controls on V10 H600 via the frozen scorer. GT-free perturbations, scored once."""
import gzip, json, os, sys
from pathlib import Path
import numpy as np
os.chdir("C:/Users/96451/projects/mmd"); sys.path.insert(0, ".")
from e05_competition_eval import score_competition
from r24_data import read, unpack
truth = unpack(read("runs/cache/mmd-r24-v1/data/truth.json.gz"))
base = read("runs/val/mmd-r24-a/cases/A-Identity-s23/predictions.json.gz")
bgi = read("runs/val/mmd-r24-b/cases/B-GI-s23/predictions.json.gz")
def xy(r): return np.array([r[1]-r[3]/2, r[2]-r[4]/2, r[1]+r[3]/2, r[2]+r[4]/2])
def row(c, b, conf): return [c, (b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1], conf]
def variant(fn):
    out = {}
    for s in base:
        rows = []
        for i, (a, p) in enumerate(zip(base[s], bgi[s])):
            b = np.clip(fn(xy(a), xy(p), a, np.random.default_rng(hash((s, i)) % 2**32)), 0, 1)
            rows.append(row(a[0], b, a[5]))
        out[s] = rows
    return unpack(out)
def noise(sig):
    def f(a, p, r, g):
        wh = np.tile([a[2]-a[0], a[3]-a[1]], 2); return a+g.normal(0, sig, 4)*wh
    return f
res = {"identity": score_competition(truth, unpack(base))["mAP50-95"]}
res["B_GI_as_saved"] = score_competition(truth, unpack(bgi))["mAP50-95"]
res["B_GI_delta_x(-1)"] = score_competition(truth, variant(lambda a, p, r, g: a-(p-a)))["mAP50-95"]
res["B_GI_delta_x(3)_diagnostic_only"] = score_competition(truth, variant(lambda a, p, r, g: a+3*(p-a)))["mAP50-95"]
for sig in (.0004, .002, .01):
    res[f"gauss_sigma_{sig}"] = score_competition(truth, variant(noise(sig)))["mAP50-95"]
print("RESULT_JSON_BEGIN"); print(json.dumps({k: (v, round((v-res['identity'])*100, 4)) for k, v in res.items()})); print("RESULT_JSON_END")
