"""Score one RPSB-v2 arm on H600 (CPU): own modes vs references with scene bootstrap (same draws as the other H600 studies:
seed 20261207, 600 draws). Pairs: real vs (RGB-only continuation C0, original-structure B0, Final60 RGB-only, C3 Final100)
and, for bridge arms, real vs off / zero_keepmask / shuffle_keepmask. No Test1000."""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(a):
    root = a.root.resolve(strict=True)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "runs/ops/spatial-edge-20261207/inputs/source")]
    sys.dont_write_bytecode = True
    import numpy as np
    import r15_score as P
    import r38_r39_evaluate as E
    from dfine_bootstrap import Prepared
    from postproc_eval import submit
    from r9_cpu.d2_rt_duplicates_lib import nms
    from research.r45 import evaluate as Eval

    t0 = time.monotonic()
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    folds = P.read(Eval.checked(root, spec["folds"]))["folds"]
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    truth, _ = E.truth_inputs(root, spec, stems)

    def read_bank(path):
        raw = P.read(path)
        if a.smoke:
            raw = {s: raw.get(s, []) for s in stems}
        if set(raw) != set(stems):
            raise ValueError(f"{path}: stems differ from H600")
        bank = E.unpack({s: raw[s] for s in stems})
        return {s: bank[s] for s in stems}

    banks, sha = {}, {}
    for mode_dir in sorted(p for p in a.exports.iterdir() if (p / "candidates.json.gz").is_file()):
        k = f"{a.arm}_{mode_dir.name}"
        banks[k], sha[k] = read_bank(mode_dir / "candidates.json.gz"), P.sha(mode_dir / "candidates.json.gz")
    for ref in a.ref:
        name, path = ref.split("=", 1)
        banks[name], sha[name] = read_bank(Path(path)), P.sha(Path(path))
    c3 = {"name": "C3", "path": "runs/ops/r38-c3/endpoint/candidates.json.gz",
          "sha256": "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"}
    banks["c3_final100"], sha["c3_final100"] = Eval.load_bank(root, c3, stems), c3["sha256"]

    arms = {}
    for name, bank in banks.items():
        arms[f"{name}/raw"] = {s: submit(bank[s], 0) for s in stems}
        arms[f"{name}/nms70"] = {s: submit(nms(bank[s], .7), 0) for s in stems}
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    draws = np.random.default_rng(20261207).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=600)[:, sid]
    ones = np.ones(len(stems), np.int64)
    idx = {"AP50": 0, "AP75": 5, "AP90": 8, "AP95": 9}
    prep = {k: Prepared(v, truth, stems) for k, v in arms.items()}
    point = {k: p.evaluate(ones) for k, p in prep.items()}
    dv = {k: np.array([p.evaluate(d) for d in draws]) for k, p in prep.items()}
    met = {k: E.metrics(truth, v) for k, v in arms.items()}

    def stat(x, y, key):
        f = (lambda v: v.mean(1)) if key == "mAP50-95" else (lambda v, i=idx[key]: v[:, i])
        pf = (lambda v: v.mean()) if key == "mAP50-95" else (lambda v, i=idx[key]: v[i])
        lo, hi = np.percentile(100 * (f(dv[x]) - f(dv[y])), [2.5, 97.5])
        return {"delta_pp": 100 * float(pf(point[x]) - pf(point[y])), "ci95_pp": [float(lo), float(hi)]}

    real = f"{a.arm}_real"
    pairs = [(real, r) for r in [x.split("=")[0] for x in a.ref] + ["c3_final100"]]
    if f"{a.arm}_off" in banks:
        pairs += [(real, f"{a.arm}_{m}") for m in ("off", "zero_keepmask", "shuffle_keepmask")]
    out = {"schema": "mmd-rpsb-v2-h600-score-v1", "arm": a.arm, "smoke": bool(a.smoke), "scope": "H600 single model; CPU; no Test1000",
           "bootstrap": {"scenes": len(scenes), "draws": 600, "seed": 20261207}, "bank_sha256": sha,
           "metrics": {k: {m: met[k][m] for m in P.KEYS} for k in arms}, "pairs": {}}
    for kind in ("raw", "nms70"):
        for x, y in pairs:
            out["pairs"][f"{x}-{y}/{kind}"] = {k: stat(f"{x}/{kind}", f"{y}/{kind}", k) for k in ("mAP50-95", *idx)}
    out["seconds"] = time.monotonic() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for k, v in out["pairs"].items():
        m = v["mAP50-95"]
        print(f"{k:60s} {m['delta_pp']:+.3f} [{m['ci95_pp'][0]:+.2f},{m['ci95_pp'][1]:+.2f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--exports", type=Path, required=True)
    ap.add_argument("--ref", action="append", default=[], help="name=path/to/candidates.json.gz (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
