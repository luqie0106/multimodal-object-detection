"""Round 9b H600 subview replay: fixed SAM33, frozen old Agree20, no fit."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
t = time.monotonic()
root = Path.cwd()
run = root / "runs/research/kiro-sam-n"
sys.path.insert(0, str(run / "src-n2/research/kiro/sam_next"))
import blend as B
C, _, V, R = B.modules(os.environ["SAMG1"])
import r15_score as P
import r38_r39_evaluate as E
from e05_competition_eval import top_predictions

P.configure_cpu_environment()
spec = {"intensity": 0.33, "groups": "global"}
aggregates = ("full_orig", "full_prompt", "full_flip", "tile_orig", "tile_prompt")
pairs = {
    "prompt_on_full": ("full_prompt", "full_orig"),
    "mirror_on_full": ("full_flip", "full_orig"),
    "tile_at_one_prompt": ("tile_orig", "full_orig"),
    "prompt_on_tile_with_full_fallback": ("tile_prompt", "tile_orig"),
    "tile_at_three_prompts": ("tile_prompt", "full_prompt"),
}
cfg = P.read(B.PROTOCOL)
protocol = C.load_protocol()
split, stems, _, dims, scene, fold = C.h600(root, protocol)
assert len(stems) == len(set(stems)) == 600
truth = C.truth(root, split, stems)
weights = C.scene_draws(stems, scene, cfg["bootstrap"]["draws"], cfg["bootstrap"]["seed"])
fold_stems = {f: [s for s in stems if fold[s] == f] for f in range(5)}
proxy = P.read(run / "scores/sam-agree-proxy.json")
prev = P.read(run / "n1-alt-all/report.json")
old_evidence = root / "runs/research/sam-geometry-20261212/evidence"
assert C.stage_stems(old_evidence, "full") == stems
agg_meta = {}
for arm in aggregates:
    ad = run / "aggregated" / arm
    assert C.stage_stems(ad, "full") == stems
    ac = P.read(ad / "config.json")
    assert ac["aggregation"] == arm
    agg_meta[arm] = {"members": ac["members"], "config_sha256": C.sha(ad / "config.json"),
                     "stage_sha256": C.sha(ad / "stage-full.json")}

def core(m):
    return {k: m[k] for k in B.KEYS}

def delta(a, b):
    return {k: 100 * (a[k] - b[k]) for k in B.KEYS}

report = {"scope": "H600 only, fixed geometry rule and old Agree20 scores; no fit/extraction",
          "images": len(stems), "scene_count": len(set(scene.values())),
          "fold_images": {f: len(val) for f, val in fold_stems.items()},
          "geometry": {**spec, "s2": R.S2}, "aggregations": agg_meta,
          "refs": {"old_REF": "original SAM-G1 geometry (+ original Agree20)",
                   "full_orig": "matched N2 full|orig control (+ original Agree20)"},
          "pairs": pairs, "sources": {},
          "identity": {"pinned_kiro": "3e6860b3d396e680fd736211190e5d7a279f0412",
                       "parent_main": "a0a8ba8a48762271b5757918bb939153d9b6cb98",
                       "blend_sha256": C.sha(B.__file__), "rule_sha256": C.sha(R.__file__),
                       "protocol_sha256": C.sha(B.PROTOCOL), "g1_protocol_sha256": C.sha(C.PROTOCOL),
                       "stems_sha256": hashlib.sha256("\n".join(stems).encode()).hexdigest(),
                       "stage_full_sha256": C.sha(run / "evidence-v2/stage-full.json"),
                       "script_sha256": C.sha(__file__)}}
for name in B.POOLS:
    rows = C.load_source(root, protocol["sources"][name], stems)
    bank_file = run / "scores" / (name + ".json.gz")
    bank = E.unpack(P.read(bank_file))
    bank_sha = C.sha(bank_file)
    assert set(bank) == set(stems) and bank_sha == prev["score_bank_sha256"][name]

    def geometry(cache):
        pred, changed = {}, 0
        for s in stems:
            ev = C.read_evidence(cache, s, {name: rows}, dims[s])[name]
            pred[s], flag = R.apply_rows(rows[s], ev, dims[s], spec)
            changed += int(flag.sum())
        return pred, changed

    old_geom, _ = geometry(old_evidence)
    maps, basis = B.score_maps(old_geom, rows, bank, stems)
    assert basis == "REF"

    def evaluate(p):
        m, table, _ = V.score_table(truth, dims, stems, p, weights)
        folds = {f: core(E.metrics({s: truth[s] for s in ss},
                                   {s: top_predictions(p[s]) for s in ss}))
                 for f, ss in fold_stems.items()}
        return core(m), table, folds

    bm, bt, bf = evaluate(bank)
    assert bm == proxy["pools"][name]["candidate"] == prev["sources"][name]["arms"]["REF"]["metrics"]
    m = {}
    for arm in aggregates:
        geo, moved = geometry(run / "aggregated" / arm)
        assert all(len(geo[s]) == len(rows[s]) == len(maps[s])
                   and all(a.category == b.category for a, b in zip(geo[s], rows[s])) for s in stems)
        pred = B.rescore(geo, maps)
        met, table, folds = evaluate(pred)
        m[arm] = met, table, folds, moved
        print(name, arm, met, flush=True)

    def comparison(a, b):
        return {"delta_pp": delta(a[0], b[0]), "scene_bootstrap": V.paired(a[1], b[1]),
                "fold_delta_pp": {f: delta(a[2][f], b[2][f]) for f in fold_stems}}

    report["sources"][name] = {
        "score_bank_sha256": bank_sha, "score_basis": basis, "candidate_rows": sum(map(len, bank.values())),
        "old_REF": {"metrics": bm, "fold_metrics": bf},
        "arms": {k: {"metrics": a[0], "fold_metrics": a[2], "s2_changed_rows": a[3],
                     "vs_old_REF": comparison(a, (bm, bt, bf)),
                     "vs_full_orig": comparison(a, m["full_orig"])} for k, a in m.items()},
        "paired_mechanism_contrasts": {k: comparison(m[a], m[b]) for k, (a, b) in pairs.items()},
    }
report["resources"] = {"wall_seconds": time.monotonic() - t, "cpu_seconds": time.process_time(),
                       "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       "gpu": 0, "exit_code": 0}
C.write_json(Path(sys.argv[1]), report)
