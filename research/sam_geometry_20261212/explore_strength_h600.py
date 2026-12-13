"""One post-G1 exploratory CPU replay, distinct from the unchanged G1 decision."""
from pathlib import Path
import os
import resource
import sys
import time

import common as C
import evaluate as G
import production_strength as S
import r15_score as P
import r38_r39_evaluate as E


def run(root, output):
    wall, cpu = time.perf_counter(), time.process_time()
    run_dir = root / "runs/research/sam-geometry-20261212"
    evidence = run_dir / "evidence"
    report = run_dir / "strategies/report.json"
    prior, p = P.read(report), C.load_protocol()
    if prior["identity"]["protocol_sha256"] != C.sha(C.PROTOCOL) or prior["exit_code"]:
        raise ValueError("wrong G1 baseline")
    spec, stems, _, dims, scene, fold = C.h600(root, p)
    truth = C.truth(root, spec, stems)
    splits = [[s for s in stems if fold[s] == f] for f in range(5)]
    weights = C.scene_draws(stems, scene, p["bootstrap"]["draws"], p["bootstrap"]["seed"])
    output.mkdir(parents=True, exist_ok=False)
    result = {"scope": "H600 frozen no-Full pools, exploratory after G1; not independent validation or leaderboard",
              "formula": "S0 + percent/100 * (frozen S2 - S0)", "g1_verdict_unchanged": prior["verdict"]["decision"],
              "source_sha256": C.sha(__file__), "inputs_sha256": {f.name: C.sha(f) for f in
              (report, C.PROTOCOL, Path(S.__file__), Path(G.__file__), Path(C.__file__))},
              "bootstrap": p["bootstrap"], "images": len(stems), "scenes": len(set(scene.values())),
              "items": sum(map(len, truth.values())), "fold_images": list(map(len, splits)), "pools": {}}
    for name in ("P2E2", "P13E2"):
        bank = C.load_source(root, p["sources"][name], stems)
        ev = {s: C.read_evidence(evidence, s, {name: bank}, dims[s])[name] for s in stems}
        reference = prior["sources"][name]["arms"]
        arms = result["pools"][name] = {}
        for level in S.LEVELS:
            pred = {s: S.interpolate(bank[s], ev[s], dims[s], p["strategies"]["S2"], level) for s in stems}
            rec = arms[level] = {}
            endpoint = {0: "S0", 100: "S2"}.get(level)
            if endpoint:
                src = p["sources"][name] if not level else prior["predictions"][name + "-S2"]
                if pred != E.unpack(P.read(E.checked(root, src))):
                    raise ValueError(f"{name} {level}: row identity changed")
                rec.update(endpoint_rows_exact=True, predictions_sha256=src["sha256"], path=src["path"])
            else:
                path = output / f"{name}-{level}.json.gz"
                E.save_bank(path, pred)
                rec.update(predictions_sha256=C.sha(path), path=str(path.relative_to(root)))
            if level == 100:
                # No need to refit, rerun a bootstrap or recompute the unchanged S2 aggregate.
                rec.update(metrics=reference["S2"]["metrics"], paired=reference["S2"]["paired"])
            else:
                met, table, _ = G.score_table(truth, dims, stems, pred, weights)
                rec["metrics"] = {k: met[k] for k in G.KEYS}
                if level == 0:
                    if rec["metrics"] != reference["S0"]["metrics"]:
                        raise ValueError("S0 score changed")
                    base = table
                else:
                    rec["paired"] = G.paired(table, base)
            scores = [E.metrics({s: truth[s] for s in ss}, {s: pred[s] for s in ss}) for ss in splits]
            if not level:
                original = scores
            rec["fold_delta_pp"] = {k: [100 * (v[k] - b[k]) for v, b in zip(scores, original)] for k in G.KEYS}
            if level == 100 and rec["fold_delta_pp"]["mAP50-95"] != reference["S2"]["fold_delta_map_pp"]:
                raise ValueError("S2 paired folds changed")
            print(name, level, rec["metrics"]["mAP50-95"], rec["fold_delta_pp"]["mAP50-95"], flush=True)
        del ev
    use = resource.getrusage(resource.RUSAGE_SELF)
    result["resources"] = {"cpu_s": time.process_time()-cpu, "wall_s": time.perf_counter()-wall,
                           "max_rss_KiB": use.ru_maxrss, "nice": os.nice(0), "cuda_visible": os.getenv("CUDA_VISIBLE_DEVICES")}
    result["exit_code"] = 0
    C.write_json(output / "summary.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
