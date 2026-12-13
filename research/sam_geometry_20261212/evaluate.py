"""Stages C/D: pre-registered SAM coordinate strategies on frozen outputs (CPU only).

Stage C is the ECDet single model; stage D is the frozen final Top100 of the fixed
P2+ECDet2 and P13+ECDet2 pools (post-fusion coordinate correction). Class,
confidence, order, NMS, Top100, slot weights and quality heads are untouched; only
the coordinates of each frozen candidate change. Scoring uses the unified scorer and
the EB/EH paired scene bootstrap (600 draws, seed 20261207).

  python research/sam_geometry_20261212/evaluate.py --root /home/luqie/projects/mmd \
      --evidence runs/research/sam-geometry-20261212/evidence
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C

KEYS = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")


def arms(rows, evid, dims, stems, protocol):
    """{arm: {stem: [Box]}} plus how many candidates each rule moved."""
    params = protocol["strategies"]["S2"]
    out = {"S0": {s: rows[s] for s in stems}}
    moved = {}
    for name in ("S1", "S2"):
        pred, changed, shift = {}, 0, []
        for s in stems:
            pred[s], flag, delta = C.apply(rows[s], evid[s], dims[s], name, params)
            changed += int(flag.sum())
            shift.append(np.abs(delta[flag]).ravel())
        shift = np.concatenate(shift) if shift else np.zeros(0)
        out[name] = pred
        moved[name] = {"candidates_changed": changed, "candidates": sum(len(rows[s]) for s in stems),
                       "median_abs_edge_shift_px": float(np.median(shift)) if len(shift) else 0.0}
    return out, moved


def score_table(truth, dims, stems, pred, weights):
    """Unified metrics, the [1 + draws, 5] bootstrap table, and size-band AP; the kernels must agree."""
    import r38_r39_evaluate as E
    from e05_competition_eval import top_predictions
    from r4b_evaluate import rank_diagnostics
    from r9_validate_cpu import weighted_metrics
    gt = {s: truth[s] for s in stems}
    rows = {s: top_predictions(pred[s]) for s in stems}
    met = E.metrics(gt, rows)
    rank, counts, sizes = rank_diagnostics(gt, rows, dims)
    table = weighted_metrics(rank, counts, [np.ones(len(stems), np.int64), *weights])
    if np.max(np.abs(table[0] - [met[k] for k in KEYS])) > 1e-9:
        raise RuntimeError("Bootstrap kernel disagrees with the unified scorer")
    return met, table, {band: v["metrics"] for band, v in sizes.items()}


def paired(table, base):
    d = 100 * (table - base)
    return {k: {"delta_pp": float(d[0, j]), "ci95_pp": np.percentile(d[1:, j], [2.5, 97.5]).tolist(),
                "fraction_positive": float((d[1:, j] > 0).mean())} for j, k in enumerate(KEYS)}


def evaluate(manifest, truth, dims, scene, fold, sources, evid, protocol, *, ecdet_order=None):
    import r38_r39_evaluate as E
    report, predictions = {}, {}
    for name, rows in sources.items():
        # E05 breaks cross-image confidence ties by insertion order. ECDet was
        # scored in export order; pools in manifest order. Same order all arms.
        stems = ecdet_order if name == "ECDet" and ecdet_order is not None else manifest
        # Identical seeded scene draws, with columns indexed by this arm's stems.
        weights = C.scene_draws(stems, scene, protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
        rec = protocol["sources"][name]
        by_arm, moved = arms(rows, {s: evid[s][name] for s in stems}, dims, stems, protocol)
        scored = {arm: score_table(truth, dims, stems, pred, weights) for arm, pred in by_arm.items()}
        base_met, base_table, _ = scored["S0"]
        if abs(base_met["mAP50-95"] - rec["recorded_map50_95"]) > 1e-12:
            raise RuntimeError(f"Frozen {name} does not reproduce its recorded mAP50-95")
        result = {"recorded_map50_95": rec["recorded_map50_95"], "moved": moved, "arms": {}}
        for arm, (met, table, sizes) in scored.items():
            entry = {"metrics": {k: met[k] for k in KEYS}, "size_band_metrics": sizes,
                     "per_class_ap50_95": {c: v["AP50-95"] for c, v in met["per_class"].items()}}
            if arm != "S0":
                entry["paired"] = paired(table, base_table)
                entry["fold_delta_map_pp"] = []
                for f in range(5):
                    ss = [s for s in stems if fold[s] == f]
                    gt = {s: truth[s] for s in ss}
                    entry["fold_delta_map_pp"].append(100 * (E.metrics(gt, {s: by_arm[arm][s] for s in ss})["mAP50-95"]
                                                             - E.metrics(gt, {s: rows[s] for s in ss})["mAP50-95"]))
            result["arms"][arm] = entry
        report[name] = result
        predictions[name] = by_arm
    return report, predictions


def decide(report, protocol):
    g = protocol["gates"]["CD"]
    verdict = {}
    for arm in g["strategies"]:
        checks = {}
        for pool in g["pools"]:
            p = report[pool]["arms"][arm]["paired"]
            checks[pool] = {"map_point_positive": p["mAP50-95"]["delta_pp"] > 0,
                            "map_ci_lower_positive": p["mAP50-95"]["ci95_pp"][0] > 0,
                            "ap75_not_significantly_negative": p["AP75"]["ci95_pp"][1] >= 0}
        verdict[arm] = {"checks": checks, "escalate": all(all(c.values()) for c in checks.values())}
    escalate = [arm for arm, v in verdict.items() if v["escalate"]]
    return {"strategies": verdict, "escalate_to_owner": escalate,
            "decision": "report-to-owner" if escalate else "close",
            "note": "Escalation is a recommendation for an owner decision, not production approval."}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--diagnosis", type=Path, help="full-stage Stage B report (default: <evidence>/../diagnosis-full.json)")
    ap.add_argument("--out", type=Path, help="output directory (default: <evidence>/../strategies)")
    a = ap.parse_args()
    import r15_score as P
    import r38_r39_evaluate as E
    P.configure_cpu_environment()
    protocol = C.load_protocol()
    root = a.root.resolve()
    evidence = (a.evidence if a.evidence.is_absolute() else root / a.evidence).resolve()
    diagnosis = a.diagnosis or evidence.parent / "diagnosis-full.json"
    out = a.out or evidence.parent / "strategies"
    gate = json.loads(Path(diagnosis).read_text(encoding="utf-8"))["gate"]
    if gate.get("stage") != "B" or not gate.get("passed"):
        raise SystemExit("Stage B did not pass on full H600; stages C/D are not run (protocol stop rule).")
    spec, stems, _, dims, scene, fold = C.h600(root, protocol)
    if C.stage_stems(evidence, "full") != stems:
        raise SystemExit("Full-stage evidence must cover the 600 H600 images in manifest order.")
    gt = C.truth(root, spec, stems)
    sources = C.load_sources(root, protocol, stems)
    evid = {s: C.read_evidence(evidence, s, sources, dims[s]) for s in stems}
    rec = protocol["sources"]["ECDet"]
    ecdet_order = list(P.read(E.checked(root, rec))[rec["selector"]])
    report, predictions = evaluate(stems, gt, dims, scene, fold, sources, evid, protocol, ecdet_order=ecdet_order)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, by_arm in predictions.items():
        for arm in ("S1", "S2"):
            path = out / f"{name}-{arm}.json.gz"
            E.save_bank(path, by_arm[arm])
            files[f"{name}-{arm}"] = {"path": str(path), "sha256": C.sha(path)}
    verdict = decide(report, protocol)
    C.write_json(out / "report.json", {
        "sources": report, "verdict": verdict, "predictions": files,
        "bootstrap": protocol["bootstrap"], "stage_b_gate": gate,
        "identity": {"protocol_sha256": C.sha(C.PROTOCOL), "evaluate_sha256": C.sha(__file__),
                     "common_sha256": C.sha(C.HERE / "common.py"),
                     "evidence_config": json.loads((evidence / "config.json").read_text())},
        "limitations": "H600 only; historical H600 selection of the pools and shared scenes remain; "
                       "H600 pool gains have transferred to the leaderboard at 3-9% historically.",
        "exit_code": 0})
    print(json.dumps(verdict, default=str), flush=True)


if __name__ == "__main__":
    main()
