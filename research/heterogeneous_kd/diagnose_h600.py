"""Read-only GT-wise geometric opportunity audit; NEVER training supervision.

Uses existing H600 native candidates and the existing GT/IoU loader. No new
inference, fitting, fusion, AP scoring, thresholds search, or Test1000 reads.
GT-best matching is optimistic, permits duplicate use, and is not KD admission.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if socket.gethostname() != "luqie-TX-linux" or args.out.exists():
        raise RuntimeError("TX only; preserve existing outputs")
    import numpy as np
    root = Path("/home/luqie/projects/mmd")
    sys.path[:0] = [str(root), str(root/"runs/ops/spatial-edge-20261207/inputs/source")]
    import r15_score as P
    import r38_r39_evaluate as E
    from r9_cpu.util import same_class_iou
    from e05_competition_eval import validation_images, CLASSES
    started = time.monotonic()
    spec = P.read(root/"mmd_r38_r39_v16.json")
    stems = [p.stem for p in validation_images(E.checked(root, spec["manifest"]), root)]
    truth, dims = E.truth_inputs(root, spec, stems)
    assert len(stems) == 600 and sum(map(len, truth.values())) == 4028
    config = json.loads(args.inputs.read_text())
    assert set(config) == {"student", "teachers"} and 1 <= len(config["teachers"]) <= 3
    banks, identity, response_audit = {}, {}, {}
    for alias, item in [("student", config["student"]), *config["teachers"].items()]:
        path = root/item["path"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"Candidate identity mismatch: {alias}")
        # Explicit per-image stem requirement in the existing loader.
        loaded = P.read_candidate_rows(path, stems, max_rows=4000)
        if any(len(rows) > 300 for rows in loaded.values()):
            groups = 0
            for stem, rows in loaded.items():
                if len(rows) != 3600:
                    raise ValueError("Expanded LT cache must retain all 300x12 rows")
                for offset in range(0, 3600, 12):
                    group = rows[offset:offset+12]
                    if ([b.category for b in group] != list(range(12)) or
                            any(b.xywh != group[0].xywh for b in group)):
                        raise ValueError("LT sequential class-response group cannot be verified")
                    groups += 1
            response_audit[alias] = dict(images=len(stems), verified_instances=groups,
                                        representation="all 12 sigmoid probabilities and a shared clipped box per sequential native query group",
                                        source_contract_required=True, explicit_query_id_field=False,
                                        original_logits_retained=False, regression_distribution_retained=False,
                                        training_eligible=False, reason="H600 evaluation predictions are forbidden as training supervision")
            # R45 saves all 300x12 class rows. Compare matched native global
            # top300 budgets first, and report its expanded raw opportunity apart.
            banks[alias+"-allrows"] = loaded
            banks[alias] = {s:sorted(rows, key=lambda b:-b.confidence)[:300] for s,rows in loaded.items()}
        else:
            banks[alias] = loaded
        if set(banks[alias]) != set(stems):
            raise ValueError("H600 image set mismatch")
        identity[alias] = dict(item, actual_sha256=sha(path))
    # Existing cached raw-pool quality, not a rerun of fusion.
    stage_path = root/"runs/ops/r45-strong-pool-20261207/attempt-01/results/V36/R45Best/stage_gt_quality.jsonl.gz"
    if sha(stage_path) != "0f4675e4d9d3b0df9b0bfda5492996458d098940e85859c9a306c05c3205dd22":
        raise ValueError("Frozen V36 R45Best stage differs from main strong_pool_gap receipt")
    with gzip.open(stage_path, "rt") as stream:
        stages = {r["stem"]:r for r in map(json.loads, stream)}
    assert set(stages) == set(stems)
    rows = []
    for stem in stems:
        gt = truth[stem]
        assert stages[stem]["gt_classes"] == [g.category for g in gt]
        quality, residual = {}, {}
        for alias, bank in banks.items():
            predictions = bank[stem]
            iou = same_class_iou(gt, predictions)
            quality[alias] = iou.max(0) if len(predictions) else np.zeros(len(gt))
            best = iou.argmax(0) if len(predictions) else np.zeros(len(gt), int)
            residual[alias] = [None if not len(predictions) else
                               (np.asarray(predictions[best[j]].xyxy)-g.xyxy)/np.tile(g.xywh[2:], 2)
                               for j,g in enumerate(gt)]
        for j,g in enumerate(gt):
            size = (g.xywh[2]*dims[stem][0]*g.xywh[3]*dims[stem][1])**.5
            rows.append(dict(category=g.category, size="small" if size < 32 else "medium" if size < 96 else "large",
                             student=float(quality["student"][j]),
                             teacher={a:float(quality[a][j]) for a in config["teachers"]},
                             teacher_allrows={a:float(quality.get(a+"-allrows", quality[a])[j]) for a in config["teachers"]},
                             residual={a:None if residual[a][j] is None else residual[a][j].tolist() for a in banks},
                             pool=max(stages[stem]["old_input_union"][j], stages[stem]["r45_raw"][j])))
    result = dict(scope="H600 historical selected/shared-scene diagnostic; GT-best same-class native candidates, optimistic non-1:1, not AP, not Train1400 admission or training targets",
                  input_sha256=sha(args.inputs), sources=identity, stage_quality_sha256=sha(stage_path),
                  script_sha256=sha(__file__), thresholds={}, teacher_student={}, images=600, gt=4028,
                  native_query_class_budget=300, expanded_rows_reported_separately=True,
                  full_response_audit=response_audit,
                  dependency_sources={str(Path(m.__file__).relative_to(root)):sha(m.__file__) for m in (P,E)},
                  no_inference=True, no_training=True, no_AP_recomputation=True)
    for threshold in (.5, .75, .9, .95):
        result["thresholds"][str(threshold)] = {}
        for size in ("all", "small", "medium", "large"):
            group = rows if size == "all" else [r for r in rows if r["size"] == size]
            result["thresholds"][str(threshold)][size] = dict(
                gt=len(group), student_missing=sum(r["student"] < threshold for r in group),
                teacher_union_covers_student_missing=sum(r["student"] < threshold <= max(r["teacher"].values()) for r in group),
                both_missing=sum(max(r["student"], *r["teacher"].values()) < threshold for r in group),
                original_pool_missing=sum(r["pool"] < threshold for r in group),
                teacher_union_outside_original_pool=sum(r["pool"] < threshold <= max(r["teacher"].values()) for r in group))
            result["thresholds"][str(threshold)][size].update(
                expanded_teacher_union_covers_student_missing=sum(r["student"] < threshold <= max(r["teacher_allrows"].values()) for r in group),
                expanded_teacher_union_outside_original_pool=sum(r["pool"] < threshold <= max(r["teacher_allrows"].values()) for r in group))
    for alias in config["teachers"]:
        common = [r for r in rows if r["student"] >= .5 and r["teacher"][alias] >= .5]
        x = np.asarray([r["residual"]["student"] for r in common])
        y = np.asarray([r["residual"][alias] for r in common])
        result["teacher_student"][alias] = dict(
            matched_gt=len(common), better_by_0_02=sum(r["teacher"][alias] > r["student"]+.02 for r in rows),
            worse_by_0_02=sum(r["student"] > r["teacher"][alias]+.02 for r in rows),
            same_error_direction_fraction=float(np.mean((x*y).sum(-1) > 0)) if len(x) else None,
            normalized_edge_residual_pearson=[float(np.corrcoef(x[:,i], y[:,i])[0,1])
                                            if len(x)>1 and x[:,i].std()>0 and y[:,i].std()>0 else None for i in range(4)])
    result.update(seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status":"complete", "out":str(args.out), "seconds":result["seconds"]}))


if __name__ == "__main__":
    main()
