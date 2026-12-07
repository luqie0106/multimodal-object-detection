#!/usr/bin/env python3
"""Separate score-admitted R45 geometry from all-query geometric coverage, on tx."""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--prepare-only", action="store_true", help="prepare score-admitted GT qualities while fusion runs")
    a = ap.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("Run numeric diagnostics on tx Linux")
    import fcntl
    lock = (a.results / ".eligible.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    root = a.root.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Eval
    from postproc_eval import PRIMARY
    from r9_cpu.d2_rt_duplicates_lib import nms

    if not a.prepare_only:
        assert P.read(a.results / "complete.json")["exit_code"] == 0
    spec = P.read(root / "mmd_r38_r39_v16.json")
    stems = [p.stem for p in Eval.validation_images(Eval.checked(root, spec["manifest"]), root)]
    truth, _ = E.truth_inputs(root, spec, stems)
    out = {"scope": "H600; no fusion or AP recomputation; existing stage GT qualities reused",
           "threshold": float(PRIMARY), "source_sha256": P.sha(Path(__file__).resolve()),
           "definition": "R45 source rows admitted to WBF (confidence >= skip_box_thr) then NMS70; "
           "unique relative to the stored full old-input union. This is a conservative unique-coverage reference; "
           "subthreshold old rows remain in the reference. Stage retention is GT coverage, not candidate lineage.",
           "groups": {}}
    cache_path = a.results / "eligible_inputs.json.gz"
    cache = P.read(cache_path) if cache_path.is_file() else {}
    prepared = {}
    for label, dirname in (("R45Final", "endpoint-final"), ("R45Best", "endpoint-best")):
        endpoint = Path("/mnt/mmdtraining/r45-large-1616-01") / dirname
        report = P.read(endpoint / "report.json")
        pin = {"candidate_sha256": P.sha(endpoint / "candidates.json.gz"),
               "report_sha256": P.sha(endpoint / "report.json"), "source_sha256": P.sha(Path(__file__).resolve()),
               "threshold": float(PRIMARY), "manifest_sha256": P.sha(Eval.checked(root, spec["manifest"]))}
        assert pin["candidate_sha256"] == report["candidate_sha256"]
        saved = cache.get(label, {})
        if saved.get("pin") == pin and list(saved.get("quality", {})) == stems:
            counts, q = saved["source_rows"], saved["quality"]
        else:
            report, raw = Eval.validate_candidate(endpoint / "candidates.json.gz", endpoint / "report.json", stems)
            counts = {"raw_rows": sum(map(len, raw.values())), "source_admitted_rows": 0, "admitted_nms70_rows": 0}
            q = {}
            for stem in stems:
                eligible = [b for b in raw[stem] if b.confidence >= float(PRIMARY)]
                rows = nms(eligible, .7)
                counts["source_admitted_rows"] += len(eligible)
                counts["admitted_nms70_rows"] += len(rows)
                q[stem] = [float(x) for x in E.quality(truth[stem], rows)]
            del raw
        prepared[label] = {"pin": pin, "source_rows": counts, "quality": q}
        if a.prepare_only:
            continue
        for version in ("V35", "V36", "V37", "V38"):
            p = a.results / version / label / "stage_gt_quality.jsonl.gz"
            group = {"candidate_sha256": report["candidate_sha256"], "source_rows": counts,
                     "stage_quality_sha256": P.sha(p), "by_iou": {}}
            with gzip.open(p, "rt") as f:
                records = [json.loads(line) for line in f]
            assert [r["stem"] for r in records] == stems
            for t in (.5, .75, .9, .95):
                c = {"admitted_nms_unique": 0, "wbf_added": 0, "pool_added": 0,
                     "quality_nms_pre_top100_added": 0, "top100_added": 0}
                for row in records:
                    s = row["stem"]
                    for j, old in enumerate(row["old_input_union"]):
                        if old < t and q[s][j] >= t:
                            c["admitted_nms_unique"] += 1
                            for stage in list(c)[1:]:
                                c[stage] += int(row["quality"][stage][j] >= t)
                group["by_iou"][f"{t:.2f}"] = c
            out["groups"][f"{version}/{label}"] = group
    cache_path.write_bytes(gzip.compress(json.dumps(prepared, allow_nan=False).encode(), mtime=0))
    if a.prepare_only:
        print("score-admitted input qualities prepared; no fusion or AP recomputation", flush=True)
        return
    P.write(a.results / "eligible_coverage.json", out)
    print("score-admitted coverage diagnostic complete", flush=True)


if __name__ == "__main__":
    main()
