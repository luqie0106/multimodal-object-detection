"""Compare fixed 300-row query budgets from an existing R45 all-class export.

No inference and no changes to the formal export. Original query IDs are only
recoverable when all 300 complete query-major blocks survive; otherwise fail.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import platform
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def budgets(rows):
    if len(rows) != 3600:
        raise ValueError("Cannot recover original query IDs after geometry filtering; require exactly 3600 rows")
    winners = []
    for query in range(300):
        block = rows[12 * query:12 * (query + 1)]
        if [r[0] for r in block] != list(range(12)):
            raise ValueError("Not a complete query-major, class-ascending R45 export")
        if any(r[1:5] != block[0][1:5] for r in block):
            raise ValueError("Query block contains different geometry")
        for row in block:
            if len(row) != 6 or not all(math.isfinite(v) for v in row):
                raise ValueError("Nonfinite or invalid row")
        winners.append(max(range(12 * query, 12 * query + 12), key=lambda i: rows[i][5]))
    original = sorted(range(3600), key=lambda i: -rows[i][5])[:300]
    # There are exactly 300 valid queries: reserving one row per query fills
    # the entire budget. The documented fill-by-score stage is thus empty.
    prioritized = sorted(winners, key=lambda i: -rows[i][5])
    return original, prioritized


def main(args):
    import r15_score as P
    import r38_r39_evaluate as E
    from e05_competition_eval import Box

    start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = P.read(args.candidates.parent / "report.json")
    sha = hashlib.sha256(args.candidates.read_bytes()).hexdigest()
    if sha != report["candidate_sha256"]:
        raise ValueError("Candidate SHA mismatch")
    contract = report["candidate_contract"]
    if (contract.get("queries") != 300 or contract.get("classes_per_query") != 12
            or contract.get("topk") is not None or contract.get("nms") is not False
            or report["raw_pairs_per_image"] != 3600):
        raise ValueError("Expected native all-class R45 query export")
    raw = P.read(args.candidates)
    if list(raw) != report["image_stems"]:
        raise ValueError("Candidate/report order differs")
    spec = P.read(ROOT / "mmd_r38_r39_v16.json")
    # Use the established portable resolver and preserve the source SHA.
    from research.r45.evaluate import checked
    truth_raw = P.read(checked(ROOT, spec["truth"]))
    for key in spec["truth"].get("selector", "").split("."):
        if key:
            truth_raw = truth_raw[key]
    truth = E.unpack({s: truth_raw[s] for s in raw})
    banks = {"original300": {}, "query_first300": {}}
    provenance = {}
    coverage = {str(t): {"rescued_gt": 0, "lost_gt": 0, "top100_rescued_gt": 0, "top100_lost_gt": 0} for t in (.5, .75, .9, .95)}
    for stem, rows in raw.items():
        a, b = budgets(rows)
        for name, indices in zip(banks, (a, b)):
            banks[name][stem] = [Box(int(rows[i][0]), tuple(rows[i][1:5]), rows[i][5]) for i in indices]
        provenance[stem] = {"original_unique_queries": len({i // 12 for i in a}),
                            "query_first_unique_queries": len({i // 12 for i in b}),
                            "original_query_class": [[i // 12, rows[i][0]] for i in a],
                            "query_first_query_class": [[i // 12, rows[i][0]] for i in b]}
        for top in (300, 100):
            qa, qb = [E.quality(truth[stem], banks[name][stem][:top]) for name in banks]
            for t in (.5, .75, .9, .95):
                prefix = "top100_" if top == 100 else ""
                coverage[str(t)][prefix + "rescued_gt"] += int(((qa < t) & (qb >= t)).sum())
                coverage[str(t)][prefix + "lost_gt"] += int(((qa >= t) & (qb < t)).sum())
    args.output.mkdir(parents=True)
    for name, bank in banks.items():
        E.save_bank(args.output / (name + ".json.gz"), bank)
    (args.output / "query_ids.json.gz").write_bytes(gzip.compress(json.dumps(provenance).encode(), mtime=0))
    result = dict(experiment_id="spatial-query-budget-20261207", exit_code=0,
                  started_at=started_at, ended_at=datetime.now(timezone.utc).isoformat(),
                  environment={"host": socket.gethostname(), "platform": platform.platform(),
                               "python": sys.version, "cuda_used": False},
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  checkpoint_sha256=report["checkpoint_sha256"],
                  candidate_report_sha256=P.sha(args.candidates.parent / "report.json"),
                  split=report["split"], checkpoint_step=report.get("checkpoint_step"),
                  query_identity={"explicit_query_id_field": False,
                                  "method": "complete query-major export array ordinal, verified 300 blocks of classes 0..11 and identical geometry",
                                  "incomplete_exports": "rejected; discarded query information cannot be reconstructed"},
                  candidate_sha256=sha, exporter_sha256=P.sha(ROOT / "research/r45/runtime.py"),
                  source_sha256=P.sha(__file__), images=len(raw), argv=sys.argv,
                  metrics={name: E.metrics(truth, bank) for name, bank in banks.items()},
                  coverage=coverage, seconds=time.monotonic()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  limits=["Metrics apply the contest top100 after each 300-row budget.",
                          "GT coverage is independent max same-class IoU, not one-to-one recall.",
                          "Lost coverage includes correct secondary classes; individual secondary-row causal attribution is not claimed.",
                          "Frozen strong-pool scoring remains separate; these files preserve formal-export bytes."])
    (args.output / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
