#!/usr/bin/env python3
"""Verify the strong-pool raw-missing denominator against existing stage metadata."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time


ROOT = Path("/home/luqie/projects/mmd")
STAGE = ROOT / "runs/ops/r45-strong-pool-20261207/attempt-01/results/V36/R45Best/stage_gt_quality.jsonl.gz"
THRESHOLDS = (0.50, 0.75, 0.90, 0.95)
EXPECTED_OLD_ABSENT = {"0.5": 13, "0.75": 254, "0.9": 1749, "0.95": 2887}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    started = time.monotonic()
    if digest(STAGE) != "0f4675e4d9d3b0df9b0bfda5492996458d098940e85859c9a306c05c3205dd22":
        raise ValueError("Unexpected frozen stage-quality SHA")
    counts = {str(t): {"raw_pool_missing": 0, "raw_missing_and_top100_added_miss": 0,
                       "raw_missing_but_top100_added_covers": 0} for t in THRESHOLDS}
    gt_count = image_count = 0
    with gzip.open(STAGE, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            image_count += 1
            classes = row["gt_classes"]
            q = row["quality"]
            raw_union = [max(float(a), float(b)) for a, b in zip(row["old_input_union"], row["r45_raw"])]
            final = [float(x) for x in q["top100_added"]]
            if not (len(classes) == len(raw_union) == len(final)):
                raise ValueError(f"GT alignment mismatch for {row['stem']}")
            gt_count += len(classes)
            for t in THRESHOLDS:
                c = counts[str(t)]
                for raw_iou, final_iou in zip(raw_union, final):
                    if raw_iou < t:
                        c["raw_pool_missing"] += 1
                        if final_iou < t:
                            c["raw_missing_and_top100_added_miss"] += 1
                        else:
                            c["raw_missing_but_top100_added_covers"] += 1
    if image_count != 600 or gt_count != 4028:
        raise ValueError(f"Expected H600 600 images/4028 GT; got {image_count}/{gt_count}")
    for key, expected in EXPECTED_OLD_ABSENT.items():
        if counts[key]["raw_missing_and_top100_added_miss"] != expected:
            raise ValueError(f"Old final-miss intersection changed at IoU {key}")
    receipt = {
        "schema": "mmd-r45-pool-missing-denominator-audit-v1",
        "scope": "Existing H600 stage-quality metadata only; no predictions, GT annotation, AP, inference, training, or Test1000 reads.",
        "source": {"path": str(STAGE), "bytes": STAGE.stat().st_size, "sha256": digest(STAGE)},
        "images": image_count,
        "gt": gt_count,
        "raw_pool_definition": "max(old_input_union, r45_raw), GT-wise same-class IoU",
        "final_stage_definition": "quality.top100_added, GT-wise same-class IoU after the saved added-pool top100 stage",
        "counts": counts,
        "formula": {
            "unconditional_raw_missing": "raw_pool < threshold",
            "historic_final_miss_intersection": "raw_pool < threshold AND top100_added < threshold",
            "raw_missing_but_final_covered": "raw_pool < threshold AND top100_added >= threshold"
        },
        "historic_triage_counts_match": True,
        "seconds": time.monotonic() - started
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "complete", "out": str(args.out), "images": image_count, "gt": gt_count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
