#!/usr/bin/env python3
"""Generate a small, reproducible static receipt for known teacher assets.

This intentionally reads only checked-in source receipts. It does not open
prediction arrays, checkpoints, Train/H600/Test images, or run detector code.
The live Train1400 cache inventory is a separate, read-only target-host step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit receipt: {args.output}")

    source_path = root / "research/r38_round8/production_sources.json"
    eval_path = root / "docs/evidence/r38_round8/r38_evaluation.json"
    sources = json.loads(source_path.read_text())
    evaluation = json.loads(eval_path.read_text())
    input_report = evaluation["input_report"]
    contract = input_report.get("candidate_contract") or input_report.get("inference")

    known = []
    checkpoints = sources.get("checkpoints", {})
    for key in ("A", "B", "B2LongFull", "R0Full", "R1Full", "R", "D", "F", "W", "R6", "R7", "XFinal", "R34", "C3", "Best", "Final"):
        item = checkpoints.get(key)
        if not isinstance(item, dict):
            continue
        known.append({
            "alias": key,
            "model": item.get("model"),
            "run": item.get("run"),
            "path": item.get("path"),
            "sha256": item.get("sha256"),
            "modality": item.get("modality"),
            "checkpoint_identity_only": True,
        })

    receipt: dict[str, Any] = {
        "schema": "mmd-heterogeneous-teacher-static-audit-v1",
        "scope": "checked-in receipts only; no prediction values, checkpoints, or image data read",
        "source_files": {
            str(source_path.relative_to(root)): sha256(source_path),
            str(eval_path.relative_to(root)): sha256(eval_path),
        },
        "known_r38_candidate": {
            "split": input_report.get("split"),
            "images": input_report.get("images"),
            "training_images": input_report.get("training_images"),
            "architecture": input_report.get("architecture"),
            "candidate_family": input_report.get("candidate_family"),
            "checkpoint_sha256": input_report.get("checkpoint_sha256"),
            "candidate_sha256": input_report.get("candidate_sha256"),
            "contract": contract,
            "source_receipt_sha256": evaluation.get("code_sha256"),
            "supervision_eligible": False,
            "reason": "The checked-in candidate receipt identifies the split as H600, not Train1400.",
        },
        "known_parent_identities": known,
        "live_train1400_cache_audit": {
            "status": "static_only",
            "reason": "This script reads checked-in receipts only. Live cache inventory is stored separately in teacher_tx_inventory.json.",
            "expected_fields": [
                "model/checkpoint/config identity and SHA256",
                "exact split and image manifest identity",
                "per-image prediction completeness and cache index SHA256",
                "class-response representation and shape",
                "query IDs and native box representation, if retained",
                "native regression distributions, if retained",
                "coordinate and score contract",
                "training overlap and whether outputs are in-sample",
            ],
        },
        "guardrails": {
            "h600_supervision": "forbidden",
            "test1000_supervision": "forbidden",
            "prediction_arrays_opened": False,
            "gpu_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "r38_split": input_report.get("split"), "parent_rows": len(known)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
