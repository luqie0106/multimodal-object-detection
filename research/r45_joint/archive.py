#!/usr/bin/env python3
"""Validate joint-result chains and archive only lightweight evidence on tx."""
import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt", type=Path)
    a = ap.parse_args()
    root = a.attempt.resolve()
    assert (root/"exit_code.txt").read_text().strip() == "0"
    assert (root/"postprocess.exit_code.txt").read_text().strip() == "0"
    assert json.loads((root/"results/stage-complete.json").read_text())["exit_code"] == 0
    groups = sorted(root.glob("results/*/*/result.json"))
    assert len(groups) == 22
    runner_sha = sha(root/"src/run.py")
    plan_sha = sha(root/"src/plan.json")
    artifacts = {}
    for p in groups:
        r = json.loads(p.read_text())
        ex = json.loads(p.with_name("exit_code.json").read_text())
        assert ex["exit_code"] == 0 and ex["result_sha256"] == sha(p)
        assert r["plan_sha256"] == plan_sha and r["code_sha256"]["runner"] == runner_sha
        assert r["prediction_sha256"] == sha(p.with_name("predictions.json.gz"))
    for directory in ("results", "src", "logs", "delivery"):
        for p in sorted((root/directory).rglob("*")):
            if p.is_file() and not (p.parent.name == "logs" and p.name.startswith("archive.")):
                artifacts[str(p.relative_to(root))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    d = {"schema": "mmd-r45-joint-archive-v1", "captured_utc": datetime.now(timezone.utc).isoformat(),
         "new_groups": 22, "reused_prior_groups": 12, "exit_code": 0, "postprocess_exit_code": 0,
         "attempt": str(root), "large_assets_retained_on_tx": True, "artifacts": artifacts}
    (root/"archive.json").write_text(json.dumps(d,indent=2)+"\n")
    small = list((root/"results").rglob("*.json")) + list((root/"delivery").glob("*"))
    small += [root/n for n in ("archive.json", "exit_code.txt", "postprocess.exit_code.txt")]
    with tarfile.open(root/"receipts.tar.gz", "w:gz") as tar:
        for p in small:
            if p.is_file() and p.suffix != ".gz":
                tar.add(p, arcname=str(p.relative_to(root)), recursive=False)
    print(json.dumps({"new_groups":22,"archive":str(root/"receipts.tar.gz"),
                      "bytes":(root/"receipts.tar.gz").stat().st_size}))


if __name__ == "__main__":
    main()
