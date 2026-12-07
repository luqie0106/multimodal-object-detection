#!/usr/bin/env python3
"""Verify completed receipts and package small evidence only; run on tx."""
import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt", type=Path)
    a = ap.parse_args()
    root = a.attempt.resolve()
    assert (root / "exit_code.txt").read_text().strip() == "0"
    assert (root / "supplement.exit_code.txt").read_text().strip() == "0"
    records = sorted(root.glob("results/*/*/result.json"))
    assert len(records) == 12
    artifacts = {}
    for p in records:
        record = json.loads(p.read_text())
        receipt_path = p.with_name("exit_code.json")
        receipt = json.loads(receipt_path.read_text())
        assert receipt["exit_code"] == 0 and receipt["result_sha256"] == sha(p)
        pred = Path(record["prediction_path"])
        assert sha(pred) == record["prediction_sha256"]
        for f in p.parent.iterdir():
            if f.is_file():
                artifacts[str(f.relative_to(root))] = {"bytes": f.stat().st_size, "sha256": sha(f)}
    for p in sorted((root / "src").glob("*")) + sorted((root / "logs").glob("*")):
        if p.is_file() and not (p.parent.name == "logs" and p.name.startswith("archive.")):
            artifacts[str(p.relative_to(root))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    metadata = {"captured_utc": datetime.now(timezone.utc).isoformat(), "attempt": str(root),
                "exit_code": 0, "supplement_exit_code": 0, "completed_groups": 12,
                "large_assets_retained_on_tx": True, "artifacts": artifacts}
    (root / "archive.json").write_text(json.dumps(metadata, indent=2) + "\n")
    small = [p for p in (root / "results").rglob("*.json") if p.is_file()]
    small += [root / n for n in ("REPORT.md", "archive.json", "exit_code.txt", "supplement.exit_code.txt")]
    small += [p for p in root.glob("resource*.json") if p.is_file()]
    with tarfile.open(root / "receipts.tar.gz", "w:gz") as tar:
        for p in small:
            tar.add(p, arcname=str(p.relative_to(root)), recursive=False)
    print(json.dumps({"archive": str(root / "receipts.tar.gz"),
                      "bytes": (root / "receipts.tar.gz").stat().st_size, "groups": 12}))


if __name__ == "__main__":
    main()
