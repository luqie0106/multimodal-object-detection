"""Bounded CPU-only follow-up after R45's original formal scoring chain ends."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {"experiment_id": "spatial-query-budget-formal-followup-20261207",
               "started_at": datetime.now(timezone.utc).isoformat(),
               "formal_run": str(a.formal_run), "gpu_work": False,
               "formal_pipeline_modified": False, "state": "waiting-for-original-chain"}
    def save():
        target = a.output / "receipt.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2))
        temp.replace(target)
    save()
    stage = a.formal_run / "logs/current_stage.txt"
    while not stage.exists() or stage.read_text().strip() != "completed":
        last = a.formal_run / "logs/last_stage.exit_code.txt"
        if last.exists() and last.read_text().strip() not in ("", "0"):
            receipt.update(state="formal-chain-failed-no-diagnostic", exit_code=75)
            save()
            return 75
        if time.monotonic() - started > a.wait_seconds:
            receipt.update(state="wait-budget-expired", exit_code=75)
            save()
            return 75
        time.sleep(30)
    receipt.update(state="formal-chain-complete-running-cpu-diagnostics", jobs=[])
    save()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    for role in ("final", "best"):
        endpoint = a.formal_run / ("endpoint-" + role)
        if not endpoint.exists():
            receipt["jobs"].append({"role": role, "state": "not-exported"})
            continue
        formal_score = a.formal_run / ("evaluation-" + role) / "report.json"
        if not formal_score.exists() or json.loads(formal_score.read_text())["exit_code"] != 0:
            raise RuntimeError("Original formal scoring must finish before the query diagnostic")
        cmd = [sys.executable, "-B", str(ROOT / "research/spatial_query/diagnose.py"),
               "--candidates", str(endpoint / "candidates.json.gz"),
               "--output", str(a.output / role)]
        with (a.output / (role + ".stdout.log")).open("w") as stdout, (a.output / (role + ".stderr.log")).open("w") as stderr:
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, timeout=1200).returncode
        (a.output / (role + ".exit_code.txt")).write_text(str(code) + "\n")
        receipt["jobs"].append({"role": role, "argv": cmd, "exit_code": code})
        save()
        if code:
            receipt.update(state="diagnostic-failed", exit_code=code)
            save()
            return code
    receipt.update(state="complete", exit_code=0, ended_at=datetime.now(timezone.utc).isoformat())
    save()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--formal-run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--wait-seconds", type=int, default=36000)
    sys.exit(main(p.parse_args()))
