#!/usr/bin/env python3
"""Run the fixed H600 pool score while guarding R45 training resources."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tail_updates(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 300_000))
        rows = stream.read().splitlines()
    result = []
    for row in rows:
        try:
            value = json.loads(row)
            if value.get("seconds_since_previous_update", 0) > 0:
                result.append(value)
        except (ValueError, UnicodeDecodeError):
            continue
    return result[-32:]


def available_kib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def group_rss_kib(pgid: int) -> int:
    total = 0
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) != pgid:
                continue
            for line in (proc / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1])
                    break
        except (OSError, ValueError, IndexError):
            continue
    return total


def training_active(stage_file: Path) -> bool:
    stage = stage_file.read_text().strip() if stage_file.is_file() else "missing"
    service = subprocess.run(
        ["systemctl", "is-active", "--quiet", "mmd-r45-nvme.service"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0
    return stage == "train" and service


def stop_child(child: subprocess.Popen, sig: int = signal.SIGTERM) -> int:
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGCONT)
            os.killpg(child.pid, sig)
            return child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            return child.wait()
        except ProcessLookupError:
            return child.wait()
    return child.returncode


def main(args: argparse.Namespace) -> int:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This supervisor runs on Tianxuan Linux only")
    root = args.root.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root / "runs/ops"):
        raise ValueError("Output must remain under runs/ops")
    output.mkdir(parents=True, exist_ok=False)
    updates = Path(args.updates).resolve(strict=True)
    stage_file = Path(args.stage_file).resolve(strict=True)
    if not training_active(stage_file):
        raise RuntimeError("R45 is not in active formal training")
    baseline_rows = tail_updates(updates)
    if len(baseline_rows) < 8:
        raise RuntimeError("Need at least 8 recent R45 updates for a baseline")
    baseline = statistics.median(r["seconds_since_previous_update"]
                                 for r in baseline_rows[-16:])
    start_step = baseline_rows[-1]["step"]
    mem = available_kib()
    if mem < 3_584 * 1024:
        raise RuntimeError("Available memory is below 3.5 GiB before launch")
    atomic_json(output / "preflight.json", {
        "r45_service": "mmd-r45-nvme.service",
        "r45_stage": stage_file.read_text().strip(),
        "r45_update_file": str(updates),
        "baseline_median_seconds": baseline,
        "baseline_start_step": start_step,
        "baseline_updates": [{"step": r["step"],
                              "seconds_since_previous_update": r["seconds_since_previous_update"]}
                             for r in baseline_rows[-16:]],
        "memory_available_kib": mem,
        "cpu_affinity": [6],
        "numeric_threads": 1,
        "nice": 19,
        "memory_max_kib": 3 * 1024 * 1024,
        "exit_code": 0,
    })

    stdout = (output / "stdout.log").open("w", buffering=1)
    stderr = (output / "stderr.log").open("w", buffering=1)
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    # Preserve the venv entrypoint path. Resolving this symlink bypasses its
    # adjacent pyvenv.cfg and silently selects the bare Miniconda base Python.
    python_path = args.python.absolute()
    if not python_path.is_file():
        raise FileNotFoundError(f"Scoring interpreter missing: {python_path}")
    probe_code = ("import sys,joblib,numpy,sklearn,scipy,ensemble_boxes,threadpoolctl;"
                  "print(sys.executable)")
    probe = subprocess.run([str(python_path), "-B", "-c", probe_code],
                           cwd=root, env=env, capture_output=True, text=True)
    atomic_json(output / "interpreter-preflight.json", {
        "executable_argument": str(python_path),
        "stdout": probe.stdout.strip(),
        "stderr": probe.stderr.strip(),
        "exit_code": probe.returncode,
        "modules": ["joblib", "numpy", "sklearn", "scipy", "ensemble_boxes", "threadpoolctl"],
    })
    if probe.returncode:
        raise RuntimeError("Scoring interpreter package preflight failed")
    cmd = ["taskset", "-c", "6", "nice", "-n", "19", "ionice", "-c", "3",
           str(python_path), "-B",
           str((root / "research/spatial_rgbir_pool/score_frozen_pools.py").resolve()),
           "--root", str(root), "--output", str(output / "score"),
           "--versions", args.versions]
    atomic_json(output / "launch.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                cwd=root, text=True).strip(),
        "command": cmd,
        "versions": args.versions.split(","),
        "cpu_affinity": [6],
        "numeric_threads": 1,
        "nice": 19,
        "ionice_class": 3,
        "memory_max_kib": 3 * 1024 * 1024,
    })
    child = subprocess.Popen(cmd, cwd=root, env=env, stdout=stdout, stderr=stderr,
                             start_new_session=True)
    start = time.monotonic()
    pressure_since = None
    last_progress_step = start_step
    stable_samples = 0
    reason = None
    (output / "pid.txt").write_text(str(child.pid) + "\n")

    def request_stop(signum, _frame):
        nonlocal reason
        reason = f"supervisor_signal_{signum}"
        stop_child(child)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while child.poll() is None:
            time.sleep(10)
            now = time.monotonic()
            rows = tail_updates(updates)
            new_rows = [r for r in rows if r.get("step", 0) > start_step]
            recent = new_rows[-5:]
            med = (statistics.median(r["seconds_since_previous_update"] for r in recent)
                   if len(recent) >= 5 else None)
            mem = available_kib()
            stale = now - updates.stat().st_mtime > max(180, baseline * 5)
            active = training_active(stage_file)
            own_rss = group_rss_kib(child.pid)
            unsafe = (not active or mem < 3_584 * 1024 or stale or
                      (med is not None and med > baseline * 1.05))
            if unsafe:
                if pressure_since is None:
                    pressure_since = now
                stable_samples = 0
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGSTOP)
                reason = ("r45_left_training" if not active else
                          "low_memavailable" if mem < 3_584 * 1024 else
                          "r45_update_log_stale" if stale else "r45_update_slowdown")
            elif pressure_since is not None:
                healthy = mem > 5 * 1024 * 1024 and med is not None and med <= baseline * 1.03
                stable_samples = stable_samples + 1 if healthy else 0
                if stable_samples >= 6:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGCONT)
                    pressure_since = None
                    stable_samples = 0
                    reason = None
            else:
                last_progress_step = max(last_progress_step,
                                         new_rows[-1]["step"] if new_rows else last_progress_step)

            sample = {
                "elapsed_seconds": now - start,
                "r45_active_training": active,
                "r45_step": new_rows[-1]["step"] if new_rows else last_progress_step,
                "r45_recent_update_median_seconds": med,
                "r45_baseline_median_seconds": baseline,
                "memory_available_kib": mem,
                "own_process_group_rss_kib": own_rss,
                "paused_for_pressure": pressure_since is not None,
                "pause_reason": reason,
                "stable_recovery_samples": stable_samples,
            }
            with (output / "monitor.jsonl").open("a") as log:
                log.write(json.dumps(sample, allow_nan=False) + "\n")
            if pressure_since is not None and now - pressure_since >= 900:
                reason = "resource_pressure_persisted_15_minutes"
                stop_child(child)
            if not active:
                stop_child(child)
            if own_rss > 3 * 1024 * 1024:
                reason = "own_process_group_rss_over_3gib"
                stop_child(child)
    except BaseException:
        if child.poll() is None:
            stop_child(child)
        raise
    finally:
        stdout.close()
        stderr.close()

    exit_code = child.returncode
    (output / "exit_code.txt").write_text(f"{exit_code}\n")
    atomic_json(output / "supervisor-exit.json", {
        "exit_code": exit_code,
        "stop_reason": reason,
        "elapsed_seconds": time.monotonic() - start,
        "final_r45_stage": stage_file.read_text().strip(),
        "r45_active_training": training_active(stage_file),
        "memory_available_kib": available_kib(),
    })
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", required=True)
    parser.add_argument("--stage-file", required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--versions", default="V36,V37,V35,V38")
    raise SystemExit(main(parser.parse_args()))
