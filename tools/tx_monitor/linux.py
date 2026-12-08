"""Read-only Linux R45 telemetry using the existing TX-Monitor wire contract."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request

ENDPOINT = "https://tx-monitor.luchenrui007.workers.dev/status"
HOME = Path.home() / ".local/state/tx-monitor"
CONFIG = Path.home() / ".config/tx-monitor/config.json"
TOKEN = Path.home() / ".config/tx-monitor/write-token"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def read(path, limit=65536):
    if not path.is_file() or path.stat().st_size > limit:
        return {}
    return json.loads(path.read_bytes())


def tail_rows(path):
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32768))
        partial = stream.tell() > 0
        lines = stream.read(32768).splitlines()
    if partial:
        lines = lines[1:]
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeError):
            pass
    return rows


def utc(timestamp=None):
    return datetime.fromtimestamp(timestamp or time.time(), timezone.utc).isoformat().replace("+00:00", "Z")


def safe_label(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) else None


def collect_pipeline(config, sample, runner):
    """Generic serial-pipeline mode: a systemd unit plus the status.json its orchestrator rewrites every <=120 s."""
    unit = config.get("unit", "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.service", unit):
        raise ValueError("invalid unit")
    scope = config.get("unit_scope", "user")
    if scope not in ("system", "user"):
        raise ValueError("invalid unit_scope")
    command = ["systemctl"] + (["--user"] if scope == "user" else [])
    try:
        raw = runner(command + ["show", unit, "-p", "LoadState", "-p", "ActiveState", "-p", "ExecMainStatus"], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        sample["reason"] = "unit_query_failed"
        return sample
    state = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
    if state.get("LoadState") != "loaded":
        sample["reason"] = "unit_not_loaded"
        return sample
    path = Path(config["status_file"])
    doc = read(path)
    active = state.get("ActiveState") in ("active", "activating")
    sample.update(task_name=safe_label(unit.removesuffix(".service")), experiment=safe_label(doc.get("experiment")),
                  task_scope="explicit_systemd_unit", stage=safe_label(doc.get("stage")))
    status = doc.get("status") if doc.get("status") in ("training", "inference", "evaluating", "running", "idle", "failed", "completed") else "unknown"
    stamp = doc.get("unix") if isinstance(doc.get("unix"), (int, float)) else None
    fresh = stamp is not None and time.time() - stamp <= 900
    reason = re.sub(r"[^A-Za-z0-9_.-]", "_", str(doc.get("reason") or ""))[:120] or None
    if active:
        if not fresh:
            status, reason = "unknown", "status_stale"
    elif state.get("ActiveState") == "failed":
        status, reason = "failed", reason or "systemd_failed"
        sample["exit_code"] = int(state.get("ExecMainStatus", 1))
    elif status not in ("completed", "failed"):
        status, reason = "idle", "unit_inactive"
    sample.update(status=status)
    if reason:
        sample["reason"] = reason
    if isinstance(doc.get("exit_code"), int) and "exit_code" not in sample:
        sample["exit_code"] = doc["exit_code"]
    n, total = doc.get("optimizer_steps"), doc.get("total_steps")
    if isinstance(n, int) and isinstance(total, int) and 0 < total and 0 <= n <= total:
        sample.update(optimizer_steps=n, progress_percent=100 * n / total, progress_basis="optimizer_updates",
                      progress_at=utc(stamp), progress_freshness="fresh" if fresh else "stale")
        if isinstance(doc.get("loss"), (int, float)) and math.isfinite(doc["loss"]):
            sample.update(loss=doc["loss"], loss_basis="last_update_of_current_stage")
    return sample


def collect(config, runner=subprocess.check_output):
    sample = {"status": "unknown", "sampled_at": utc(), "gpu_scope": "host_device_0",
              "gpu_task_attribution": "unknown"}
    try:
        gpu = runner(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw",
                      "--format=csv,noheader,nounits"], text=True, timeout=10)
        for key, value in zip(("gpu_util", "gpu_temp", "vram_used_mb", "vram_total_mb", "gpu_power_w"), gpu.strip().split(",")):
            try:
                number = float(value)
                sample[key] = number if math.isfinite(number) else None
            except ValueError:
                sample[key] = None
    except (OSError, subprocess.SubprocessError):
        sample["reason"] = "gpu_query_failed"
    if config.get("status_file"):
        return collect_pipeline(config, sample, runner)
    if not config.get("run_dir"):
        sample["reason"] = "config_missing"
        return sample
    run = Path(config["run_dir"])
    unit = config.get("unit", "mmd-r45.service")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.service", unit):
        raise ValueError("invalid unit")
    scope = config.get("unit_scope", "user")
    if scope not in ("system", "user"):
        raise ValueError("invalid unit_scope")
    command = ["systemctl"] + (["--user"] if scope == "user" else [])
    try:
        raw = runner(command + ["show", unit, "-p", "LoadState", "-p", "ActiveState", "-p", "ExecMainStatus"], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        sample["reason"] = "unit_query_failed"
        return sample
    state = dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)
    if state.get("LoadState") != "loaded":
        sample["reason"] = "unit_not_loaded"
        return sample
    active = state.get("ActiveState") in ("active", "activating")
    formal = run / "formal"
    request = read(formal / "request.json")
    pause = read(formal / "pause_complete.json")
    total = request.get("steps")
    if total != 6300 or request.get("gradient_accumulation_steps") != 16:
        sample["reason"] = "request_unknown"
        return sample
    sample.update(task_name=safe_label(unit.removesuffix(".service")), experiment=safe_label(run.name),
                  task_scope="explicit_systemd_unit", stage="train", total_epochs=72, start_epoch=1)
    stage_path = run / "logs/current_stage.txt"
    stage = stage_path.read_text().strip() if stage_path.is_file() and stage_path.stat().st_size < 128 else None
    if active:
        sample["stage"] = safe_label(stage)
        sample["status"] = ("training" if stage == "train" else "inference" if stage and stage.startswith("export-")
                            else "evaluating" if stage and stage.startswith("score-") else "running")
    elif pause:
        sample.update(status="idle", reason="checkpoint_paused", exit_code=75)
    elif state.get("ActiveState") == "failed":
        sample.update(status="failed", reason="systemd_failed", exit_code=int(state.get("ExecMainStatus", 1)))
    elif stage == "completed":
        sample.update(status="completed", reason="pipeline_complete", exit_code=0)
    else:
        sample.update(status="idle", reason="unit_inactive")
    rows = tail_rows(formal / "updates.jsonl")
    if not rows:
        return sample
    row = rows[-1]
    n = row.get("step")
    if not isinstance(n, int) or not (0 < n <= total) or row.get("consumed_samples") != 16 * n:
        sample.update(status="unknown", reason="counter_mismatch")
        return sample
    stamp = (formal / "updates.jsonl").stat().st_mtime
    # The frozen runtime records no wall timestamp. File mtime identifies receipt
    # freshness, and is never promoted into training-clock or throughput counters.
    sample.update(optimizer_steps=n, ema_updates=row.get("ema_updates"), boundary_attempts=n,
                  counters_basis="successful_optimizer_update_receipt", counters_epoch=16*n/1400,
                  completed_epochs=math.floor(16*n/1400), progress_percent=100*n/total,
                  progress_basis="optimizer_updates", progress_at=utc(stamp),
                  progress_freshness="fresh" if time.time()-stamp <= 900 else "stale")
    if row.get("adam_steps") == [n] and row.get("ema_updates") == row.get("scheduler_step") == n:
        sample.update(amp_skips=0, amp_skip_ratio=0)
    if sample["status"] == "training" and time.time()-stamp <= 900:
        sample.update(loss=row.get("loss"), loss_basis="last_microbatch_of_successful_update",
                      epoch=math.floor(16*n/1400)+1, iteration=(16*n)%1400+1, iterations_per_epoch=1400)
        times = [r["seconds_since_previous_update"] for r in rows if
                 r.get("microbatches_this_process", 0) > 16 and (r["step"]-1)%175 and (r["step"]-1)%437
                 and 0 < r.get("seconds_since_previous_update", 0) < 600][-3:]
        if times:
            seconds = sum(times)/len(times)*(total-n)
            sample.update(eta_minutes=seconds/60, estimated_finish_at=utc(time.time()+seconds),
                          eta_basis="recent_plain_updates_training_only", eta_samples=len(times),
                          eta_stability="unstable_small_sample" if len(times)<3 else "recent_three_updates")
    return sample


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def cycle(config_path=CONFIG, state_dir=HOME, token_path=TOKEN, upload=False):
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state_dir / "instance.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        config = read(config_path)
        sample = collect(config)
        payload = json.dumps(sample, allow_nan=False).encode()
        assert len(payload) <= 8192
        write(state_dir / "sample.json", sample)
        if not upload:
            return 0
        result = {"at": utc()}
        code = 0
        if not token_path.is_file():
            result["result"], code = "token_missing", 2
        elif token_path.stat().st_mode & 0o077:
            result["result"], code = "token_permissions", 2
        else:
            now = time.time()
            previous = read(state_dir / "last-attempt.json")
            if now-previous.get("time", 0) < 295 or previous.get("slot") == int(now//300):
                result["result"] = "rate_limited"
            else:
                write(state_dir / "last-attempt.json", {"time": now, "slot": int(now//300)})
                token = token_path.read_text().strip()
                if not re.fullmatch(r"[\x21-\x7e]{1,4096}", token):
                    result["result"], code = "token_invalid", 2
                else:
                    proxy = config.get("http_proxy")
                    opener = urllib.request.build_opener(NoRedirect, urllib.request.ProxyHandler({"https": proxy} if proxy else {}))
                    request = urllib.request.Request(ENDPOINT, data=payload, method="POST",
                              headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                                       "User-Agent": "TX-Monitor/1.0"})
                    try:
                        with opener.open(request, timeout=20) as response:
                            result.update(result="uploaded", http_status=response.status)
                    except urllib.error.HTTPError as error:
                        result.update(result="http_failed", http_status=error.code)
                        code = 3
                    except (OSError, urllib.error.URLError):
                        result["result"], code = "upload_failed", 3
        result["exit_code"] = code
        write(state_dir / "cycle.json", result)
        (state_dir / "exit_code.txt").write_text(str(code)+"\n")
        return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "upload"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    raise SystemExit(cycle(args.config, upload=args.mode == "upload"))
