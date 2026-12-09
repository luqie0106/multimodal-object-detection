"""Serial, receipt-driven Astra query-IR night run.

This controller calls the already admitted single-stage run.py / launch.sh. It
does not implement model logic, change training settings between arms, or read
Test1000. Run it as one user-systemd service with RAM/Swap limits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

STOP = False
EXP = "mmd-query-ir-night-20261208"


def on_signal(_sig, _frame):
    global STOP
    STOP = True


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def resources() -> dict:
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapFree:", "SwapTotal:")):
            k, v, *_ = line.split()
            mem[k.rstrip(":")] = int(v) // 1024
    psi = {}
    try:
        for row in Path("/proc/pressure/memory").read_text().splitlines():
            name, *fields = row.split()
            psi[name] = {k: float(v) for k, v in (x.split("=") for x in fields)}
    except (OSError, ValueError):
        pass
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    values = [x.strip() for x in gpu.split(",")]
    return {"meminfo_mib": mem, "memory_psi": psi,
            "gpu": {"memory_used_mib": int(float(values[0])), "memory_total_mib": int(float(values[1]),),
                    "utilization_percent": int(float(values[2])), "compute_pids": [x for x in apps.splitlines() if x.strip()]}}


class Night:
    def __init__(self, a):
        self.root, self.code, self.out = a.root.resolve(), a.code.resolve(), a.out.resolve()
        self.release, self.gpu_admit = a.release.resolve(), a.gpu_admit.resolve()
        self.scorer = a.scorer.resolve()
        self.plan = self.root / "runs/research/align_next_p1_20261208/plan.json"
        self.config = self.code / "research/query_ir/config.json"
        self.launch = self.code / "research/query_ir/launch.sh"
        self.python = self.root / ".r45-envs/ltdetr/bin/python"
        self.scores = {}
        self.out.mkdir(parents=True, exist_ok=True)
        self.logs = self.out / "controller-logs"
        self.logs.mkdir(exist_ok=True)
        self.source_hashes = {str(p.relative_to(self.code)): sha(p)
                              for p in sorted((self.code / "research/query_ir").glob("*.py"))}
        atomic_json(self.out / "identity.json", {"experiment": EXP, "code_root": str(self.code),
                    "source_hashes": self.source_hashes, "config_sha256": sha(self.config),
                    "plan_sha256": sha(self.plan), "owner_release_sha256": sha(self.release),
                    "gpu_admission_sha256": sha(self.gpu_admit), "deadline_utc": None,
                    "scope": "Train1400 fixed fold 0; no H600 selection or Test1000"})
        self.status("starting")

    def status(self, stage, **extra):
        snap = resources()
        atomic_json(self.out / "status.json", {"experiment": EXP, "stage": stage,
                    "status": "running", "unix": time.time(), "resources": snap,
                    "deadline_utc": None, **extra})

    def admitted(self):
        if not self.release.is_file() or not self.gpu_admit.is_file():
            raise RuntimeError("GPU owner release and passed GPU-admission receipt are required")
        release = read_json(self.release)
        admit = read_json(self.gpu_admit)
        if release.get("released") is not True or not release.get("owner"):
            raise RuntimeError("Owner-release receipt is invalid")
        if admit.get("status") != "passed" or admit.get("exit_code") != 0:
            raise RuntimeError("Native 1024 GPU admission receipt has not passed")
        if admit.get("mother_unchanged") is not True or admit.get("resumed_next_update_exact") is not True:
            raise RuntimeError("GPU admission does not establish frozen-mother/resume invariants")
        snap = resources()
        if snap["meminfo_mib"].get("MemAvailable", 0) < 6144:
            raise RuntimeError(f"RAM admission requires >=6144 MiB available: {snap['meminfo_mib']}")
        if snap["memory_psi"].get("some", {}).get("avg10", 0) >= 5:
            raise RuntimeError(f"Memory pressure is too high: {snap['memory_psi']}")
        if snap["gpu"]["compute_pids"] or snap["gpu"]["memory_used_mib"] >= 1024:
            raise RuntimeError(f"GPU is occupied: {snap['gpu']}")

    def check_runtime(self):
        if STOP:
            raise InterruptedError("stop requested")
        snap = resources()
        if snap["meminfo_mib"].get("MemAvailable", 0) < 4096:
            raise MemoryError(f"MemAvailable below 4 GiB: {snap['meminfo_mib']}")
        if snap["memory_psi"].get("some", {}).get("avg10", 0) > 5:
            raise MemoryError(f"memory PSI avg10 exceeded 5: {snap['memory_psi']}")
        return snap

    def run_logged(self, name: str, cmd: list[str], *, gpu: bool, base_out: Path | None = None,
                   stage: str | None = None, allow_resume=False) -> int:
        if gpu:
            self.admitted()
        else:
            self.check_runtime()
        log_base = base_out or (self.out / name)
        if stage:
            stage_logs = log_base / "logs"
            marker = stage_logs / f"{stage}.exit_code.txt"
            if marker.exists():
                # Each attempt has its own logs; run.py's checkpoint/output stays put for exact resume.
                old = marker.read_text().strip()
                if old == "0":
                    out_dir = log_base / stage
                    receipt_path = out_dir / {"train": "complete.json", "export": "status.json", "admit": "receipt.json"}.get(stage, "complete.json")
                    if receipt_path.exists() and read_json(receipt_path).get("status") in ("completed", "passed"):
                        if stage == "train" and sha(out_dir / "final.pt") != read_json(receipt_path)["final_sha256"]:
                            raise RuntimeError("Completed checkpoint hash mismatch")
                        return 0
                n = 1
                while (stage_logs / f"{stage}.attempt-{n:02d}.exit_code.txt").exists():
                    n += 1
                for suffix in ("stdout.log", "stderr.log", "exit_code.txt"):
                    p = stage_logs / f"{stage}.{suffix}"
                    if p.exists():
                        p.rename(stage_logs / f"{stage}.attempt-{n:02d}.{suffix}")
                if allow_resume:
                    cmd = [*cmd, "--resume"]
        safe = name.replace("/", "_")
        stdout, stderr = self.logs / f"{safe}.stdout.log", self.logs / f"{safe}.stderr.log"
        atomic_json(self.out / f"{safe}.command.json", {"command": cmd, "gpu": gpu,
                    "time_unix": time.time(), "resource_start": resources()})
        start = time.monotonic()
        with stdout.open("w") as fo, stderr.open("w") as fe:
            proc = subprocess.Popen(cmd, cwd=self.root, stdout=fo, stderr=fe, start_new_session=True)
            try:
                while proc.poll() is None:
                    time.sleep(5)
                    self.check_runtime()
            except BaseException:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise
        code = proc.wait()
        elapsed = time.monotonic() - start
        atomic_json(self.out / f"{safe}.exit.json", {"exit_code": code, "elapsed_wall_seconds": elapsed,
                    "resource_end": resources(), "stdout": str(stdout), "stderr": str(stderr)})
        if code != 0:
            raise RuntimeError(f"{name} failed with exit {code}; see {stderr}")
        return code

    def launch_model(self, name, arm, subcommand, *args, resume=False, gpu=True):
        base = self.out / arm
        command = [str(self.launch), str(self.code), str(base), subcommand, subcommand, *args,
                   "--config", str(self.config)]
        if gpu and self.release:
            command += ["--release", str(self.release)]
        if resume:
            command.append("--resume")
        return self.run_logged(name, command, gpu=gpu, base_out=base, stage=subcommand,
                               allow_resume=resume)

    def score(self, name, arm, export_dir, *refs, smoke=False):
        out = self.out / arm / "score" / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(self.python), "-B", str(self.scorer), "--root", str(self.root),
               "--plan", str(self.plan), "--exports", str(export_dir), "--arm", name,
               "--out", str(out)]
        for ref in refs:
            cmd += ["--ref", ref]
        if smoke:
            cmd.append("--smoke")
        if not out.exists():
            self.run_logged(f"score-{arm}-{name}", cmd, gpu=False)
        data = read_json(out)
        if data.get("arm") != name or data.get("smoke") != smoke or data.get("images") != (4 if smoke else 280):
            raise RuntimeError("Existing score receipt contract differs")
        for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask"):
            if data["candidate_sha256"][f"{name}_{mode}"] != sha(export_dir / mode / "candidates.json.gz"):
                raise RuntimeError("Existing score candidate SHA differs")
        for ref in refs:
            ref_name, ref_path = ref.split("=", 1)
            if data["candidate_sha256"][ref_name] != sha(Path(ref_path)):
                raise RuntimeError("Existing score reference SHA differs")
        if not data:
            raise RuntimeError(f"Score output is empty: {out}")
        self.archive(name, arm, export_dir, out)
        self.scores[name] = data
        return out

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.out))
        except ValueError:
            return str(p)

    def archive(self, name, arm, export_dir, score_path):
        files = {}
        for p in sorted(export_dir.glob("*/candidates.json.gz")):
            files[self.rel(p)] = sha(p)
        for p in sorted(export_dir.glob("*/report.json")):
            files[self.rel(p)] = sha(p)
        files[self.rel(score_path)] = sha(score_path)
        for p in (self.out / arm / "train/final.pt", self.out / arm / "train/complete.json", self.out / arm / "export/matched_edges.json.gz"):
            if p.exists():
                files[self.rel(p)] = sha(p)
        receipt = {"arm": name, "path": str(export_dir), "files": files,
                   "archived_unix": time.time(), "weights": "raw primary",
                   "scope": "Train1400 fixed scene fold; no Test1000"}
        archive_path = self.out / arm / "archive" / f"{name}.json"
        atomic_json(archive_path, receipt)

    def wait_smoke(self, path: Path, timeout=900):
        deadline = time.time()+timeout
        while time.time() < deadline and not STOP:
            if path.is_file():
                receipt = read_json(path)
                if receipt.get("status") == "completed" and receipt.get("exit_code") == 0:
                    return receipt
                if receipt.get("status") in ("failed", "skipped") or receipt.get("exit_code", 0) not in (0, None):
                    raise RuntimeError(f"Existing GPU-admission smoke failed: {receipt}")
            time.sleep(5)
        raise TimeoutError("Existing 20-step GPU smoke/export has no successful receipt by deadline")

    def run(self):
        # Recovery is receipt-only when the completed paired experiment exists.
        ir_score = self.out / "ir/score/query-ir-screen.json"
        rgb_score = self.out / "rgb/score/query-rgb-capacity.json"
        if ir_score.exists() and rgb_score.exists():
            for arm in ("ir", "rgb"):
                train = self.out / arm / "train"
                receipt = read_json(train / "complete.json")
                if receipt.get("updates") != 3000 or receipt.get("exit_code") != 0 or sha(train / "final.pt") != receipt["final_sha256"]:
                    raise RuntimeError(f"Completed {arm} checkpoint failed validation")
            decision = self.decision(rgb_score, ir_score)
            atomic_json(self.out / "screen_decision_recovered.json", decision)
            self.status("complete", status="completed", exit_code=0, decision=decision, reused=True)
            return 0
        raise RuntimeError("Score-only run is closed; missing receipts require asset recovery, never retraining")

    @staticmethod
    def decision(rgb_score, ir_score):
        rgb = read_json(Path(rgb_score)) if not isinstance(rgb_score, dict) else rgb_score
        ir = read_json(Path(ir_score)) if not isinstance(ir_score, dict) else ir_score
        for score in (rgb, ir):
            if score.get("schema") != "mmd-query-ir-train1400-scene-score-v1" or score.get("smoke") or score.get("images") != 280:
                raise ValueError("Decision requires complete real fold-0 score receipts")
        if rgb["plan_sha256"] != ir["plan_sha256"]:
            raise ValueError("Score plans differ")
        ir_name, rgb_name = ir["arm"], rgb["arm"]
        contrasts = {mode: ir["pairs"][f"{ir_name}_real-{ir_name}_{mode}/nms70"]["mAP50-95"]
                     for mode in ("off", "zero_keepmask", "shuffle_keepmask")}
        reverse = rgb["pairs"][f"{rgb_name}_real-ir_real/nms70"]["mAP50-95"]
        contrasts["rgb"] = {"delta_pp": -reverse["delta_pp"], "ci95_pp": [-reverse["ci95_pp"][1], -reverse["ci95_pp"][0]]}
        return {"status": "score_only_closed", "extend_12000": False,
                "reason": "User cancelled score-only extension; completed 3000 paired arms are reused",
                "ir_real_minus_controls": contrasts,
                "original_point_gate": contrasts["off"]["delta_pp"] > 0 and contrasts["rgb"]["delta_pp"] > 0,
                "scope": "Train1400 fold 0; RGB mother saw these labels; not independent generalization"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/home/luqie/projects/mmd"))
    p.add_argument("--code", type=Path, default=Path("/home/luqie/projects/mmd/runs/research/query_ir_code_20261208"))
    p.add_argument("--out", type=Path, default=Path("/home/luqie/projects/mmd/runs/research/query_ir_takeover_20261208"))
    p.add_argument("--release", type=Path, default=Path("/home/luqie/projects/mmd/runs/research/query_ir_takeover_20261208/owner_release.json"))
    p.add_argument("--gpu-admit", type=Path, default=Path("/home/luqie/projects/mmd/runs/research/query_ir_20261208/gpu-admission-01/gpu-admit/receipt.json"))
    p.add_argument("--scorer", type=Path, default=Path("/home/luqie/projects/mmd/runs/research/query_ir_code_20261208/research/query_ir/score_valid.py"))
    a = p.parse_args()
    n = Night(a)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    try:
        if not n.scorer.is_file():
            raise FileNotFoundError(f"Train1400 fixed-fold scorer not deployed: {n.scorer}")
        code = n.run()
    except Exception as e:
        state = "paused" if isinstance(e, (InterruptedError, TimeoutError, MemoryError)) else "failed"
        n.status("stopped", status=state, exit_code=75 if state == "paused" else 1,
                 reason=f"{type(e).__name__}: {e}", resumable=True)
        atomic_json(n.out / "controller.failure.json", {"error": repr(e), "type": type(e).__name__,
                    "unix": time.time(), "status": state, "stage": read_json(n.out / "status.json").get("stage")})
        raise

    return code


if __name__ == "__main__":
    raise SystemExit(main())
