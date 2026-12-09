"""One conditional fixed-zero-offset RPSB arm for the tx handoff.

This program is intentionally a single serial experiment, not a general runner.
It checks the completed P0/P1 receipts and the explicit shared GPU budget before
training. It starts the bridge from the RGB Final60 mother and RPSB Final60 IR
patch/projection lineage, while inheriting only the mother's EMA update counter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

EXP = "mmd-align-next-p2-fixed-zero-offset-20261208"
ARM = "P2FixedZero"
VARIANT = "X-fixed-tanh-uniform"
GLOBAL_GPU_CAP = 4320
GPU_STOP_MARGIN = 20
stopping = False
ROOT = Path("/home/luqie/projects/mmd")


class SkipP2(Exception):
    """A preregistered P0/P1/resource/budget condition is not met."""


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
    os.replace(temp, path)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def on_signal(_signum, _frame):
    global stopping
    stopping = True


def resource_snapshot() -> dict:
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:")):
            key, value, _unit = line.split()
            mem[key.rstrip(":")] = int(value) // 1024
    psi = 0.0
    try:
        psi = float(Path("/proc/pressure/memory").read_text().splitlines()[0].split("avg60=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
         "--format=csv,noheader,nounits"], text=True, timeout=10).strip().split(",")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).strip()
    return {"meminfo_mib": mem, "memory_psi_avg60": psi,
            "gpu": {"util_percent": float(gpu[0]), "memory_used_mib": float(gpu[1]),
                    "memory_total_mib": float(gpu[2]), "power_w": float(gpu[3])},
            "compute_apps": [x.strip() for x in apps.splitlines() if x.strip()]}


class P2:
    def __init__(self, a):
        self.root = a.root.resolve(strict=True)
        self.out = (a.out if a.out.is_absolute() else self.root / a.out).resolve()
        self.p0 = (a.p0_dir if a.p0_dir.is_absolute() else self.root / a.p0_dir).resolve()
        self.p1 = (a.p1_dir if a.p1_dir.is_absolute() else self.root / a.p1_dir).resolve()
        self.p0_gpu, self.p1_gpu = a.p0_gpu_seconds, a.p1_total_gpu_seconds
        self.budget = a.gpu_budget_seconds
        self.py = (a.python if a.python.is_absolute() else self.root / a.python).resolve(strict=True)
        self.used = 0
        self.status_path = self.out / "status.json"
        self.state_path = self.out / "state.json"
        self.logs = self.out / "logs"
        self.state = {"experiment": EXP, "created": now(), "stages": {}, "gpu_wall_seconds": 0}

    def update(self, stage, status, **extra):
        write(self.status_path, {"experiment": EXP, "task_name": EXP, "stage": stage, "status": status,
                                 "time": now(), "unix": time.time(), "exit_code": None,
                                 "gpu_wall_seconds": self.used, "gpu_budget_seconds": self.budget, **extra})

    def stage(self, name, **value):
        self.state["stages"].setdefault(name, {}).update(value)
        self.state["gpu_wall_seconds"] = self.used
        write(self.state_path, self.state)

    def skip(self, reason, details=None):
        doc = {"experiment": EXP, "status": "skipped", "reason": reason, "details": details or {},
               "p0_gpu_seconds": self.p0_gpu, "p1_gpu_seconds": self.p1_gpu,
               "p2_budget_seconds": self.budget, "time": now()}
        write(self.out / "skip.json", doc)
        self.update("skipped", "completed", reason=reason, exit_code=0, details=details or {})
        return 0

    def check_admission(self):
        snap = resource_snapshot()
        if snap["meminfo_mib"].get("MemAvailable", 0) < 6144:
            raise RuntimeError(f"MemAvailable below 6144 MiB: {snap}")
        if snap["memory_psi_avg60"] >= 5.0:
            raise RuntimeError(f"memory PSI avg60 >= 5: {snap}")
        if snap["gpu"]["memory_used_mib"] >= 1024 or snap["compute_apps"]:
            raise RuntimeError(f"GPU not idle: {snap['gpu']}, compute_apps={snap['compute_apps']}")
        units = subprocess.check_output(["systemctl", "--user", "list-units", "--type=service", "--state=running",
                                         "--no-legend", "--plain"], text=True)
        busy = [x.split()[0] for x in units.splitlines() if x.split() and x.split()[0].startswith("mmd-")
                and x.split()[0] != "mmd-align-next-p2-20261208.service"]
        if busy:
            raise RuntimeError(f"other active MMD user services: {busy}")
        return snap

    def validate_prerequisites(self) -> tuple[int, dict]:
        if sys.platform != "linux" or os.uname().nodename != "luqie-TX-linux":
            raise RuntimeError("P2 is restricted to tx Linux")
        if self.p0_gpu < 0 or self.p1_gpu < 0 or self.p0_gpu + self.p1_gpu > GLOBAL_GPU_CAP:
            raise ValueError("invalid recorded P0/P1 GPU wall seconds")
        remaining = GLOBAL_GPU_CAP - self.p0_gpu - self.p1_gpu
        if self.budget < 1:
            raise ValueError("P2 GPU budget must be a positive number of seconds")
        if self.budget > remaining:
            raise SkipP2(f"P2 budget {self.budget}s exceeds remaining global budget {remaining}s")

        p0_summary = json.loads((self.p0 / "summary.json").read_text())
        if p0_summary.get("status") != "completed":
            raise SkipP2("P0 summary is not completed")
        treatment = p0_summary.get("screen", {}).get("treatments", {}).get("ema_inherited", {})
        if not p0_summary.get("screen", {}).get("screen_pass_any") or not treatment.get("screen_pass"):
            raise SkipP2("P0 did not pass its overall screen and the inherited-EMA-specific screen")
        if int(p0_summary.get("gpu_wall_seconds", -1)) != self.p0_gpu:
            raise RuntimeError("--p0-gpu-seconds differs from P0's charged GPU wall total")
        p0_control = self.p0 / "ema_inherited"
        complete_path = p0_control / "train/complete.json"
        export_report = p0_control / "export/real/report.json"
        score_path = p0_control / "score/score.json"
        for path in (complete_path, export_report, score_path):
            if not path.is_file():
                raise FileNotFoundError(f"P0 control receipt missing: {path}")
        complete = json.loads(complete_path.read_text())
        identity = json.loads((p0_control / "train/identity.json").read_text())
        hook = json.loads((p0_control / "runtime/hook_receipt.json").read_text())
        mother_dir = self.root / "runs/ops/rpsb-train-20261208/rgb-60"
        mother_complete = json.loads((mother_dir / "complete.json").read_text())
        mother_ema = mother_dir / "final-ema.pth"
        if sha(mother_ema) != mother_complete.get("final_ema_sha256"):
            raise RuntimeError("RGB mother EMA hash differs from its complete receipt")
        # Read the actual checkpoint counter. The P2 EMA begins at this value, not at
        # the P0 control's final (mother + 1000) counter.
        import torch
        mlast = torch.load(mother_dir / "last.pt", map_location="cpu", weights_only=False)
        mother_updates = int(mlast["ema"]["updates"])
        mother_ema_state = torch.load(mother_ema, map_location="cpu", weights_only=False)
        if mother_updates != int(mother_ema_state["ema"]["updates"]):
            raise RuntimeError("RGB mother last.pt and final EMA update counters differ")
        if p0_summary.get("mother_ema_updates_from_last_checkpoint") != mother_updates:
            raise RuntimeError("P0 summary's mother EMA update count differs from checkpoint")
        if hook.get("inherited_ema_updates") != mother_updates:
            raise RuntimeError("P0 control did not start from the verified mother EMA counter")
        if complete.get("updates") != 1000 or complete.get("ema_updates") != mother_updates + 1000 or complete.get("exit_code") != 0:
            raise RuntimeError("P0 RGB control is not a successful 1000-update inherited-counter continuation")
        if identity.get("mother_sha256", {}).get("rgb") != mother_complete.get("final_ema_sha256"):
            raise RuntimeError("P0 RGB control did not start from the RGB Final60 mother")
        report = json.loads(export_report.read_text())
        if report.get("final_ema_sha256") != complete.get("final_ema_sha256") or report.get("images") != 600:
            raise RuntimeError("P0 RGB control H600 export receipt is invalid")
        control_candidates = p0_control / "export/real/candidates.json.gz"
        if sha(control_candidates) != report.get("candidate_sha256"):
            raise RuntimeError("P0 RGB control candidate archive hash differs from its export report")
        score = json.loads(score_path.read_text())
        if score.get("schema") != "mmd-align-p0-h600-score-v1":
            raise RuntimeError("P0 RGB control score protocol is invalid")
        if score.get("banks", {}).get("ema_inherited_real") != sha(control_candidates):
            raise RuntimeError("P0 RGB control score does not cover the verified export candidate bank")

        p1_plan = json.loads((self.p1 / "plan.json").read_text())
        p1_features = json.loads((self.p1 / "feature_receipt.json").read_text())
        p1_result = json.loads((self.p1 / "results.json").read_text())
        p1_complete_path = self.p1 / "complete.json"
        p1_complete = json.loads(p1_complete_path.read_text())
        decision = p1_result.get("decisions", {})
        if p1_complete.get("exit_code") != 0 or p1_complete.get("stage") != "run":
            raise SkipP2("P1 run completion receipt is missing or unsuccessful")
        if p1_plan.get("plan_sha256") != p1_features.get("plan_sha256") or p1_plan.get("plan_sha256") != p1_result.get("plan_sha256"):
            raise RuntimeError("P1 plan/features/results hashes do not agree")
        if p1_complete.get("plan_sha256") != p1_plan.get("plan_sha256"):
            raise RuntimeError("P1 completion receipt plan hash differs")
        if "Train1400 only" not in p1_result.get("scope", "") or "Test1000" not in p1_result.get("scope", ""):
            raise RuntimeError("P1 result does not document the Train1400-only / no-Test1000 boundary")
        if p1_features.get("stats", {}).get("images_done") != 1400:
            raise RuntimeError("P1 frozen-feature extraction did not cover all 1400 training images")
        p1_complete_resources = p1_complete.get("resources", {})
        p1_result_resources = p1_result.get("resources", {})
        success_gpu_seconds = p1_complete_resources.get("gpu_seconds_including_model_load_export_and_release")
        result_gpu_seconds = p1_result_resources.get("gpu_seconds_including_model_load_export_and_release")
        feature_gpu_seconds = p1_features.get("stats", {}).get("gpu_seconds")
        if not all(isinstance(x, (int, float)) and x >= 0 for x in (success_gpu_seconds, result_gpu_seconds, feature_gpu_seconds)):
            raise RuntimeError("P1 completion/result/feature receipts lack the successful GPU wall total")
        if not (success_gpu_seconds == result_gpu_seconds == feature_gpu_seconds):
            raise RuntimeError("P1 successful GPU wall totals differ across receipts")
        failure_receipts = []
        candidates = sorted(set(self.p1.rglob("failure*.json")) | set((self.p1 / "attempts").glob("feature-oom-*.json")))
        seen_failure_paths = set()
        for path in candidates:
            resolved = path.resolve()
            if not path.is_file() or resolved in seen_failure_paths:
                continue
            seen_failure_paths.add(resolved)
            failure = json.loads(path.read_text())
            oom = failure.get("result") == "oom-kill" and failure.get("schema") == "mmd-align-ir-probe-attempt-v1"
            seconds = failure.get("conservative_gpu_seconds_charged") if oom else failure.get("gpu_elapsed_wall_seconds")
            if (not oom and failure.get("status") != "failed") or not isinstance(seconds, (int, float)) or seconds < 0:
                raise RuntimeError(f"P1 failure receipt lacks a valid GPU duration: {path}")
            failure_receipts.append({"path": str(path), "sha256": sha(path), "gpu_elapsed_wall_seconds": float(seconds),
                                     "charged_seconds": math.ceil(float(seconds))})
        p1_success_charged = math.ceil(float(success_gpu_seconds))
        p1_failed_charged = sum(x["charged_seconds"] for x in failure_receipts)
        p1_total_charged = p1_success_charged + p1_failed_charged
        if self.p1_gpu != p1_total_charged:
            raise RuntimeError(f"--p1-total-gpu-seconds={self.p1_gpu}, but success plus retained failure receipts charge {p1_total_charged}s")
        if not decision.get("p2_increment_candidate"):
            raise SkipP2("P1 did not meet the preregistered incremental-information gate for P2")

        b1 = self.root / "runs/ops/rpsb-v2-20261208/B1"
        b5 = self.root / "runs/ops/rpsb-v2-20261208/B5"
        durations = {}
        for arm in (b1, b5):
            train = json.loads((arm / "train/complete.json").read_text())
            export = json.loads((arm / "export/real/report.json").read_text())
            if train.get("exit_code") != 0 or export.get("images") != 600:
                raise RuntimeError(f"historical timing source is incomplete: {arm.name}")
            durations[arm.name] = {"train_seconds": float(train["seconds"]), "export_seconds": float(export["seconds"])}
        # Use observed B1/B5 stage times plus 15% allowance for admission; the
        # whole P2 worker remains hard-capped at the explicit budget.
        train_estimate = int(max(x["train_seconds"] for x in durations.values()) * 1.15 + 5)
        export_estimate = int(max(x["export_seconds"] for x in durations.values()) * 1.15 + 5)
        required = train_estimate + export_estimate + GPU_STOP_MARGIN
        if required > self.budget:
            raise SkipP2(f"P2 needs {required}s by B1/B5 timing estimate, above explicit budget {self.budget}s")
        try:
            snap = self.check_admission()
        except RuntimeError as exc:
            raise SkipP2(f"resource admission did not pass: {exc}") from exc
        return mother_updates, {"global_gpu_cap_seconds": GLOBAL_GPU_CAP, "p0_gpu_seconds": self.p0_gpu,
            "p1_gpu_seconds": self.p1_gpu, "p1_success_gpu_seconds": p1_success_charged,
            "p1_failed_attempt_gpu_seconds": p1_failed_charged, "p1_failure_receipts": failure_receipts,
            "remaining_global_gpu_seconds": remaining,
            "p2_gpu_budget_seconds": self.budget, "mother_ema_updates": mother_updates,
            "p0_ema_screen": treatment, "p0_control_complete_sha256": sha(complete_path),
            "p0_control_export_sha256": sha(export_report), "p0_control_candidate_sha256": sha(control_candidates),
            "p0_control_score_sha256": sha(score_path),
            "mother_ema_sha256": sha(mother_ema), "p1_plan_sha256": p1_plan["plan_sha256"],
            "p1_result_sha256": sha(self.p1 / "results.json"), "p1_decisions": decision,
            "historical_timing_sources": durations, "estimated_train_seconds": train_estimate,
            "estimated_export_seconds": export_estimate, "minimum_admission_seconds": required,
            "initial_resources": snap}

    @staticmethod
    def patch_runtime(source: Path, runtime: Path, root: Path) -> dict:
        original = source.read_text()
        patches = []
        anchors = [
            ("ROOT = Path(__file__).resolve().parents[2]\n",
             "ROOT = Path(os.environ.get(\"MMD_PROJECT_ROOT\", Path(__file__).resolve().parents[2])).resolve()\n"),
            ("MATRIX = Path(__file__).with_name(\"matrix.json\")\n",
             "MATRIX = ROOT / \"research/rpsb_v2/matrix.json\"\n"),
            ("offset_act=variant[\"offset\"], sampling=variant[\"sampling\"])\n",
             "offset_act=variant[\"offset\"], sampling=variant[\"sampling\"], gate_value=0.1)\n"),
            ("            for l, s in zip(bridge.fusion, (8, 16, 32))).to(device)\n",
             "            for l, s in zip(bridge.fusion, (8, 16, 32))).to(device)\n"
             "        if os.environ.get(\"ALIGN_P2_FIXED_ZERO_OFFSET\") == \"1\":\n"
             "            for layer in bridge.fusion:\n"
             "                layer.offset.requires_grad_(False)\n"
             "                with torch.no_grad():\n"
             "                    layer.offset.weight.zero_()\n"
             "                    layer.offset.bias.zero_()\n"
             "                if torch.count_nonzero(layer.offset.weight).item() or torch.count_nonzero(layer.offset.bias).item():\n"
             "                    raise RuntimeError(\"P2 fixed-zero offset initialization failed\")\n"),
            ("    ema = create(\"ema\", cfg.global_cfg, model=model)\n",
             "    ema = create(\"ema\", cfg.global_cfg, model=model)\n"
             "    if os.environ.get(\"ALIGN_P2_EMA_START_UPDATES\") is not None:\n"
             "        ema.updates = int(os.environ[\"ALIGN_P2_EMA_START_UPDATES\"])\n"),
        ]
        patched = original
        for before, after in anchors:
            count = patched.count(before)
            if count != 1:
                raise RuntimeError(f"P2 source anchor occurs {count} times, expected one: {before[:100]!r}")
            patched = patched.replace(before, after)
            patches.append({"anchor_sha256": hashlib.sha256(before.encode()).hexdigest(),
                            "replacement_sha256": hashlib.sha256(after.encode()).hexdigest()})
        runtime.parent.mkdir(parents=True, exist_ok=True)
        runtime.write_text(patched)
        return {"source_path": str(source), "source_sha256": sha(source), "runtime_sha256": sha(runtime),
                "patches": patches, "variant": VARIANT, "fixed_gain": 0.1,
                "offset": "exact zero weights/bias, frozen", "sampling": "uniform", "initial_projection": "zero"}

    def run_stage(self, name: str, command: list[str], *, gpu: bool, expected_seconds: int = 0,
                  reserve_seconds: int = 0, env_extra: dict | None = None,
                  progress_file: Path | None = None) -> int:
        if stopping:
            raise InterruptedError("P2 stopped by signal")
        if gpu:
            snap = self.check_admission()
            if self.used + expected_seconds + reserve_seconds + GPU_STOP_MARGIN > self.budget:
                raise RuntimeError(f"budget admission failed before {name}: used={self.used}, expected={expected_seconds}, reserve={reserve_seconds}, budget={self.budget}")
            hard_end = self.budget - self.used - reserve_seconds - GPU_STOP_MARGIN
        else:
            snap = resource_snapshot()
            hard_end = 0
        n = 1
        while (self.logs / f"{name}.attempt-{n:02}.stdout.log").exists():
            n += 1
        self.logs.mkdir(parents=True, exist_ok=True)
        stdout, stderr = self.logs / f"{name}.attempt-{n:02}.stdout.log", self.logs / f"{name}.attempt-{n:02}.stderr.log"
        env = dict(os.environ, PYTHONPATH=str(self.root), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0" if gpu else "")
        env.update(env_extra or {})
        start = time.monotonic()
        last_status = 0.0
        self.update(name, "training" if name == "train" else "inference" if name == "export" else "evaluating",
                    optimizer_steps=0 if name == "train" else None, total_steps=1000 if name == "train" else None)
        self.stage(name, status="running", command=command, stdout=str(stdout), stderr=str(stderr), started=now(),
                   gpu_charged=gpu, resource_start=snap, budget_before_seconds=self.budget - self.used)
        with stdout.open("w") as fo, stderr.open("w") as fe:
            proc = subprocess.Popen(command, cwd=self.root, env=env, stdout=fo, stderr=fe, start_new_session=True)
            while proc.poll() is None:
                time.sleep(5)
                elapsed = time.monotonic() - start
                if gpu and elapsed >= hard_end:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    self.stage(name, stop_reason="p2_gpu_budget_guard", elapsed_wall_seconds=elapsed)
                    break
                if gpu and int(elapsed) % 30 < 5:
                    current = resource_snapshot()
                    self.stage(name, latest_resource=current)
                    external_apps = [x for x in current["compute_apps"] if x.split(",", 1)[0].strip() != str(proc.pid)]
                    stop_reason = None
                    if external_apps:
                        stop_reason = "competing_gpu_process_guard"
                    elif current["meminfo_mib"].get("MemAvailable", 0) < 4096 or current["memory_psi_avg60"] >= 8:
                        stop_reason = "memory_pressure_guard"
                    if stop_reason:
                        proc.terminate()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        self.stage(name, stop_reason=stop_reason, elapsed_wall_seconds=elapsed,
                                   competing_gpu_processes=external_apps)
                        break
                if progress_file is not None and time.monotonic() - last_status >= 20:
                    last_status = time.monotonic()
                    try:
                        progress = json.loads(progress_file.read_text())
                        self.update(name, "training", optimizer_steps=progress.get("update"),
                                    total_steps=progress.get("total"), loss=progress.get("loss"))
                    except (OSError, ValueError):
                        pass
            code = proc.wait()
        elapsed = time.monotonic() - start
        if gpu:
            self.used += int(elapsed + 0.999)
        (self.logs / f"{name}.attempt-{n:02}.exit_code.txt").write_text(f"{code}\n")
        end = resource_snapshot()
        self.stage(name, status="done" if code == 0 else "failed", exit_code=code, ended=now(),
                   elapsed_wall_seconds=elapsed, gpu_wall_seconds=int(elapsed + 0.999) if gpu else 0,
                   resource_end=end, gpu_budget_after_seconds=self.budget - self.used)
        self.update(name, "running" if code == 0 else "failed", exit_code=code)
        return code

    def verify_zero_offsets(self, checkpoint: Path) -> dict:
        import torch
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["ema"]["module"]
        keys = sorted(k for k in state if k.startswith("bridge.fusion.") and ".offset." in k)
        if len(keys) != 6:
            raise RuntimeError(f"expected six frozen offset tensors (3 scales x weight/bias), got {keys}")
        nonzero = {k: int(torch.count_nonzero(state[k])) for k in keys}
        if any(nonzero.values()):
            raise RuntimeError(f"P2 checkpoint contains nonzero offset values: {nonzero}")
        return {"offset_tensor_keys": keys, "nonzero_counts": nonzero, "checkpoint_sha256": sha(checkpoint)}

    def execute(self, a) -> int:
        if self.out.exists() and any(self.out.iterdir()):
            raise RuntimeError("P2 output directory already exists and is non-empty; preserve and inspect it")
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            mother_updates, admission = self.validate_prerequisites()
        except SkipP2 as exc:
            return self.skip(str(exc))
        except FileNotFoundError as exc:
            return self.skip(f"required P0/P1 receipt is missing: {exc}")
        try:
            self.stage("admission", status="passed", receipt=admission)
            source = self.root / "research/rpsb_v2/run.py"
            runtime = self.out / "runtime/run_p2_fixed_zero.py"
            hook = self.patch_runtime(source, runtime, self.root)
            hook.update({"ema_start_updates": mother_updates, "source_model_py_sha256": sha(self.root / "research/rpsb_v2/model.py")})
            write(self.out / "runtime/hook_receipt.json", hook)
            write(self.out / "protocol.json", {"experiment": EXP, "arm": ARM, "variant": VARIANT,
                "rgb_start": "RGB Final60 mother, identical to P0 repaired RGB control start",
                "ir_lineage": "RPSB Final60 IR patch embed and semantic projection, per v2 build_model",
                "ema_start_updates": mother_updates, "updates": 1000, "warmup": 100,
                "data_epochs": [92, 93], "batch": 2, "precision": "bf16", "seed": 4702,
                "gate": "fixed 0.1", "offset": "zero initialized and frozen", "sampling": "uniform",
                "initial_projection": "zero initialized; original run.py exact RGB equivalence must pass",
                "inference_modes": ["real", "off", "zero_keepmask", "shuffle_keepmask"],
                "comparison_control": str(self.p0 / "ema_inherited/export/real/candidates.json.gz"),
                "diagnostic_only": True})

            train_dir = self.out / "train"
            complete_path = train_dir / "complete.json"
            env_extra = {"MMD_PROJECT_ROOT": str(self.root), "ALIGN_P2_FIXED_ZERO_OFFSET": "1",
                         "ALIGN_P2_EMA_START_UPDATES": str(mother_updates)}
            estimate_train = int(admission["estimated_train_seconds"])
            estimate_export = int(admission["estimated_export_seconds"])
            train_args = [str(runtime), "train", "--variant", VARIANT, "--run", str(train_dir), "--workers", "2", "--threads", "2"]
            if (train_dir / "last.pt").is_file() and not complete_path.is_file():
                train_args.append("--resume")
            elif train_dir.exists() and not complete_path.is_file() and any(train_dir.iterdir()):
                raise RuntimeError("partial P2 train directory has no valid epoch-boundary checkpoint; preserve and inspect it")
            if not complete_path.is_file():
                code = self.run_stage("train", [str(self.py), "-B", "-u", *train_args], gpu=True,
                                      expected_seconds=estimate_train, reserve_seconds=estimate_export,
                                      env_extra=env_extra, progress_file=train_dir / "progress.json")
                if code:
                    raise RuntimeError(f"P2 training failed with exit={code}")
            complete = json.loads(complete_path.read_text())
            if complete.get("exit_code") != 0 or complete.get("updates") != 1000 or complete.get("ema_updates") != mother_updates + 1000:
                raise RuntimeError("P2 training completion/counter receipt failed validation")
            equivalence = json.loads((train_dir / "init_equivalence.json").read_text())
            if max(equivalence.get("max_abs_diff_per_scale", [float("inf")])) != 0.0:
                raise RuntimeError("P2 initial output is not exactly RGB-mother equivalent")
            zero = self.verify_zero_offsets(train_dir / "final-ema.pth")
            write(self.out / "offset_verification.json", zero)
            self.stage("train_verified", complete_sha256=sha(complete_path), init_equivalence=equivalence,
                       zero_offsets=zero, identity=json.loads((train_dir / "identity.json").read_text()))

            export_dir = self.out / "export"
            if not export_dir.exists():
                cmd = [str(self.py), "-B", "-u", str(runtime), "export", "--variant", VARIANT,
                       "--run", str(train_dir), "--out", str(export_dir)]
                code = self.run_stage("export", cmd, gpu=True, expected_seconds=estimate_export,
                                      env_extra=env_extra)
                if code:
                    raise RuntimeError(f"P2 export failed with exit={code}")
            report = json.loads((export_dir / "real/report.json").read_text())
            if report.get("images") != 600 or report.get("final_ema_sha256") != complete.get("final_ema_sha256"):
                raise RuntimeError("P2 real export receipt failed validation")
            for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask"):
                r = json.loads((export_dir / mode / "report.json").read_text())
                if r.get("images") != 600 or sha(export_dir / mode / "candidates.json.gz") != r.get("candidate_sha256"):
                    raise RuntimeError(f"P2 export receipt/hash failed for {mode}")

            score_path = self.out / "score/score.json"
            if not score_path.is_file():
                rgb_ref = self.root / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz"
                control_ref = self.p0 / "ema_inherited/export/real/candidates.json.gz"
                cmd = [str(self.py), "-B", "-u", str(self.root / "research/rpsb_v2/score.py"),
                       "--root", str(self.root), "--arm", ARM, "--exports", str(export_dir),
                       "--ref", f"rgb60={rgb_ref}", "--ref", f"rgb_control={control_ref}", "--out", str(score_path)]
                if self.run_stage("score", cmd, gpu=False, env_extra={"CUDA_VISIBLE_DEVICES": ""}):
                    raise RuntimeError("P2 scoring failed")
            score = json.loads(score_path.read_text())
            if score.get("schema") != "mmd-rpsb-v2-h600-score-v1" or score.get("arm") != ARM:
                raise RuntimeError("P2 score protocol/arm receipt is invalid")
            for ref in ("rgb60", "rgb_control"):
                if f"{ARM}_real-{ref}/nms70" not in score.get("pairs", {}):
                    raise RuntimeError(f"P2 score is missing the {ref} comparison")

            # Preserve the existing pipeline's archive contract. This stores small
            # reports and hashes; checkpoint/candidate payloads stay in ignored runs.
            sys.path.insert(0, str(self.root))
            from research.rpsb_v2.pipeline import archive_arm
            archive_arm(self.out, train_dir)
            p0_control_score = json.loads((self.p0 / "ema_inherited/score/score.json").read_text())
            def metric_delta(pair_name):
                return score["pairs"][pair_name]["mAP50-95"]
            result = {"experiment": EXP, "status": "completed", "arm": ARM, "variant": VARIANT,
                "P2_real_h600_nms70_mAP50_95": score["metrics"][f"{ARM}_real/nms70"]["mAP50-95"],
                "P2_real_minus_rgb60": metric_delta(f"{ARM}_real-rgb60/nms70"),
                "P2_real_minus_P0_RGB_control": metric_delta(f"{ARM}_real-rgb_control/nms70"),
                "within_arm_real_vs_controls": {k: v for k, v in score["pairs"].items()
                    if k.startswith(f"{ARM}_real-{ARM}_") and k.endswith("/nms70")},
                "P0_control_score_sha256": sha(self.p0 / "ema_inherited/score/score.json"),
                "P0_control_h600_nms70_mAP50_95": p0_control_score["metrics"]["ema_inherited/nms70"]["mAP50-95"],
                "gpu_wall_seconds": self.used, "gpu_budget_seconds": self.budget,
                "interpretation": "Single short diagnostic at fixed zero offset; H600 does not establish formal long-training admission."}
            write(self.out / "result.json", result)
            self.update("complete", "completed", reason="p2_single_arm_scored_and_archived", exit_code=0,
                        gpu_wall_seconds=self.used)
            return 0
        except BaseException as exc:
            write(self.out / "failure.json", {"experiment": EXP, "status": "failed", "error": repr(exc),
                                                "time": now(), "gpu_wall_seconds": self.used,
                                                "gpu_budget_seconds": self.budget})
            self.update("failed", "failed", reason=str(exc)[:1000], exit_code=1, gpu_wall_seconds=self.used)
            raise


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("runs/research/align_next_p2_20261208"))
    p.add_argument("--p0-dir", type=Path, required=True)
    p.add_argument("--p1-dir", type=Path, required=True)
    p.add_argument("--p0-gpu-seconds", type=int, required=True)
    p.add_argument("--p1-total-gpu-seconds", type=int, required=True,
                   help="Ceiling of successful P1 GPU wall time plus every retained P1 failure receipt")
    p.add_argument("--gpu-budget-seconds", type=int, required=True)
    p.add_argument("--python", type=Path, default=Path(".r45-envs/ltdetr/bin/python"))
    a = p.parse_args()
    runner = P2(a)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    code = 1
    try:
        code = runner.execute(a)
        return code
    finally:
        runner.out.mkdir(parents=True, exist_ok=True)
        (runner.out / "exit_code.txt").write_text(f"{code}\n")


if __name__ == "__main__":
    raise SystemExit(main())
