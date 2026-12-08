"""Bounded P0 EMA/BN attribution on Tianxuan; all detector inference/training is remote GPU work.

GPU wall-time is charged conservatively for each training/export process. CPU state
edits and H600 scoring are not included in that GPU budget. The workflow is serial
and writes one status.json suitable for TX Monitor's generic pipeline collector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

EXP = "mmd-align-next-p0-20261208"
GPU_STOP_MARGIN_S = 20
stopping = False


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, default=str))
    os.replace(tmp, path)


def signal_handler(signum, _frame):
    global stopping
    stopping = True


class Runner:
    def __init__(self, root: Path, out: Path, budget: int, py: Path):
        self.root, self.out, self.budget, self.py = root, out, budget, py
        self.logs = out / "logs"
        self.status_path = out / "status.json"
        self.ledger_path = out / "gpu_ledger.json"
        self.state_path = out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "experiment": EXP, "created": now(), "stages": {}, "gpu_wall_seconds": 0, "halted": None}
        self.state.setdefault("gpu_wall_seconds", 0)
        self.state.setdefault("stages", {})
        self.expected_train_sec = 420
        self.expected_export_sec = 240
        self.update("starting", "running")

    def update(self, stage: str, status: str, reason=None, exit_code=None, **extra):
        doc = dict(experiment=EXP, task_name=EXP, stage=stage, status=status, reason=reason,
                   exit_code=exit_code, time=now(), unix=time.time(),
                   gpu_wall_seconds=int(self.state.get("gpu_wall_seconds", 0)),
                   gpu_budget_seconds=self.budget, **extra)
        write(self.status_path, doc)

    def stage(self, name: str, **data):
        self.state["stages"].setdefault(name, {}).update(data)
        write(self.state_path, self.state)

    @staticmethod
    def snapshot() -> dict:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:")):
                key, value, _ = line.split()[:3]
                mem[key.rstrip(":")] = int(value) // 1024
        psi = 0.0
        try:
            psi = float(Path("/proc/pressure/memory").read_text().splitlines()[0].split("avg60=")[1].split()[0])
        except (OSError, IndexError, ValueError):
            pass
        out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10).strip().split(",")
        return {"meminfo_mib": mem, "memory_psi_avg60": psi,
                "gpu": {"util_percent": float(out[0]), "memory_used_mib": float(out[1]),
                        "memory_total_mib": float(out[2]), "power_w": float(out[3])}}

    def check_prerequisites(self):
        if not sys.platform.startswith("linux") or os.uname().nodename != "luqie-TX-linux":
            raise RuntimeError("P0 is restricted to Tianxuan Linux")
        production_exit = self.root / "runs/ops/rpsb-final60-production-20261208/logs/produce-all.exit_code.txt"
        v2_status = self.root / "runs/ops/rpsb-v2-20261208/status.json"
        if not production_exit.is_file() or production_exit.read_text().strip() != "0":
            raise RuntimeError("RPSB-v2 Final60 production has no successful exit receipt")
        if not v2_status.is_file():
            raise RuntimeError("RPSB-v2 status receipt is missing")
        v2 = json.loads(v2_status.read_text())
        if v2.get("status") != "completed" or v2.get("exit_code") != 0:
            raise RuntimeError(f"RPSB-v2 is not successfully complete: status={v2.get('status')} exit={v2.get('exit_code')}")
        units = subprocess.check_output(["systemctl", "--user", "list-units", "--type=service", "--state=running", "--no-legend", "--plain"], text=True)
        active_mmd = [row.split()[0] for row in units.splitlines() if row.split() and
                      row.split()[0].startswith("mmd-") and row.split()[0] not in ("mmd-align-next-p0-20261208.service",)]
        if active_mmd:
            raise RuntimeError(f"active MMD user units remain: {active_mmd}")
        snap = self.snapshot()
        self.stage("preflight", at=now(), production_exit_code=0, rpsb_v2_status=v2.get("status"),
                   rpsb_v2_exit_code=v2.get("exit_code"), resource_snapshot=snap)
        if snap["meminfo_mib"].get("MemAvailable", 0) < 6144 or snap["memory_psi_avg60"] >= 5.0:
            raise RuntimeError(f"memory admission failed: {snap}")
        if snap["gpu"]["memory_used_mib"] >= 1024:
            raise RuntimeError(f"GPU is not idle: {snap['gpu']}")

    def admission(self):
        if stopping:
            raise InterruptedError("stopped by signal")
        snap = self.snapshot()
        if snap["meminfo_mib"].get("MemAvailable", 0) < 6144 or snap["memory_psi_avg60"] >= 5.0:
            raise RuntimeError(f"memory admission failed: {snap}")
        if snap["gpu"]["memory_used_mib"] >= 1024:
            raise RuntimeError(f"GPU is occupied before a GPU stage: {snap['gpu']}")
        return snap

    def gpu_left(self) -> int:
        return self.budget - int(self.state.get("gpu_wall_seconds", 0))

    @staticmethod
    def ema_weights(start_updates: int, new_updates: int, decay: float = .99995, warmups: int = 2000) -> dict:
        ds = [decay * (1.0 - __import__("math").exp(-x / warmups))
              for x in range(start_updates + 1, start_updates + new_updates + 1)]
        logs = [__import__("math").log(v) for v in ds]
        tail = [0.0] * (len(ds) + 1)
        for i in range(len(ds) - 1, -1, -1):
            tail[i] = tail[i + 1] + logs[i]
        weights = [(1.0 - ds[i]) * __import__("math").exp(tail[i + 1]) for i in range(len(ds))]
        initial = __import__("math").exp(sum(logs)) if logs else 1.0
        mass = sum(weights)
        effective_n = mass * mass / max(sum(w * w for w in weights), 1e-300)
        return {"start_updates": start_updates, "new_updates": new_updates, "decay_final": ds[-1] if ds else None,
                "weight_retained_on_initial_state": initial, "weight_mass_on_new_updates": mass,
                "effective_n_new_updates": effective_n, "formula": "d(x)=0.99995*(1-exp(-x/2000)); EMA warmup schedule"}

    def training_receipt(self, run_dir: Path) -> dict:
        complete_path = run_dir / "complete.json"
        complete = json.loads(complete_path.read_text())
        epochs = []
        for path in sorted(run_dir.glob("epoch-*.json")):
            d = json.loads(path.read_text())
            epochs.append({"epoch": d.get("epoch"), "abs_epoch": d.get("abs_epoch"), "updates": d.get("updates"),
                           "seconds": d.get("seconds"), "update_seconds": d.get("update_seconds"),
                           "peak_allocated_mib": d.get("peak_allocated_mib"),
                           "peak_reserved_mib": d.get("peak_reserved_mib"), "gpu": d.get("gpu")})
        return {"complete_sha256": sha(complete_path), "exit_code": complete.get("exit_code"),
                "updates": complete.get("updates"), "ema_updates": complete.get("ema_updates"),
                "seconds": complete.get("seconds"), "peak_rss_mib": complete.get("peak_rss_mib"),
                "raw_checkpoint_sha256": sha(run_dir / "final-raw.pth") if (run_dir / "final-raw.pth").is_file() else None,
                "epochs": epochs}

    def resource_summary(self) -> dict:
        samples = []
        guards = []
        for name, stage in self.state.get("stages", {}).items():
            for field in ("resource_start", "resource_end", "latest_resource_snapshot"):
                value = stage.get(field)
                if isinstance(value, dict) and "meminfo_mib" in value:
                    samples.append({"stage": name, "when": field, **value})
            if stage.get("stop_reason"):
                guards.append({"stage": name, "reason": stage["stop_reason"]})
        available = [s["meminfo_mib"].get("MemAvailable") for s in samples if s.get("meminfo_mib", {}).get("MemAvailable") is not None]
        psi = [s.get("memory_psi_avg60") for s in samples if isinstance(s.get("memory_psi_avg60"), (int, float))]
        swap = [s["meminfo_mib"].get("SwapTotal", 0) - s["meminfo_mib"].get("SwapFree", 0) for s in samples
                if "SwapTotal" in s.get("meminfo_mib", {}) and "SwapFree" in s.get("meminfo_mib", {})]
        gpu_mem = [s["gpu"].get("memory_used_mib") for s in samples if s.get("gpu", {}).get("memory_used_mib") is not None]
        gpu_util = [s["gpu"].get("util_percent") for s in samples if s.get("gpu", {}).get("util_percent") is not None]
        return {"samples": len(samples), "MemAvailable_mib_range": [min(available), max(available)] if available else None,
                "memory_psi_avg60_range": [min(psi), max(psi)] if psi else None,
                "swap_used_mib_range": [min(swap), max(swap)] if swap else None,
                "gpu_memory_used_mib_range": [min(gpu_mem), max(gpu_mem)] if gpu_mem else None,
                "gpu_util_percent_range": [min(gpu_util), max(gpu_util)] if gpu_util else None,
                "resource_guard_triggers": guards, "sample_scope": "stage boundaries and periodic GPU-stage samples"}

    def run_process(self, name: str, args: list[str], *, gpu: bool, env: dict | None = None,
                    expected_sec: int = 0, progress_file: Path | None = None) -> int:
        if gpu:
            snap = self.admission()
            if self.gpu_left() < expected_sec + GPU_STOP_MARGIN_S:
                self.stage(name, status="skipped_budget", gpu_seconds_left=self.gpu_left(), expected_next_sec=expected_sec)
                return 76
        else:
            snap = self.snapshot()
            if snap["memory_psi_avg60"] >= 5.0:
                raise RuntimeError(f"memory PSI high before CPU diagnostic stage: {snap}")
        n = 1
        while (self.logs / f"{name}.attempt-{n:02}.stdout.log").exists():
            n += 1
        stdout_path = self.logs / f"{name}.attempt-{n:02}.stdout.log"
        stderr_path = self.logs / f"{name}.attempt-{n:02}.stderr.log"
        code_path = self.logs / f"{name}.attempt-{n:02}.exit_code.txt"
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        child_env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                         OPENBLAS_NUM_THREADS="2", PYTHONPATH=str(self.root))
        child_env.update(env or {})
        child_env["CUDA_VISIBLE_DEVICES"] = "0" if gpu else ""
        cmd = ["nice", "-n", "5" if gpu else "10"] + ([] if gpu else ["ionice", "-c3"]) + [str(self.py), "-B", "-u", *args]
        start = time.monotonic()
        self.stage(name, status="running", command=cmd, started=now(), stdout=str(stdout_path), stderr=str(stderr_path),
                   resource_start=snap, gpu_charged=gpu, budget_before_sec=self.gpu_left())
        self.update(name, "training" if gpu and "train" in name else "inference" if gpu else "evaluating",
                    optimizer_steps=0 if progress_file else None, total_steps=1000 if progress_file else None)
        with stdout_path.open("w") as fo, stderr_path.open("w") as fe:
            proc = subprocess.Popen(cmd, cwd=self.root, env=child_env, stdout=fo, stderr=fe, start_new_session=True)
            stop_reason = None
            while proc.poll() is None:
                time.sleep(5)
                elapsed = time.monotonic() - start
                if gpu and self.gpu_left() - elapsed <= GPU_STOP_MARGIN_S:
                    stop_reason = "gpu_budget_guard"
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                if gpu and int(elapsed) % 30 < 5:
                    try:
                        s = self.snapshot()
                        self.stage(name, latest_resource_snapshot=s)
                        if s["meminfo_mib"].get("MemAvailable", 0) < 4096 or s["memory_psi_avg60"] >= 8.0:
                            stop_reason = "memory_pressure_guard"
                            proc.terminate()
                            try:
                                proc.wait(timeout=8)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                    except (OSError, subprocess.SubprocessError, ValueError):
                        pass
                if progress_file and progress_file.is_file():
                    try:
                        p = json.loads(progress_file.read_text())
                        self.update(name, "training", optimizer_steps=p.get("update"), total_steps=p.get("total"), loss=p.get("loss"))
                    except (OSError, ValueError):
                        pass
            code = proc.wait()
        elapsed = time.monotonic() - start
        if gpu:
            self.state["gpu_wall_seconds"] = int(self.state.get("gpu_wall_seconds", 0)) + int(elapsed + 0.999)
            write(self.ledger_path, {"experiment": EXP, "budget_seconds": self.budget,
                                     "charged_gpu_wall_seconds": self.state["gpu_wall_seconds"],
                                     "stages": {k: v.get("gpu_wall_seconds", 0) for k, v in self.state["stages"].items() if v.get("gpu_charged")}})
        (self.logs / f"{name}.attempt-{n:02}.exit_code.txt").write_text(f"{code}\n")
        end_snap = self.snapshot()
        self.stage(name, status="done" if code == 0 else "failed", exit_code=code, ended=now(), elapsed_wall_seconds=elapsed,
                   gpu_wall_seconds=int(elapsed + .999) if gpu else 0, gpu_budget_after_sec=self.gpu_left(),
                   resource_end=end_snap, stop_reason=stop_reason)
        self.update(name, "running" if code == 0 else "failed", reason=stop_reason, exit_code=code)
        if stop_reason:
            raise RuntimeError(f"{name} stopped by {stop_reason}; exit={code}")
        return code

    def dynamic_run(self, variant: str, out: Path, *, lr_zero=False, inherit_ema_updates=None) -> tuple[Path, Path]:
        source = self.root / "research/rpsb_v2/run.py"
        original = source.read_text()
        patches = []
        old = "    targets_lr = [g[\"lr\"] * MOTHER_SCALE for g in optimizer.param_groups]  # optimizer fills default-group lr\n"
        new = old + "    if os.environ.get(\"ALIGN_P0_LR_ZERO\") == \"1\":\n        targets_lr = [0.0 for _ in optimizer.param_groups]\n"
        patches.append((old, new))
        old = "    ema = create(\"ema\", cfg.global_cfg, model=model)\n"
        new = old + "    if os.environ.get(\"ALIGN_P0_EMA_UPDATES\") is not None:\n        ema.updates = int(os.environ[\"ALIGN_P0_EMA_UPDATES\"])\n"
        patches.append((old, new))
        old = "    final = dict(variant=variant, ema=dict(module=ema.module.state_dict(), updates=ema.updates), identity=identity)\n"
        new = "    if os.environ.get(\"ALIGN_P0_SAVE_RAW\") == \"1\":\n        T.save_atomic(torch, {\"model\": model.state_dict(), \"provenance\": {\"variant\": variant, \"updates\": run_iter, \"mother_sha256\": mo[\"rgb\"][\"sha256\"], \"source_sha256\": __import__(\"hashlib\").sha256(Path(__file__).read_bytes()).hexdigest()}}, out / \"final-raw.pth\")\n" + old
        patches.append((old, new))
        old = "ROOT = Path(__file__).resolve().parents[2]\n"
        new = "ROOT = Path(os.environ.get(\"MMD_PROJECT_ROOT\", Path(__file__).resolve().parents[2])).resolve()\n"
        patches.append((old, new))
        old = "MATRIX = Path(__file__).with_name(\"matrix.json\")\n"
        new = "MATRIX = ROOT / \"research/rpsb_v2/matrix.json\"\n"
        patches.append((old, new))
        patched = original
        for before, after in patches:
            count = patched.count(before)
            if count != 1:
                raise RuntimeError(f"dynamic hook anchor count={count}; expected 1: {before[:100]!r}")
            patched = patched.replace(before, after)
        variant_dir = out / "runtime"
        variant_dir.mkdir(parents=True, exist_ok=True)
        runtime = variant_dir / "run_p0_dynamic.py"
        runtime.write_text(patched)
        hook = {"source_path": str(source), "source_sha256": sha(source), "runtime_sha256": sha(runtime),
                "patches": [{"anchor_sha256": hashlib.sha256(b.encode()).hexdigest(),
                             "replacement_sha256": hashlib.sha256(a.encode()).hexdigest()} for b, a in patches],
                "lr_zero": lr_zero, "inherited_ema_updates": inherit_ema_updates, "save_raw_terminal_state": True}
        write(variant_dir / "hook_receipt.json", hook)
        env = {"MMD_PROJECT_ROOT": str(self.root), "ALIGN_P0_LR_ZERO": "1" if lr_zero else "0", "ALIGN_P0_SAVE_RAW": "1"}
        if inherit_ema_updates is not None:
            env["ALIGN_P0_EMA_UPDATES"] = str(inherit_ema_updates)
        else:
            env.pop("ALIGN_P0_EMA_UPDATES", None)
        return runtime, Path("research/rpsb_v2/run.py")

    def export_and_score(self, key: str, run_dir: Path, *, gpu_export=True, expected_export_sec=240) -> dict:
        export = self.out / key / "export"
        score = self.out / key / "score" / "score.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        candidate_path = export / "real/candidates.json.gz"
        export_report = export / "real/report.json"
        if export.exists():
            if not candidate_path.is_file() or not export_report.is_file():
                raise RuntimeError(f"incomplete existing export for {key}; preserving it for inspection")
            report = json.loads(export_report.read_text())
            if report.get("images") != 600 or sha(candidate_path) != report.get("candidate_sha256"):
                raise RuntimeError(f"existing export receipt failed verification for {key}")
            self.stage(f"{key}.export", status="done", reused_after_verified_receipt=True,
                       candidate_sha256=report["candidate_sha256"], images=report["images"])
        else:
            cmd = ["research/rpsb_v2/run.py", "export", "--variant", "C0", "--run", str(run_dir), "--out", str(export)]
            if self.run_process(f"{key}.export", cmd, gpu=gpu_export, expected_sec=expected_export_sec):
                raise RuntimeError(f"export failed for {key}")
        reference = self.root / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz"
        if score.exists():
            data = json.loads(score.read_text())
            if (data.get("schema") != "mmd-align-p0-h600-score-v1" or
                    data.get("banks", {}).get(f"{key}_real") != sha(candidate_path) or
                    data.get("banks", {}).get("rgb60") != sha(reference) or
                    data.get("bootstrap") != {"method": "paired scene multinomial", "scenes": data.get("bootstrap", {}).get("scenes"),
                                               "draws": 600, "seed": 20261207}):
                raise RuntimeError(f"existing score receipt failed verification for {key}")
            self.stage(f"{key}.score", status="done", reused_after_verified_receipt=True, score_sha256=sha(score))
        else:
            score_cmd = ["research/align_next/p0_score.py", "--root", str(self.root), "--arm", key, "--exports", str(export),
                         "--reference", str(reference), "--out", str(score)]
            if self.run_process(f"{key}.score", score_cmd, gpu=False):
                raise RuntimeError(f"score failed for {key}")
        data = json.loads(score.read_text())
        pair = data["pairs"].get(f"{key}_real-rgb60/nms70")
        if pair is None:
            raise RuntimeError(f"score missing mother comparison for {key}")
        result = {"arm": key, "h600_mAP50_95": data["metrics"][f"{key}/nms70"]["mAP50-95"],
                  "delta_vs_rgb60_pp": pair["mAP50-95"]["delta_pp"], "ci95_pp": pair["mAP50-95"]["ci95_pp"],
                  "score_sha256": sha(score), "candidate_sha256": data["banks"][f"{key}_real"]}
        write(self.out / key / "result.json", result)
        self.stage(key, status="complete", result=result, export_report=json.loads((export / "real/report.json").read_text()))
        return result

    def prepare_existing_run(self, name: str, source: Path, dest: Path, *, lr_zero=False, ema_updates=None):
        if dest.exists():
            raise RuntimeError(f"refusing to overwrite existing training run: {dest}")
        dest.mkdir(parents=True)
        runtime, _ = self.dynamic_run("C0", dest, lr_zero=lr_zero, inherit_ema_updates=ema_updates)
        env = {"ALIGN_P0_LR_ZERO": "1" if lr_zero else "0", "ALIGN_P0_SAVE_RAW": "1"}
        env["MMD_PROJECT_ROOT"] = str(self.root)
        if ema_updates is not None:
            env["ALIGN_P0_EMA_UPDATES"] = str(ema_updates)
        run_cmd = [str(runtime), "train", "--variant", "C0", "--run", str(dest / "train"), "--workers", "2", "--threads", "2"]
        runpath = dest / "train"
        code = self.run_process(f"{name}.train", run_cmd, gpu=True, env=env, expected_sec=self.expected_train_sec,
                                progress_file=runpath / "progress.json")
        if code == 76:
            return False
        if code:
            raise RuntimeError(f"training failed for {name}, exit={code}")
        complete = json.loads((runpath / "complete.json").read_text())
        if complete.get("exit_code") != 0 or complete.get("updates") != 1000:
            raise RuntimeError(f"training completion receipt invalid for {name}")
        raw = runpath / "final-raw.pth"
        diag = self.out / name / "raw_distance.json"
        dcmd = ["research/align_next/p0_state.py", "raw-report", "--mother",
                str(self.root / "runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth"), "--c0",
                str(runpath / "final-ema.pth"), "--raw", str(raw)]
        if self.run_process(f"{name}.raw_report", dcmd, gpu=False):
            raise RuntimeError(f"raw-state distance report failed for {name}")
        raw_stdout = (self.logs / f"{name}.raw_report.attempt-01.stdout.log").read_text()
        diag.parent.mkdir(parents=True, exist_ok=True)
        # The state utility emits one canonical JSON object on stdout; persist the parsed report.
        write(diag, json.loads(raw_stdout))
        self.stage(f"{name}.train_receipt", complete=complete,
                   raw_state_receipt={"sha256": sha(diag), "raw_checkpoint_retained": str(raw),
                                      "gpu_seconds_left": self.gpu_left()})
        return True

    def run(self):
        self.check_prerequisites()
        self.logs.mkdir(parents=True, exist_ok=True)
        mother = self.root / "runs/ops/rpsb-train-20261208/rgb-60"
        c0 = self.root / "runs/ops/rpsb-v2-20261208/C0/train"
        mother_ema, mother_last = mother / "final-ema.pth", mother / "last.pt"
        c0_ema = c0 / "final-ema.pth"
        for p in (mother_ema, mother_last, c0_ema):
            if not p.is_file():
                raise FileNotFoundError(p)
        c0_complete = json.loads((c0 / "complete.json").read_text())
        if c0_complete.get("exit_code") != 0 or c0_complete.get("updates") != 1000:
            raise RuntimeError("C0 source checkpoint is not complete at 1000 updates")
        if sha(c0_ema) != c0_complete.get("final_ema_sha256"):
            raise RuntimeError("C0 source checkpoint SHA differs from completion receipt")
        # Confirm the historical full EMA update counter from the checkpoint, not the schedule label.
        source_meta = {"mother_ema_sha256": sha(mother_ema), "mother_last_sha256": sha(mother_last),
                       "c0_ema_sha256": sha(c0_ema), "c0_updates": c0_complete.get("updates"),
                       "c0_ema_updates": c0_complete.get("ema_updates")}
        source_c0_score_path = self.root / "runs/ops/rpsb-v2-20261208/C0/score/score.json"
        if source_c0_score_path.is_file():
            c0_score = json.loads(source_c0_score_path.read_text())
            source_meta["existing_c0_vs_rgb60_nms70"] = c0_score.get("pairs", {}).get("C0_real-rgb60/nms70", {}).get("mAP50-95")
        metadata_path = self.out / "source_receipt.json"
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text())
            immutable = ("mother_ema_sha256", "mother_last_sha256", "c0_ema_sha256", "c0_updates", "c0_ema_updates")
            if any(previous.get(k) != source_meta.get(k) for k in immutable):
                raise RuntimeError("source checkpoints changed since P0 run was staged")
            source_meta = {**previous, **source_meta}
        write(metadata_path, source_meta)
        self.state.setdefault("training_receipts", {})["existing_c0"] = self.training_receipt(c0)
        if self.state.get("stages", {}).get("preflight", {}).get("status") != "done":
            self.stage("preflight", status="done", source_receipt=source_meta, at=now())

        baseline_candidates = self.root / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz"
        if not baseline_candidates.is_file():
            raise FileNotFoundError(baseline_candidates)
        # 1. Re-export and score RGB Final60 with the exact existing v2 export/scorer chain.
        mother_run = self.out / "mother_reexport"
        mother_run.mkdir(exist_ok=True)
        v2_c0_export_report = self.root / "runs/ops/rpsb-v2-20261208/C0/export/real/report.json"
        v2_c0_complete = json.loads((c0 / "complete.json").read_text())
        if v2_c0_export_report.is_file():
            self.expected_export_sec = max(60, int(json.loads(v2_c0_export_report.read_text()).get("seconds", 240) * 1.15 + 10))
        self.expected_train_sec = max(120, int(v2_c0_complete.get("seconds", 360) * 1.10 + 10))
        write(self.out / "budget_plan.json", {"gpu_cap_seconds": self.budget,
              "expected_train_seconds_from_completed_C0": self.expected_train_sec,
              "expected_export_seconds_from_completed_C0": self.expected_export_sec,
              "gpu_seconds_used_before_baseline_export": self.gpu_left()})
        mother_result = self.export_and_score("mother_reexport", mother, expected_export_sec=self.expected_export_sec)
        original_mother_score = json.loads((self.root / "runs/ops/rpsb-train-20261208/post-rgb/current/score/score.json").read_text())
        old_metrics = original_mother_score.get("metrics", {}).get("rgb_real/nms70", {})
        new_metrics = json.loads((self.out / "mother_reexport/score/score.json").read_text())["metrics"]["mother_reexport/nms70"]
        metric_deltas = {k: abs(float(new_metrics[k]) - float(old_metrics[k])) for k in new_metrics if k in old_metrics}
        if not metric_deltas or max(metric_deltas.values()) > 1e-5:
            raise RuntimeError(f"mother re-export does not reproduce the saved H600 score within 0.001pp: {metric_deltas}")
        compare_path = self.out / "mother_reexport/candidate_compare.json"
        if compare_path.is_file():
            compare = json.loads(compare_path.read_text())
            if (compare.get("left_sha256") != sha(self.out / "mother_reexport/export/real/candidates.json.gz") or
                    compare.get("right_sha256") != sha(baseline_candidates) or
                    not compare.get("candidate_values_within_tolerance")):
                raise RuntimeError("existing mother candidate comparison receipt failed verification")
            self.stage("mother_reexport.candidate_compare", status="done", reused_after_verified_receipt=True,
                       result_sha256=sha(compare_path))
        else:
            compare_cmd = ["research/align_next/p0_compare_candidates.py", "--left",
                           str(self.out / "mother_reexport/export/real/candidates.json.gz"), "--right", str(baseline_candidates),
                           "--out", str(compare_path), "--tol", "1e-6"]
            if self.run_process("mother_reexport.candidate_compare", compare_cmd, gpu=False):
                raise RuntimeError("mother candidate banks differ beyond the 1e-6 reproduction tolerance")
            compare = json.loads(compare_path.read_text())
        mother_result["historical_score_nms70"] = old_metrics.get("mAP50-95")
        mother_result["metric_abs_deltas_fraction"] = metric_deltas
        mother_result["candidate_reproduction"] = compare
        mother_result["reproduction_gate_pass"] = True
        write(self.out / "mother_reexport/result.json", mother_result)
        self.stage("mother_reexport", reproduction=mother_result)

        # 2. CPU-only derived state variants, followed by an export and score per item.
        derived = self.out / "derived"
        cmd = ["research/align_next/p0_state.py", "derive", "--mother", str(mother_ema), "--c0", str(c0_ema),
               "--out", str(derived), "--alpha", "0.5"]
        if self.run_process("derive_bn_and_interp", cmd, gpu=False):
            raise RuntimeError("derived-state checkpoint preparation failed")
        for key, run_dir in (("bn_mother", derived / "c0_bn_mother"), ("interp_half", derived / "c0_interp")):
            self.export_and_score(key, run_dir, expected_export_sec=self.expected_export_sec)

        # A positive CI inclusion is not an equivalence result. Training diagnostics only
        # test whether the fixed RGB mother can be preserved under different EMA behavior.
        mother_last_ck = __import__("torch").load(mother_last, map_location="cpu", weights_only=False)
        mother_ema_ck = __import__("torch").load(mother_ema, map_location="cpu", weights_only=False)
        inherited_updates = int(mother_last_ck["ema"]["updates"])
        if inherited_updates <= 0:
            raise RuntimeError(f"invalid mother EMA update count: {inherited_updates}")
        if inherited_updates != int(mother_ema_ck["ema"]["updates"]):
            raise RuntimeError("mother final-ema update counter differs from last.pt")
        self.stage("ema_update_provenance", mother_ema_updates=inherited_updates,
                   c0_source_updates=int(c0_complete.get("ema_updates", c0_complete.get("updates", -1))),
                   exact_counter_source=str(mother_last), receipt_sha256=sha(mother_last),
                   effective_window_c0_1000=self.ema_weights(0, 1000),
                   effective_window_c0_checkpoint_700=self.ema_weights(0, 700),
                   effective_window_mother_42000=self.ema_weights(0, inherited_updates),
                   effective_window_inherited_short_run=self.ema_weights(inherited_updates, 1000))
        # Inherited EMA is the primary causal follow-up, so it is first under the cap.
        ema_dir = self.out / "ema_inherited"
        pair_estimate = self.expected_train_sec + self.expected_export_sec + GPU_STOP_MARGIN_S
        if self.gpu_left() >= pair_estimate:
            if not ema_dir.exists():
                self.prepare_existing_run("ema_inherited", c0, ema_dir, ema_updates=inherited_updates)
            if (ema_dir / "train/complete.json").is_file():
                self.export_and_score("ema_inherited", ema_dir / "train", expected_export_sec=self.expected_export_sec)
        else:
            self.stage("ema_inherited", status="skipped_budget", gpu_seconds_left=self.gpu_left(), expected_train_export_sec=pair_estimate)

        # Run the zero-LR control only if a complete pair remains inside the hard cap.
        lr0_dir = self.out / "lr0"
        if self.gpu_left() >= pair_estimate:
            if not lr0_dir.exists():
                self.prepare_existing_run("lr0", c0, lr0_dir, lr_zero=True)
            if (lr0_dir / "train/complete.json").is_file():
                self.export_and_score("lr0", lr0_dir / "train", expected_export_sec=self.expected_export_sec)
        else:
            self.stage("lr0", status="skipped_budget", gpu_seconds_left=self.gpu_left(), expected_train_export_sec=pair_estimate)

        # Summarize without treating CI inclusion as proof of equivalence.
        scores = {}
        for key in ("mother_reexport", "bn_mother", "interp_half", "lr0", "ema_inherited"):
            p = self.out / key / "result.json"
            if p.is_file():
                scores[key] = json.loads(p.read_text())
        gate_items = {}
        for key in ("bn_mother", "ema_inherited"):
            d = scores.get(key)
            if d:
                delta, ci = d["delta_vs_rgb60_pp"], d["ci95_pp"]
                gate_items[key] = {"point_within_0_3pp": abs(delta) <= .3,
                                   "paired_ci_contains_zero": ci[0] <= 0 <= ci[1],
                                   "screen_pass": abs(delta) <= .3 and ci[0] <= 0 <= ci[1]}
        gate = {"treatments": gate_items, "screen_pass_any": any(x["screen_pass"] for x in gate_items.values()),
                "equivalence_proven": False,
                "note": "CI includes zero is a screening condition, not an equivalence test; H600 is a fixed diagnostic set."} if gate_items else None
        final = {"experiment": EXP, "status": "completed", "source_receipt": source_meta,
                 "mother_ema_updates_from_last_checkpoint": inherited_updates, "scores": scores,
                 "screen": gate, "gpu_wall_seconds": self.state.get("gpu_wall_seconds", 0),
                 "gpu_budget_seconds": self.budget, "resource_start": self.state["stages"]["preflight"]["resource_snapshot"],
                 "resource_summary": self.resource_summary(),
                 "training_epoch_receipts": self.state.get("training_receipts", {}), "finished_at": now()}
        for name in ("lr0", "ema_inherited"):
            train_path = self.out / name / "train"
            if (train_path / "complete.json").is_file():
                final["training_epoch_receipts"][name] = self.training_receipt(train_path)
        write(self.ledger_path, {"experiment": EXP, "budget_seconds": self.budget,
                                 "charged_gpu_wall_seconds": self.state.get("gpu_wall_seconds", 0),
                                 "stages": {k: v.get("gpu_wall_seconds", 0) for k, v in self.state["stages"].items() if v.get("gpu_charged")}})
        write(self.out / "summary.json", final)
        self.stage("finished", status="completed", summary=str(self.out / "summary.json"), at=now())
        self.update("complete", "completed", reason="p0_stages_done_or_skipped_by_budget", exit_code=0)
        return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/home/luqie/projects/mmd"))
    p.add_argument("--out", type=Path, default=Path("runs/research/align_next_p0_20261208"))
    p.add_argument("--python", type=Path, default=Path(".r45-envs/ltdetr/bin/python"))
    p.add_argument("--gpu-budget-sec", type=int, default=1800)
    p.add_argument("--monitor-backup", type=Path)
    p.add_argument("--monitor-receipt", type=Path)
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    out = a.out if a.out.is_absolute() else root / a.out
    py = a.python if a.python.is_absolute() else root / a.python
    if a.gpu_budget_sec > 1800 or a.gpu_budget_sec < 1:
        raise SystemExit("P0 GPU budget must be in [1, 1800] seconds")
    runner = Runner(root, out, a.gpu_budget_sec, py)
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGHUP, signal_handler)
    try:
        result = runner.run()
        print(json.dumps({"status": "completed", "out": str(out), "gpu_wall_seconds": result["gpu_wall_seconds"],
                          "gpu_budget_seconds": result["gpu_budget_seconds"]}), flush=True)
    except BaseException as exc:
        runner.state["halted"] = {"at": now(), "reason": str(exc)[:1200]}
        write(runner.state_path, runner.state)
        runner.update("halted", "failed", reason=str(exc)[:1200], exit_code=1)
        print(f"P0 HALT: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        backup = a.monitor_backup or (out / "monitor/config.backup.json")
        receipt = a.monitor_receipt or (out / "monitor/config.receipt.json")
        if backup.is_file() and receipt.is_file():
            restore_cmd = [str(py), "-B", str(root / "research/align_next/p0_monitor.py"), "restore",
                           "--receipt", str(receipt), "--backup", str(backup)]
            restored = subprocess.run(restore_cmd, cwd=root, capture_output=True, text=True)
            record = {"exit_code": restored.returncode, "stdout": restored.stdout.strip(),
                      "stderr_tail": restored.stderr[-500:]}
            write(out / "monitor/restore_result.json", record)
            if restored.returncode != 0:
                print("P0 WARNING: TX Monitor config restoration failed; see monitor/restore_result.json", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
