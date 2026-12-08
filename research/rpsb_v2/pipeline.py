"""RPSB-v2 mechanism study: serial, stage-resumable orchestrator run by a persistent systemd user unit on Tianxuan.

Stage chain per arm: train -> export (Final EMA, H600) -> score (CPU) -> archive -> next arm. Frozen matrix: research/rpsb_v2/matrix.json.
Gate: waits for the Final60 production unit to exit 0, then for resource admission (MemAvailable, memory PSI, idle GPU).

Exit codes: 0 all done | 75 stopped by signal (resume on next start) | 78 halted by a substantive failure (needs `touch <base>/retry`).
Failure classes (see matrix.json failure_policy): retryable engineering errors are retried (max 2 per stage); a substantive train failure
(non-finite loss/grad, equivalence, config) fails only that arm; OOM / GPU / export / score / archive failures halt the whole pipeline.
Nothing here changes training, export or scoring parameters.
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

ROOT = Path(__file__).resolve().parents[2]
MATRIX = json.loads((Path(__file__).parent / "matrix.json").read_text())
EXP = MATRIX["experiment_id"]
BASE = Path(os.environ.get("V2_BASE", ROOT / "runs/ops/rpsb-v2-20261208"))
PY = os.environ.get("V2_PY", str(ROOT / ".r45-envs/ltdetr/bin/python"))
PROD_DIR = ROOT / "runs/ops/rpsb-final60-production-20261208/logs"
PROD_UNIT = "mmd-rpsb-final60-produce-all.service"
REF = {"rgb60": ROOT / "runs/ops/rpsb-train-20261208/post-rgb/current/export/real/candidates.json.gz",
       "rpsb60": ROOT / "runs/ops/rpsb-train-20261208/post-rpsb/current/export/real/candidates.json.gz"}
MIN_MEM_MIB, MAX_PSI, MAX_RETRY = 6144, 5.0, 2
RETRYABLE = ("GPU is not idle", "BrokenPipeError", "ConnectionResetError", "Input/output error", "Resource temporarily unavailable")
OOM = ("OutOfMemoryError", "out of memory", "CUDA error", "Killed")
stopping = False
children: list[subprocess.Popen] = []


class Halt(Exception):
    pass


class ArmFailed(Exception):
    pass


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def jwrite(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def on_signal(signum, _frame):
    global stopping
    stopping = True
    for c in children:
        if c.poll() is None:
            c.terminate()


# ------------------------------------------------------------------------------------------------- state / status
class State:
    def __init__(self):
        self.path = BASE / "state.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else dict(
            experiment=EXP, created=now(), stages={}, halted=None, arms={}, matrix_sha256=sha(Path(__file__).parent / "matrix.json"))
        if self.d["matrix_sha256"] != sha(Path(__file__).parent / "matrix.json"):
            raise Halt("matrix.json changed after the experiment was frozen")

    def save(self):
        jwrite(self.path, self.d)

    def stage(self, name, **kv):
        self.d["stages"].setdefault(name, {}).update(kv)
        self.save()


def status(state, stage="", arm="", st="running", reason=None, exit_code=None, **extra):
    s = dict(experiment=EXP, task_name=EXP, arm=arm, stage=stage, status=st, reason=reason, exit_code=exit_code, time=now(),
             unix=time.time(), halted=state.d.get("halted"), **extra)
    jwrite(BASE / "status.json", s)


# ------------------------------------------------------------------------------------------------- resources
def meminfo() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def psi_mem() -> float:
    try:
        return float(open("/proc/pressure/memory").readline().split("avg60=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        return 0.0


def gpu_used() -> int:
    out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=20)
    return int(float(out.strip().split("\n")[0]))


def sleep(seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end and not stopping:
        time.sleep(min(5, end - time.time()))


def wait_gate(state) -> None:
    """Production must have exited 0, then resources must admit a GPU stage."""
    exit_file = PROD_DIR / "produce-all.exit_code.txt"
    while not stopping:
        active = subprocess.run(["systemctl", "--user", "is-active", PROD_UNIT], capture_output=True, text=True).stdout.strip()
        code = exit_file.read_text().strip() if exit_file.exists() else None
        if active in ("active", "activating"):
            status(state, "gate", st="idle", reason="waiting_for_production")
        elif code == "0":
            break
        elif code is not None:
            status(state, "gate", st="idle", reason=f"blocked_production_exit_{code}")
        else:
            status(state, "gate", st="idle", reason="production_inactive_without_exit_code")
        sleep(120)
    while not stopping:
        mem, psi, used = meminfo(), psi_mem(), gpu_used()
        if mem >= MIN_MEM_MIB and psi < MAX_PSI and used < 1024:
            state.stage("gate", status="passed", at=now(), mem_available_mib=mem, psi_mem_avg60=psi, gpu_used_mib=used)
            return
        status(state, "gate", st="idle", reason=f"waiting_admission mem={mem}MiB psi={psi} gpu={used}MiB")
        sleep(60)


# ------------------------------------------------------------------------------------------------- command runner
def run_cmd(state, name, arm, cmd, logdir: Path, progress: Path | None = None, total: int = 0, gpu=True, cpu_only=False) -> tuple[int, str]:
    logdir.mkdir(parents=True, exist_ok=True)
    n = 1
    while (logdir / f"{name}.attempt-{n:02}.stdout.log").exists():
        n += 1
    out, err = logdir / f"{name}.attempt-{n:02}.stdout.log", logdir / f"{name}.attempt-{n:02}.stderr.log"
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES="" if cpu_only else "0")
    pre = ["nice", "-n", "10" if cpu_only else "5"]
    with open(out, "w") as fo, open(err, "w") as fe:
        p = subprocess.Popen(pre + [PY, "-B", "-u"] + cmd, stdout=fo, stderr=fe, cwd=ROOT, env=env)
        children.append(p)
        state.stage(name, status="running", attempt=n, pid=p.pid, started=now(), stdout=str(out), stderr=str(err))
        t_last = 0.0
        while p.poll() is None:
            time.sleep(5)
            if time.time() - t_last > 20:
                t_last = time.time()
                extra = {}
                if progress and progress.exists():
                    try:
                        pr = json.loads(progress.read_text())
                        extra = dict(optimizer_steps=pr.get("update"), total_steps=pr.get("total") or total, loss=pr.get("loss"),
                                     progress_percent=100.0 * pr["update"] / (pr.get("total") or total))
                    except (ValueError, KeyError, OSError, ZeroDivisionError):
                        pass
                status(state, name, arm, st="training" if name.endswith("train") else "inference" if name.endswith("export") else
                       "evaluating" if name.endswith("score") else "running", pid=p.pid, **extra)
    children.remove(p)
    code = p.returncode
    (logdir / f"{name}.attempt-{n:02}.exit_code.txt").write_text(f"{code}\n")
    tail = err.read_text(errors="replace")[-4000:]
    state.stage(name, last_exit_code=code, ended=now())
    return code, tail


def classify(code: int, tail: str) -> str:
    if stopping:
        return "stopped"
    if any(k in tail for k in OOM) or code in (137, -9):
        return "oom"
    if any(k in tail for k in RETRYABLE) or code in (-15, 143, -1):
        return "retryable"
    return "substantive"


def stage_with_retry(state, name, arm, cmd, logdir, verify, *, progress=None, total=0, cpu_only=False, arm_level=False, pre=None):
    """Run a stage unless its artifacts already verify. Returns True when verified complete."""
    if verify():
        state.stage(name, status="done", skipped="already verified")
        return True
    for attempt in range(MAX_RETRY + 1):
        if pre:
            pre()
        if not cpu_only:
            wait_admission(state)
        if stopping:
            raise SystemExit(75)
        code, tail = run_cmd(state, name, arm, cmd() if callable(cmd) else cmd, logdir, progress, total, cpu_only=cpu_only)
        kind = classify(code, tail) if code else ("ok" if verify() else "unverified")
        if kind == "ok":
            state.stage(name, status="done", at=now(), exit_code=0)
            return True
        if kind == "stopped":
            raise SystemExit(75)
        state.stage(name, status="failed", failure_class=kind, exit_code=code, tail=tail[-1500:])
        if kind == "retryable" and attempt < MAX_RETRY:
            sleep(30 * (attempt + 1))
            continue
        if arm_level and kind == "substantive":
            raise ArmFailed(f"{name}: {tail[-400:]}")
        raise Halt(f"{name} failed ({kind}, exit {code}): {tail[-600:]}")
    raise Halt(f"{name}: retries exhausted")


def wait_admission(state):
    while not stopping:
        mem, used = meminfo(), gpu_used()
        if mem >= MIN_MEM_MIB and used < 1024:
            return
        status(state, "admission", st="idle", reason=f"waiting_admission mem={mem}MiB gpu={used}MiB")
        sleep(60)


def quarantine(path: Path):
    if path.exists():
        n = 1
        while path.with_name(f"{path.name}.partial-{n}").exists():
            n += 1
        path.rename(path.with_name(f"{path.name}.partial-{n}"))


# ------------------------------------------------------------------------------------------------- arms
def train_ok(run: Path, total: int) -> bool:
    c = run / "complete.json"
    try:
        d = json.loads(c.read_text())
        return d.get("exit_code") == 0 and d.get("updates") == total and sha(run / "final-ema.pth") == d["final_ema_sha256"]
    except (OSError, ValueError, KeyError):
        return False


def export_ok(out: Path, modes: list[str], images: int) -> bool:
    try:
        for m in modes:
            r = json.loads((out / m / "report.json").read_text())
            if r["images"] != images or sha(out / m / "candidates.json.gz") != r["candidate_sha256"]:
                return False
        return (out / "export.complete").exists()
    except (OSError, ValueError, KeyError):
        return False


def score_ok(path: Path) -> bool:
    try:
        d = json.loads(path.read_text())
        return d.get("schema") == "mmd-rpsb-v2-h600-score-v1" and bool(d["pairs"])
    except (OSError, ValueError, KeyError):
        return False


def archive_arm(arm_dir: Path, run: Path) -> None:
    a = arm_dir / "archive"
    a.mkdir(exist_ok=True)
    files = {"score.json": arm_dir / "score/score.json", "complete.json": run / "complete.json", "identity.json": run / "identity.json",
             "init_equivalence.json": run / "init_equivalence.json", "epoch-001.json": run / "epoch-001.json", "epoch-002.json": run / "epoch-002.json",
             "mech.jsonl": run / "mech.jsonl", "updates.jsonl": run / "updates.jsonl", "export_mechanism_stats.json": arm_dir / "export/export_mechanism_stats.json"}
    for rep in sorted((arm_dir / "export").glob("*/report.json")):
        files[f"export-{rep.parent.name}-report.json"] = rep
    sums = []
    for name, src in files.items():
        if src.exists():
            shutil.copy2(src, a / name)
            sums.append(f"{sha(src)}  {name}")
    for src in (run / "final-ema.pth", *sorted((arm_dir / "export").glob("*/candidates.json.gz"))):
        sums.append(f"{sha(src)}  {src.relative_to(arm_dir)}")
    (a / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (a / "archived.json").write_text(json.dumps(dict(at=now(), files=len(sums)), indent=1))


def run_arm(state, arm: str, variant: str, kind: str, *, total: int, limit: int = 0, refs: dict, smoke=False, tag=None) -> None:
    arm_dir = BASE / (tag or arm)
    run, logs = arm_dir / "train", arm_dir / "logs"
    modes = ["real"] if kind == "rgb" else ["real", "off", "zero_keepmask", "shuffle_keepmask"]
    images = limit or 600
    worker = [str(ROOT / "research/rpsb_v2/run.py")]
    sname = (tag or arm)

    def pre_train():
        if run.exists() and not (run / "last.pt").exists() and not train_ok(run, total):
            quarantine(run)  # partial run without a boundary checkpoint: no exact resume claimed, retrain from scratch

    def train_cmd():
        return worker + ["train", "--variant", variant, "--run", str(run), "--total", str(total if smoke else 0)] + (
            ["--resume"] if (run / "last.pt").exists() else [])

    try:
        stage_with_retry(state, f"{sname}.train", sname, train_cmd, logs, lambda: train_ok(run, total), progress=run / "progress.json",
                         total=total, arm_level=not smoke, pre=pre_train)

        def pre_export():
            quarantine(arm_dir / "export")

        def export_cmd():
            return worker + ["export", "--variant", variant, "--run", str(run), "--out", str(arm_dir / "export")] + (["--limit", str(limit)] if limit else [])

        def export_verify():
            return export_ok(arm_dir / "export", modes, images)

        def mark_export():
            if export_ok_without_marker(arm_dir / "export", modes, images):
                (arm_dir / "export/export.complete").write_text(now())
            return export_verify()

        stage_with_retry(state, f"{sname}.export", sname, export_cmd, logs, mark_export, pre=pre_export)

        def score_cmd():
            c = [str(ROOT / "research/rpsb_v2/score.py"), "--root", str(ROOT), "--arm", sname, "--exports", str(arm_dir / "export"),
                 "--out", str(arm_dir / "score/score.json")]
            for name, path in refs.items():
                if Path(path).exists():
                    c += ["--ref", f"{name}={path}"]
            return c + (["--smoke"] if smoke else [])

        stage_with_retry(state, f"{sname}.score", sname, score_cmd, logs, lambda: score_ok(arm_dir / "score/score.json"), cpu_only=True,
                         pre=lambda: quarantine(arm_dir / "score"))
        if not (arm_dir / "archive/archived.json").exists():
            archive_arm(arm_dir, run)
        state.stage(f"{sname}.archive", status="done", at=now())
        state.d["arms"][sname] = dict(status="complete", at=now())
        state.save()
    except ArmFailed as e:
        state.d["arms"][sname] = dict(status="failed_substantive", error=str(e)[:800], at=now())
        state.save()
        print(f"ARM {sname} FAILED (substantive, pipeline continues): {e}", file=sys.stderr, flush=True)


def export_ok_without_marker(out: Path, modes, images) -> bool:
    try:
        for m in modes:
            r = json.loads((out / m / "report.json").read_text())
            if r["images"] != images or sha(out / m / "candidates.json.gz") != r["candidate_sha256"]:
                return False
        return True
    except (OSError, ValueError, KeyError):
        return False


# ------------------------------------------------------------------------------------------------- mech + gate counterfactual
def mech_background(state):
    out = BASE / "mech/mech.json"
    if out.exists():
        return None
    (BASE / "mech").mkdir(parents=True, exist_ok=True)
    n = len(list((BASE / "mech").glob("stdout-*.log"))) + 1
    fo, fe = open(BASE / f"mech/stdout-{n}.log", "w"), open(BASE / f"mech/stderr-{n}.log", "w")
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    p = subprocess.Popen(["nice", "-n", "10", PY, "-B", "-u", str(ROOT / "research/rpsb_v2/mech.py"), "--out", str(out), "--steps", "500",
                          "--seeds", "2"], stdout=fo, stderr=fe, cwd=ROOT, env=env)
    children.append(p)
    state.stage("mech", status="running", pid=p.pid, started=now())
    return p


def mech_screen(state, proc) -> dict:
    """Frozen screening rule (matrix.json): B4 dropped iff softsign in-range median EPE > 1.25x tanh AND success below tanh's;
    B5 dropped iff uniform feature-recovery cosine < softmax's - 0.05. Mech failure drops neither (recorded)."""
    out = BASE / "mech/mech.json"
    if proc is not None:
        while proc.poll() is None and not stopping:
            time.sleep(5)
        if stopping:
            raise SystemExit(75)
        children.remove(proc)
    if not out.exists():
        state.stage("mech", status="failed", note="no mech.json; screening skipped, B4/B5 kept")
        return dict(B4=True, B5=True, reason="mech failed")

    def avg(act, samp, key):
        rows = [r["in_range_summary"][key] for r in json.loads(out.read_text())["recovery"] if r["act"] == act and r["sampling"] == samp]
        return sum(rows) / len(rows)

    tanh_epe, soft_epe = avg("tanh", "softmax", "epe_median_px"), avg("softsign", "softmax", "epe_median_px")
    tanh_ok, soft_ok = avg("tanh", "softmax", "success_epe_le_4px_mean"), avg("softsign", "softmax", "success_epe_le_4px_mean")
    cos_soft, cos_uni = avg("tanh", "softmax", "feature_recovery_cos_mean"), avg("tanh", "uniform", "feature_recovery_cos_mean")
    keep = dict(B4=not (soft_epe > 1.25 * tanh_epe and soft_ok < tanh_ok), B5=not (cos_uni < cos_soft - 0.05),
                numbers=dict(tanh_epe=tanh_epe, softsign_epe=soft_epe, tanh_success=tanh_ok, softsign_success=soft_ok, softmax_cos=cos_soft, uniform_cos=cos_uni))
    state.stage("mech", status="done", screening=keep)
    return keep


def gate_cf(state):
    out = BASE / "gate_cf"
    try:  # a substantive diagnostic failure is recorded and does not block the core controls (OOM/GPU classes still halt)
        stage_with_retry(state, "gate_cf", "gate_cf", lambda: [str(ROOT / "research/rpsb_v2/run.py"), "gate-cf", "--out", str(out), "--images", "24"],
                         BASE / "logs", lambda: (out / "gate_cf.json").exists(), pre=lambda: quarantine(out), arm_level=True)
    except ArmFailed as e:
        state.d["arms"]["gate_cf"] = dict(status="failed_substantive", error=str(e)[:800], at=now())
        state.save()


# ------------------------------------------------------------------------------------------------- combination rule
def read_pair(arm: str, ref: str):
    p = BASE / arm / "score/score.json"
    if not score_ok(p):
        return None
    return json.loads(p.read_text())["pairs"].get(f"{arm}_real-{ref}/nms70", {}).get("mAP50-95", {}).get("delta_pp")


def passes(arm: str) -> tuple[bool, float | None]:
    d = [read_pair(arm, "B0"), read_pair(arm, f"{arm}_zero_keepmask"), read_pair(arm, f"{arm}_shuffle_keepmask")]
    ok = all(x is not None and x == x and x > 0 for x in d)
    return ok, d[0]


def combination(state) -> tuple[str | None, dict]:
    variants = {a["id"]: a for a in MATRIX["arms"]}
    res = {a: passes(a) for a in ("B1", "B2", "B3", "B4", "B5") if state.d["arms"].get(a, {}).get("status") == "complete"}
    gate_cands = {a: v[1] for a, v in res.items() if a in ("B1", "B2", "B3") and v[0]}
    gate = max(gate_cands, key=gate_cands.get) if gate_cands else None
    parts = [m for m, ok in (("gate", gate), ("offset", res.get("B4", (False,))[0]), ("sampling", res.get("B5", (False,))[0])) if ok]
    info = dict(single_results={k: dict(pass_=v[0], delta_vs_B0_pp=v[1]) for k, v in res.items()}, components=parts, gate_winner=gate)
    if len(parts) < 2:
        return None, info
    vid = "X-{}-{}-{}".format(variants[gate]["gate"] if gate else "sigmoid", "softsign" if res.get("B4", (False,))[0] else "tanh",
                              "uniform" if res.get("B5", (False,))[0] else "softmax")
    return vid, info


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wait-production", action="store_true", help="test only")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "service_started.log").open("a").write(f"{now()} pid={os.getpid()} commit={subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}\n")
    state = State()
    retry = BASE / "retry"
    if state.d.get("halted"):
        if not retry.exists():
            status(state, "halted", st="failed", reason="halted_awaiting_retry", exit_code=78)
            print("pipeline halted; touch", retry, "and restart the unit", file=sys.stderr)
            sys.exit(78)
        retry.unlink()
        state.d["halted"] = None
        state.d["arms"] = {k: v for k, v in state.d["arms"].items() if not str(v.get("status", "")).startswith("failed")}  # explicit retry
        state.save()
    try:
        if not a.no_wait_production:
            wait_gate(state)
        if stopping:
            sys.exit(75)
        mech_proc = mech_background(state)
        refs = {"rgb60": REF["rgb60"], "rpsb60": REF["rpsb60"]}
        run_arm(state, "smoke", "B4", "rpsb", total=20, limit=4, refs={}, smoke=True)  # raises Halt on any failure (arm_level False)
        if state.d["arms"].get("smoke", {}).get("status") != "complete":
            raise Halt("smoke did not complete")
        gate_cf(state)
        order = [("C0", "C0", "rgb"), ("B0", "B0", "rpsb"), ("B2", "B2", "rpsb"), ("B1", "B1", "rpsb"), ("B3", "B3", "rpsb"),
                 ("B4", "B4", "rpsb"), ("B5", "B5", "rpsb")]
        variants = {v["id"]: v for v in MATRIX["arms"]}
        keep = None
        for arm, vid, kind in order:
            if arm in ("B4", "B5"):
                if keep is None:
                    keep = mech_screen(state, mech_proc)
                if not keep[arm]:
                    state.d["arms"][arm] = dict(status="skipped_by_mech_screen", numbers=keep.get("numbers"), at=now())
                    state.save()
                    continue
            if state.d["arms"].get(arm, {}).get("status") == "failed_substantive":
                continue  # a failed arm is not silently retried on restart; `retry` clears it explicitly
            r = dict(refs)
            if arm != "C0":
                r["C0"] = BASE / "C0/export/real/candidates.json.gz"
            if arm not in ("C0", "B0"):
                r["B0"] = BASE / "B0/export/real/candidates.json.gz"
            run_arm(state, arm, vid, kind, total=1000, refs=r)
        vid, info = combination(state)
        state.d["combination"] = dict(variant=vid, **info)
        state.save()
        if vid:
            r = dict(refs, C0=BASE / "C0/export/real/candidates.json.gz", B0=BASE / "B0/export/real/candidates.json.gz")
            run_arm(state, "X1", vid, "rpsb", total=1000, refs=r)
        failed = [k for k, v in state.d["arms"].items() if str(v.get("status", "")).startswith("failed")]
        state.d["finished"] = dict(at=now(), failed_arms=failed)
        state.save()
        status(state, "complete", st="completed" if not failed else "failed", reason="pipeline_complete" if not failed else f"arms_failed:{','.join(failed)}",
               exit_code=0 if not failed else 1)
        sys.exit(0)
    except Halt as e:
        state.d["halted"] = dict(at=now(), reason=str(e)[:1500])
        state.save()
        status(state, "halted", st="failed", reason="halted", exit_code=78)
        print(f"HALT: {e}", file=sys.stderr, flush=True)
        sys.exit(78)
    except SystemExit as e:
        if e.code == 75:
            status(state, "stopped", st="idle", reason="stopped_by_signal_resumable", exit_code=75)
        raise


if __name__ == "__main__":
    main()
