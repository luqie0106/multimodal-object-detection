"""Isolated real R45 resume admission; the frozen training implementation is reused."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.r45.runtime import digest, write

BOUND = ("runtime.py", "portable_data.py", "state_audit.py", "protocol.json", "upstream_identity.json")


def tensor_hash(t):
    import torch
    return __import__("hashlib").sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def rng_equal(saved):
    import random
    import numpy as np
    import torch
    now = np.random.get_state()
    return {"python": random.getstate() == saved["python"],
            "numpy": now[0] == saved["numpy"][0] and np.array_equal(now[1], saved["numpy"][1]) and now[2:] == saved["numpy"][2:],
            "cpu": torch.equal(torch.get_rng_state(), saved["cpu"]),
            "cuda": len(torch.cuda.get_rng_state_all()) == len(saved["cuda"]) and
                    all(torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), saved["cuda"]))}


def prepare(a):
    storage_report = a.storage / "accepted.json"
    if not storage_report.exists():
        storage_report = a.storage / "complete.json"
        storage = json.loads(storage_report.read_bytes())
        assert storage["passed"] and storage["rounds_completed"] == 3
        reads = json.loads((a.storage / "results.json").read_bytes())
        assert len(reads) == 3 and all(r["buffered_matches_expected"] and r["direct_matches_expected"]
                                      and r["identity_unchanged"] for r in reads)
    else:
        storage = json.loads(storage_report.read_bytes())
        assert storage["passed"] and storage["rounds"] == 3
        assert storage["critical_assets"] == 13 and storage["checks"] == 78
    # The control trial reads the existing Linux copies only. A Windows volume
    # left unmounted is also protected; never mount it writable for admission.
    mount = subprocess.run(["findmnt", "-rn", "-S", "/dev/nvme0n1p3", "-o", "OPTIONS"],
                           capture_output=True, text=True, check=False)
    assert mount.returncode in (0, 1)
    assert mount.returncode == 1 or all("ro" in line.split(",") for line in mount.stdout.splitlines()), "Windows source must be read-only or unmounted"
    original = a.source / "formal"
    pause = json.loads((original / "pause_complete.json").read_bytes())
    assert pause["optimizer_steps"] == 1614 and pause["consumed_samples"] == 25824
    assert digest(original / "native/checkpoints/last.ckpt") == pause["checkpoint_sha256"]
    for name in BOUND:
        assert digest(ROOT / "research/r45" / name) == pause["source_sha256"][name], name
    scoring = json.loads((a.scoring / "report.json").read_bytes())
    assert scoring["passed"] and scoring["exit_code"] == 0 and scoring["h600_images"] == 600
    assert scoring["source_sha256"] == digest(ROOT / "research/r45/evaluate.py")
    assert scoring["versions"]["scikit-learn"] == "1.7.2"
    package = md.distribution("lightly-train").locate_file("lightly_train")
    upstream = json.loads((ROOT / "research/r45/upstream_identity.json").read_bytes())
    for name, expected in upstream["files"].items():
        assert digest(package / name) == expected, name
    protected = [original / "native/checkpoints" / n for n in
                 ("last.ckpt", "best.ckpt", "best.r45-rng.pt", "last.r45-rng.pt")]
    protected += [ROOT / "runs/ops/r44-production/adaptation/report.json"]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "original-assets.json", before)
    shutil.copytree(original, a.out / "formal")
    # Dedicated output copy, not a hard link to the sole resumable state.
    assert (original / "native/checkpoints/last.ckpt").stat().st_ino != (a.out / "formal/native/checkpoints/last.ckpt").stat().st_ino
    os.sync()
    from research.r45.storage_recopy import digest as storage_digest
    copy_checks = {}
    for name in ("last.ckpt", "best.ckpt", "best.r45-rng.pt", "last.r45-rng.pt"):
        relative = Path("native/checkpoints") / name
        expected = before[str((original / relative).relative_to(ROOT))]
        checks = {"buffered": storage_digest(a.out / "formal" / relative),
                  "direct": storage_digest(a.out / "formal" / relative, direct=True)}
        assert all(value == expected for value in checks.values()), (name, checks, expected)
        copy_checks[name] = checks
    write(a.out / "preflight.json", {"passed": True, "checkpoint_sha256": pause["checkpoint_sha256"],
          "source_hashes": {n: digest(ROOT / "research/r45" / n) for n in BOUND},
          "storage_guard_sha256": digest(ROOT / "research/r45/linux_checkpoint_integrity.py"),
          "upstream_files": len(upstream["files"]), "scoring_report_sha256": digest(a.scoring / "report.json"),
          "scoring_report": str(a.scoring / "report.json"), "copied_checkpoint_reads": copy_checks,
          "storage_report": str(storage_report),
          "storage_report_sha256": digest(storage_report)})


def resources(out, stop):
    import psutil
    process = psutil.Process()
    with (out / "resources.jsonl").open("a") as stream:
        while not stop.is_set():
            mem = psutil.virtual_memory()
            procs = [process, *process.children(recursive=True)]
            rss = 0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            row = {"time": time.time(), "rss_tree_mib": rss / 2**20,
                   "host_available_mib": mem.available / 2**20, "host_used_mib": mem.used / 2**20,
                   "swap_used_mib": psutil.swap_memory().used / 2**20}
            try:
                text = subprocess.check_output(["nvidia-smi", "-i", "0",
                    "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=10)
                row.update(zip(("gpu_util", "vram_mib", "power_w", "temperature_c"),
                               [float(x.strip()) for x in text.strip().split(",")]))
            except (ValueError, subprocess.SubprocessError):
                row["gpu_sample_failed"] = True
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            stop.wait(2)


def train(a):
    import torch
    from research.r45.linux_runtime import install_ema_compat
    install_ema_compat()
    from research.r45 import runtime as R
    from lightly_train._commands import train_task_helpers as H
    from lightly_train._task_models.ltdetr_object_detection.train_model import LTDETRObjectDetectionTrain
    from research.r45.portable_data import PortableCollate
    from research.r45 import state_audit
    fingerprint = state_audit.optimizer_fingerprint
    fingerprint_calls = 0
    def recorded_fingerprint(state):
        nonlocal fingerprint_calls
        result = fingerprint(state)
        fingerprint_calls += 1
        write(a.out / f"fingerprint-{fingerprint_calls}.json", result)
        return result
    state_audit.optimizer_fingerprint = recorded_fingerprint
    out = a.out / "formal"
    original_install = R.install_hooks
    def install(*args, **kwargs):
        tracker = original_install(*args, **kwargs)
        original_resume = H.resume_from_checkpoint
        def resume(*args, **kwargs):
            result = original_resume(*args, **kwargs)
            disk = torch.load(kwargs["checkpoint_path"], map_location="cpu", weights_only=False, mmap=True)
            state = kwargs["state"]
            rng = rng_equal(disk["r45"]["rng"])
            assert all(rng.values()), rng
            live = tracker["model"].state_dict()
            saved = disk["train_model"]
            assert live.keys() == saved.keys()
            model_hashes = {name: tensor_hash(t) for name, t in live.items()}
            assert model_hashes == {name: tensor_hash(t) for name, t in saved.items()}, "model/EMA changed on restore"
            assert state["scheduler"].state_dict() == disk["scheduler"], "scheduler changed on restore"
            live_groups = [{k: v for k, v in g.items() if k != "params"} for g in state["optimizer"].state_dict()["param_groups"]]
            saved_groups = [{k: v for k, v in g.items() if k != "params"} for g in disk["optimizer"]["param_groups"]]
            assert live_groups == saved_groups, "AdamW hyperparameters changed"
            assert tracker["model"].ema_model._updates == state["scheduler"].last_epoch == state["step"] + 1 == 1614
            assert all(p.grad is None for p in tracker["model"].parameters())
            assert all(rng_equal(disk["r45"]["rng"]).values()), "audit consumed training RNG"
            write(a.out / "exact-restore.json", {"passed": True, "rng": rng, "model_ema_tensor_hashes": model_hashes,
                  "model_ema_tensors": len(model_hashes), "optimizer_groups_exact": True,
                  "scheduler_exact": True, "no_pending_gradients": True, "step": 1614,
                  "cursor": tracker["sampler"].cursor, "best": disk["r45"]["best"]["step"]})
            write(out / "PAUSE_REQUESTED", {"after_step": 1615, "reason": "isolated-linux-admission"})
            return result
        H.resume_from_checkpoint = resume
        original_step = LTDETRObjectDetectionTrain.training_step
        replayed = False
        def step(self, fabric, batch, step):
            nonlocal replayed
            if not replayed:
                wrapped = tracker["wrapped"]
                ordinal, index = int(batch["r45_ordinal"][0]), int(batch["r45_index"][0])
                again = PortableCollate("train", wrapped.native.transform.transform_args)([wrapped[(index, ordinal)]])
                same = all(torch.equal(again[k][0], batch[k][0].cpu()) for k in ("image", "bboxes", "classes"))
                assert same and ordinal == 25824
                write(a.out / "worker-replay.json", {"ordinal": ordinal, "index": index, "main_equals_worker": same})
                replayed = True
            return original_step(self, fabric, batch, step)
        LTDETRObjectDetectionTrain.training_step = step
        return tracker
    R.install_hooks = install
    stop = threading.Event()
    monitor = threading.Thread(target=resources, args=(a.out, stop), daemon=True)
    monitor.start()
    try:
        R.train(argparse.Namespace(out=out, size="large", smoke=False, resume=True, dataset_root=a.dataset_root))
    finally:
        stop.set()
        monitor.join(timeout=12)


def verify(a):
    import statistics
    from research.r45.portable_data import _permutation
    out = a.out / "formal"
    original = json.loads((a.out / "original-assets.json").read_bytes())
    assert all(digest(ROOT / p) == h for p, h in original.items()), "original asset modified"
    all_rows = [json.loads(x) for x in (out / "updates.jsonl").read_text().splitlines()]
    rows = [r for r in all_rows if r["step"] > 1614]
    assert [r["step"] for r in rows] == [1615, 1616]
    assert [r["consumed_samples"] for r in rows] == [25840, 25856]
    assert [r["microbatches_this_process"] for r in rows] == [16, 32]
    previous = next(r for r in all_rows if r["step"] == 1614)
    for row in rows:
        n = row["step"]
        assert row["adam_steps"] == [n] and row["ema_updates"] == row["scheduler_step"] == n
        assert row["lr_used"] == previous["lr_next"]
        assert len(row["samples"]) == 16
        for ordinal, index, *_ in row["samples"]:
            assert index == _permutation(1400, 45, ordinal // 1400)[ordinal % 1400]
        previous = row
    assert [s[0] for r in rows for s in r["samples"]] == list(range(25824, 25856))
    pause = json.loads((out / "pause_complete.json").read_bytes())
    assert pause["optimizer_steps"] == 1616 and pause["consumed_samples"] == 25856
    assert digest(out / "native/checkpoints/last.ckpt") == pause["checkpoint_sha256"]
    audit = json.loads((out / "last-optimizer-audit.json").read_bytes())
    assert audit["exact"] and audit["before"] == audit["serialized"]
    storage_rows = [json.loads(line) for line in (out / "native/storage-integrity.jsonl").read_text().splitlines()]
    assert storage_rows and all(row["passed"] for row in storage_rows)
    saved_last = [row for row in storage_rows if Path(row["path"]).name == "last.ckpt"]
    assert saved_last and saved_last[-1]["direct_sha256"] == saved_last[-1]["buffered_sha256"] == pause["checkpoint_sha256"]
    restore = json.loads((a.out / "exact-restore.json").read_bytes())
    assert restore["passed"]
    assert json.loads((a.out / "worker-replay.json").read_bytes())["main_equals_worker"]
    samples = [json.loads(x) for x in (a.out / "resources.jsonl").read_text().splitlines()]
    training = [s for s in samples if s.get("gpu_util", 0) >= 80]
    result = {"passed": True, "original_assets_unchanged": True, "optimizer_steps": [1615, 1616],
        "preflight": json.loads((a.out / "preflight.json").read_bytes()),
        "compatibility_source_sha256": digest(ROOT / "research/r45/linux_runtime.py"),
        "sample_cursors": [25840, 25856], "exact_restore_report_sha256": digest(a.out / "exact-restore.json"),
        "optimizer_roundtrip_exact": True, "bf16_no_scaler": True, "accumulation": 16,
        "checkpoint_read_paths_verified": True,
        "steady_update_seconds": rows[1]["seconds_since_previous_update"],
        "images_per_second": 16 / rows[1]["seconds_since_previous_update"],
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in rows),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in rows),
        "max_vram_mib": max(s.get("vram_mib", 0) for s in samples),
        "max_power_w": max(s.get("power_w", 0) for s in samples),
        "training_mean_power_w": statistics.mean(s["power_w"] for s in training) if training else None,
        "peak_rss_tree_mib": max(s["rss_tree_mib"] for s in samples),
        "minimum_host_available_mib": min(s["host_available_mib"] for s in samples),
        "scope": "isolated Windows-1614 to Linux-1616 real updates and checkpoint; not a cross-OS bitwise continuation comparison"}
    write(a.out / "accepted.json", result)
    print(json.dumps(result, indent=2))


def guard(a):
    accepted = json.loads((a.out / "accepted.json").read_bytes())
    assert accepted["passed"] and accepted["original_assets_unchanged"]
    assert accepted["optimizer_steps"] == [1615, 1616]
    assert accepted["checkpoint_read_paths_verified"]
    assert accepted["compatibility_source_sha256"] == digest(ROOT / "research/r45/linux_runtime.py")
    assert accepted["preflight"]["storage_guard_sha256"] == digest(ROOT / "research/r45/linux_checkpoint_integrity.py")
    for name, expected in accepted["preflight"]["source_hashes"].items():
        assert digest(ROOT / "research/r45" / name) == expected, name
    assert md.version("torch") == "2.7.1+cu128" and md.version("lightly-train") == "0.18.0"
    report = json.loads((a.scoring / "report.json").read_bytes())
    assert report["passed"] and report["exit_code"] == 0
    assert report["source_sha256"] == digest(ROOT / "research/r45/evaluate.py")
    print("Linux resume admission and current scoring preflight passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "verify", "guard"))
    parser.add_argument("--source", type=Path, default=ROOT / "runs/ops/r45/large-1024-04")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scoring", type=Path)
    parser.add_argument("--storage", type=Path, default=ROOT / "runs/ops/r45-linux-migration/storage-recopy-01")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "datasets/Train2000")
    a = parser.parse_args()
    os.chdir(ROOT)
    for key, value in {"LIGHTLY_TRAIN_MODEL_CACHE_DIR": str(ROOT / "weights/pretrained/ltdetr"),
                       "LIGHTLY_TRAIN_CACHE_DIR": str(ROOT / "cache/r45-linux"),
                       "LIGHTLY_TRAIN_EVENTS_DISABLED": "1", "NO_ALBUMENTATIONS_UPDATE": "1",
                       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ[key] = value
    globals()[a.mode](a)


if __name__ == "__main__":
    main()
