"""One HSE pack from the original Train1400 IRX Real anchor, no new inference."""
import hashlib
import json
import os
import resource
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

ID = "P13-swap3-IRX-real"
BASELINE = ID + "-SAM33-Agree20"
HG1 = "cda16af1a8ad5303604d8e600bb62c87a5d12373"
SOURCE = "dc87f9b27e36f4efa2faca2d095a496156323ae4"
FROZEN = {
    "hs": "4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a",
    "ref": "21de318e8110e54bc97b775b12bf2357827a253fd5ca2f43e33496eccbc4fb8b",
    "s0": "b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74",
    "fusion_manifest": "a452f090f0eb40d28e74f98ab22eeb7cc9491cae699e7a22e4b20e771e831c69",
    "agree_manifest": "6f809ca7770395e462bc8d4d8e82f40a42c5a6b60e6ae6d23d31b077d984346f",
    "cache": "a82f46e53cfb321fb2b2acbe3e79b8b5f3ea85f2896b9ff4a70a1e57e9bf8413",
    "member": "e5dd5f7747ceb475283a87e56779a329197c0cbc9094a01e70cdb36c13699025",
    "member_checkpoint": "1fbfbf7f325660cd2eba5c94a946661b79fce98f2b2ab000c70d1c239e31f937",
    "member_native_top300": "e7e366ae306a447a2053df772b18c6a7264decd4ee097cc22dc0fe83b20e00b4",
    "member_export": "65fe90f4d86f53f38b14126f71d2909528ddea6b77c97ba281da8339d10b7d5e",
    "member_adapter": "3f9b4b2bdaecb624041c4bdaae47bd84720e56397d80d6cc49cf31f17c9fa3a7",
    "irx_checkpoint": "1eb8c4543b8855915ea87bd4a901809acdcffc7fb95d0d6aa43d67ccb6ebb826",
    "hedge": "775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1",
    "protocol": "a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104",
    "rule": "07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da",
    "identity": "247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931",
    "rules_pdf": "d55bef9b7906fdd002cdfcd3dcfe71cceb7388f83f22d9fea1e30538d4cc84f2",
}
RUN = Path(__file__).resolve().parents[1]
LIMIT_DISK = int(.30 * 2**30)
LIMIT_MEMORY = 2**31
START = time.monotonic()


def require(test, why):
    if not test:
        raise RuntimeError(why)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(path, expected, what):
    require(sha(path) == expected, f"{what} SHA mismatch")


def simple_read(path):
    return json.loads(path.read_text())


def cpu_stop(signum, frame):
    raise RuntimeError("Process CPU time guard reached")


def allocated(path):
    return sum(p.stat().st_blocks * 512 for p in [path, *path.rglob("*")])


def read_limits():
    line = next(row for row in Path("/proc/self/cgroup").read_text().splitlines() if row.startswith("0::"))
    cg = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    quota, interval = (cg / "cpu.max").read_text().split()
    require(quota != "max" and int(quota) <= int(interval), "No one-CPU cgroup quota")
    require(int((cg / "memory.max").read_text()) <= LIMIT_MEMORY, "MemoryMax exceeds 2 GiB")
    require(int((cg / "memory.swap.max").read_text()) == 0, "No-swap guard absent")
    require(len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 19, "Not isolated to a low-priority single CPU")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU not hidden")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Missing one-thread guard: {key}")
    signal.signal(signal.SIGXCPU, cpu_stop)
    resource.setrlimit(resource.RLIMIT_CPU, (116, 118))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 2**20, 32 * 2**20))
    return cg


def usage(cg):
    values = dict(row.split() for row in (cg / "cpu.stat").read_text().splitlines())
    return float(values["usage_usec"]) / 1e6, int((cg / "memory.peak").read_text())


def run():
    cg = read_limits()
    require(not (RUN / "delivery").exists(), "One-shot delivery path already exists")
    rules_path = RUN / "source/eligibility.json"
    rules_sha = os.environ["MMD_HSE_RULES_SHA256"]
    require(len(rules_sha) == 64, "No verified eligibility hash")
    pin(rules_path, rules_sha, "Competition eligibility")
    rules = simple_read(rules_path)
    require(rules["project_id"] == 10900305 and rules["rules_checked_for_local_candidate"] is True
            and rules["known_multihypothesis_conflict"] is False and rules["retains_best_score"] is True
            and rules["course_rules_pdf_sha256"] == FROZEN["rules_pdf"]
            and rules["submit_quota_verified"] is False
            and rules["quota_status"] == "unverified_waived_for_offline_package_only"
            and rules["offline_quota_waiver_message_id"] == "Sentinel_8f2a8b077c348191b0db7fd928f6ece6"
            and rules["submission_authorized"] is False,
            "Competition rules or express offline-only quota waiver not confirmed")

    # Only the dispatched service, after the above gates, opens official Test1000-derived assets.
    root = Path.cwd()
    prod = root / "runs/production"
    anchor = prod / "irx-fixed-20261214b"
    old = prod / "kiro-hg1-20261213a"
    g1 = root / "runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
    ref = anchor / "delivery" / BASELINE / "results.zip"
    hs = anchor / "delivery" / (BASELINE + "-HS") / "results.zip"
    s0 = anchor / "fusion" / ID / "fused_predictions.json.gz"
    cache = anchor / "geometry-cache" / ID
    member = old / "ecdet-member.json.gz"
    identity = root / "runs/data/mmd-test1000-identity/identity.json"
    fusion = s0.parent / "manifest.json"
    agree = ref.parent / "manifest.json"
    for key, path in (("ref", ref), ("hs", hs), ("s0", s0), ("member", member),
                      ("identity", identity), ("fusion_manifest", fusion), ("agree_manifest", agree)):
        pin(path, FROZEN[key], key)
    m = simple_read(old / "member.json")
    for k, fk in (("member_sha256", "member"), ("raw_sha256", "member_native_top300"),
                  ("export_sha256", "member_export"), ("adapter_sha256", "member_adapter")):
        require(m[k] == FROZEN[fk], f"HE member provenance mismatch: {k}")
    require((m["images"], m["floor"], m["class_aware_nms"], m["top100_rows"], m["exit_code"])
            == (1000, .001, .7, 99985, 0) and m["cuda_initialized"] is False, "Wrong HE member filter")
    f, p = simple_read(fusion), simple_read(agree)
    require(f["exit_code"] == p["exit_code"] == 0 and p["id"] == BASELINE and p["parent"] == ID
            and f["arm"]["total_weight"] == 46.5 and f["arm"]["weight"] == 2
            and f["full_inputs"]["ECDetFull"]["checkpoint_sha256"] == FROZEN["member_checkpoint"],
            "Wrong Real anchor or Full50 fallback")
    x = f["extra_input"]
    require(x["checkpoint_sha256"] == FROZEN["irx_checkpoint"] and x["ema_updates"] == 35000
            and x["identity_sha256"] == FROZEN["identity"]
            and (x["train_split"], x["ir_mode"], x["ema_used"]) == ("Train1400", "real", True)
            and (p["sam_alpha"], p["agree_strength"], p["agree_floor"]) == (.33, .20, .001)
            and p["results_sha256"] == FROZEN["ref"]
            and p["parent_bank_sha256"] == FROZEN["s0"], "Wrong production endpoint or SAM33/Agree20")

    sys.path[:0] = [str(old / "research/kiro/hedge"), str(g1), str(root)]
    import hedge as H
    C, _, R, _ = H.setup(g1)
    from e05_competition_eval import top_predictions
    from make_results_zip import check_archive
    from r15_score import read
    from r32_cross_package import results_audit
    pin(Path(H.__file__), FROZEN["hedge"], "Original HG1")
    pin(H.PROTOCOL, FROZEN["protocol"], "Original HG1 protocol")
    pin(Path(R.__file__), FROZEN["rule"], "Original SAM rule")
    hp = H.config()["hedge"]
    require((hp["lambda"], hp["min_iou_to_primary"], hp["max_iou_to_primary"]) == (.03, .50, .995),
            "Changed HG1 dose or IoU")
    stems = list(read(s0))
    official = {Path(n).stem for n in simple_read(identity)["official_visible_ids"]}
    require(len(stems) == len(official) == 1000 and set(stems) == official, "Test1000 identity mismatch")
    digest = hashlib.sha256()
    for stem in stems:
        path = C.evidence_path(cache, stem)
        for item in (path, path.with_suffix(".agree.npy")):
            digest.update(bytes.fromhex(sha(item)))
    require(digest.hexdigest() == p["cache_sha256"] == FROZEN["cache"], "Real anchor prompt/Agree20 cache mismatch")
    parents = check_archive(ref, stems)
    require(sum(map(len, parents.values())) == 99980
            and all(b == top_predictions(b) for b in parents.values()), "Original parent row order invalid")
    assemble, hedges = H.assemble, H.hedges
    audit, pending = [], []
    source_counts = {}

    def sourced(*args, **kwargs):
        rows = hedges(*args, **kwargs)
        pending.append(rows)
        return rows

    def audited(prim, extra, limit=100):
        pred, flags = assemble(prim, extra, limit)
        keep = [b for b, flag in zip(pred, flags) if not flag]
        require(limit == 100 and keep == prim[:len(keep)] and pred == top_predictions(prim + extra),
                "Primary row order or stable Top100 differs")
        sources = ("SAM",) if len(pending) == 1 else ("SAM", "ECDetFull")
        require(len(sources) == len(pending) and sum(map(len, pending)) == len(extra),
                "HG1 source calls out of order")
        origin = {id(box): name for name, rows in zip(sources, pending) for box in rows}
        for name, rows in zip(sources, pending):
            source_counts.setdefault(name, {"built": 0, "in_top100": 0})["built"] += len(rows)
        for box, flag in zip(pred, flags):
            if flag:
                source_counts[origin[id(box)]]["in_top100"] += 1
        pending.clear()
        audit.append((flags, len(keep)))
        return pred, flags

    H.hedges, H.assemble = sourced, audited

    def emit(arm, at, fallback):
        audit.clear()
        source_counts.clear()
        H.cmd_produce(SimpleNamespace(arm=arm, s0=s0, package=ref, member=fallback, member_selector="",
                      source_name="base", intensity=.33, evidence=cache, samg1=g1, out=at))
        receipt = read(at / "receipt.json")
        qa = results_audit(at / "results.zip", stems)
        counts = receipt["counts"]
        require(len(audit) == 1000 and receipt["exit_code"] == 0 and receipt["lambda"] == .03
                and receipt["iou_window"] == [.50, .995]
                and qa["boxes"] == receipt["archive_boxes"]
                == counts["primaries"] - counts["primaries_displaced"] + counts["hedges_in_top100"],
                f"{arm} global receipt mismatch")
        with ZipFile(ref) as orig, ZipFile(at / "results.zip") as new:
            require(new.testzip() is None and len(new.namelist()) == 1000, f"{arm} CRC or count failed")
            for stem, (flags, nkeep) in zip(sorted(stems), audit):
                name = stem + ".txt"
                lines = new.read(name).splitlines()
                require(len(flags) == len(lines)
                        and [row for row, flag in zip(lines, flags) if not flag] == orig.read(name).splitlines()[:nkeep],
                        f"{arm} changed a surviving primary")
        require(sum(v["in_top100"] for v in source_counts.values()) == counts["hedges_in_top100"],
                f"{arm} source ledger doesn't sum to the hedge count")
        return counts, qa, max(len(flags) for flags, _ in audit), source_counts.copy()

    disk_start = allocated(RUN)
    with tempfile.TemporaryDirectory(prefix=".admission-hs-", dir=RUN) as temp:
        replay = Path(temp) / "HS"
        c_hs, _, _, hs_sources = emit("HS", replay, None)
        require((c_hs["hedges_built"], c_hs["hedges_in_top100"], c_hs["primaries_displaced"])
                == (94522, 5426, 5406), "HS historical count mismatch")
        with ZipFile(hs) as oldzip, ZipFile(replay / "results.zip") as new:
            require(set(oldzip.namelist()) == set(new.namelist())
                    and all(oldzip.read(name) == new.read(name) for name in new.namelist()),
                    "Original 61.7 HS TXT replay failed")
        require(allocated(RUN) - disk_start <= LIMIT_DISK, "HS replay disk exceeds allocation")

    require(usage(cg)[0] < 95 and time.monotonic() - START < 215, "Insufficient budget remaining for HSE")
    target = RUN / "delivery" / (BASELINE + "-HSE")
    c_hse, qa, max_rows, hse_sources = emit("HSE", target, member)
    zip_path = target / "results.zip"
    zip_sha = sha(zip_path)
    pin(hs, FROZEN["hs"], "Original historical HS after HSE")
    cpu, memory = usage(cg)
    wall = time.monotonic() - START
    disk = allocated(RUN) - disk_start
    require(cpu <= 119 and wall <= 239 and memory <= LIMIT_MEMORY and disk + 8192 <= LIMIT_DISK,
            "Run exhausted cumulative resource limit")
    write_json(RUN / "complete.json", {
        "status": "complete", "exit_code": 0, "submitted": False, "crc_pass": True, "images": 1000,
        "max_rows": max_rows, "zip_path": str(zip_path), "zip_sha256": zip_sha,
        "hs_txt_byte_exact": 1000, "retained_primary_txt_byte_exact": True, "identity_sha256": FROZEN,
        "eligibility_sha256": rules_sha, "hg1_content_commit": HG1, "real_anchor_code_commit": SOURCE,
        "source_sha256": sha(Path(__file__)), "qa": qa, "counts": c_hse, "hs_counts": c_hs,
        "delta_vs_hs": {key: c_hse[key] - value for key, value in c_hs.items()},
        "source_ledger": hse_sources,
        "sam_hs_seats_displaced": hs_sources["SAM"]["in_top100"] - hse_sources["SAM"]["in_top100"],
        "sam_forwards": 0, "detector_forwards": 0, "labels_read": False,
        "scientific_verdict": "unchanged STOP; frozen one-shot engineering exception only",
        "resources": {"cpu_core_seconds": cpu, "service_wall_seconds": wall, "gpu_lock_seconds": 0,
                      "memory_peak_bytes": memory, "disk_bytes": disk + 8192},
    })


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        path = RUN / "failed.json"
        if not path.exists():
            write_json(path, {"status": "failed", "exit_code": 1, "exception": str(exc),
                              "service_wall_seconds": time.monotonic() - START, "submitted": False})
        raise
