#!/usr/bin/env python3
"""Collect a small, hash-bound archive of the completed RPSB/RGB-only 60e run.

This copies receipts, source identities, epoch records, scalar update logs and
stage stdout/stderr from the already completed TX run. Checkpoints and large
candidate banks stay on TX. No work is launched on TX other than a low-priority
read-only audit and tar stream.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


REMOTE_AUDIT = r'''import hashlib, io, json, os, sys, tarfile, time
from pathlib import Path

base = Path(sys.argv[1]).resolve(strict=True)
relbase = Path("runs/ops/rpsb-train-20261208")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = []
for top in ("admission_chain.sh", "formal_chain.sh", "chain_complete.txt", "checks-01",
            "rpsb-60", "rgb-60", "post-rpsb", "post-rgb"):
    p = base / top
    if p.is_file(): candidates = [p]
    elif p.is_dir(): candidates = sorted(x for x in p.rglob("*") if x.is_file())
    else: candidates = []
    for f in candidates:
        rel = f.relative_to(base).as_posix()
        if "/source/" in "/" + rel + "/": continue
        if f.suffix in (".pt", ".pth") or f.name.endswith("candidates.json.gz"): continue
        if f.suffix == ".gz": continue
        files.append((rel, f))
files = sorted(dict(files).items())

def read_json(rel):
    p = base / rel
    return json.loads(p.read_text()) if p.is_file() else None

checks = []
chain = (base / "chain_complete.txt").read_text().strip() if (base / "chain_complete.txt").exists() else "MISSING"
checks.append({"check": "formal_chain", "observed": chain, "pass": chain == "done"})
for arm in ("rpsb", "rgb"):
    run = read_json(f"{arm}-60/complete.json")
    post = read_json(f"post-{arm}/current/archive/complete.json")
    required = {"status": "complete", "exit_code": 0, "epochs": 60, "run_iter": 42000, "ema_updates": 42000}
    ok = bool(run) and all(run.get(k) == v for k, v in required.items()) and run.get("arm") == arm
    checks.append({"check": f"{arm}_train_complete", "pass": ok, "observed": run})
    train_exit_path = base / f"{arm}-60/logs/exit_code.txt"
    train_exit = train_exit_path.read_text().strip() if train_exit_path.is_file() else None
    checks.append({"check": f"{arm}_train_exit_code", "pass": train_exit == "0", "observed": train_exit})
    po = bool(post) and post.get("status") == "complete" and post.get("exit_code") == 0 and post.get("arm") == arm
    checks.append({"check": f"{arm}_post_complete", "pass": po, "observed": post})
    attempt = f"post-{arm}/current"
    codes = {}
    for stage in ("export", "score", "archive"):
        p = base / attempt / f"{stage}.exit_code.txt"
        if p.is_file():
            try: codes[stage] = int(p.read_text().strip())
            except ValueError: codes[stage] = p.read_text().strip()
        else: codes[stage] = None
    checks.append({"check": f"{arm}_post_stage_exit_codes", "pass": all(codes[k] == 0 for k in codes), "observed": codes})
    outer_exit_path = base / f"post-{arm}.exit_code.txt"
    outer_exit = outer_exit_path.read_text().strip() if outer_exit_path.is_file() else None
    checks.append({"check": f"{arm}_post_chain_exit_code", "pass": outer_exit == "0", "observed": outer_exit})

# Hash files smaller than 32 MiB plus final EMA files and all exported prediction banks.
inventory = []
for rel, p in files:
    size = p.stat().st_size
    inventory.append({"path": str(relbase / rel), "size_bytes": size, "sha256": sha(p)})
for arm in ("rpsb", "rgb"):
    for rel in (f"{arm}-60/final-ema.pth",):
        p = base / rel
        inventory.append({"path": str(relbase / rel), "size_bytes": p.stat().st_size,
                          "sha256": sha(p) if p.is_file() else None, "classification": "checkpoint retained on TX"})
    export = base / f"post-{arm}/current/export"
    for mode in sorted(x for x in export.iterdir() if x.is_dir()) if export.is_dir() else []:
        p = mode / "candidates.json.gz"
        if p.is_file():
            inventory.append({"path": str(relbase / p.relative_to(base)), "size_bytes": p.stat().st_size,
                              "sha256": sha(p), "classification": "candidate bank retained on TX"})

inventory_sha = {item["path"]: item["sha256"] for item in inventory}
for arm in ("rpsb", "rgb"):
    complete = read_json(f"{arm}-60/complete.json") or {}
    ema_path = f"{relbase}/{arm}-60/final-ema.pth"
    ema_actual = inventory_sha.get(ema_path)
    checks.append({"check": f"{arm}_final_ema_matches_complete_receipt",
                   "pass": bool(ema_actual) and ema_actual == complete.get("final_ema_sha256"),
                   "observed": {"inventory_sha256": ema_actual,
                                "complete_sha256": complete.get("final_ema_sha256")}})
    export = base / f"post-{arm}/current/export"
    for mode in sorted(x.name for x in export.iterdir() if x.is_dir()) if export.is_dir() else []:
        report_path = export / mode / "report.json"
        candidate_path = export / mode / "candidates.json.gz"
        if not candidate_path.is_file():
            continue
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        candidate_inventory_path = f"{relbase}/post-{arm}/current/export/{mode}/candidates.json.gz"
        candidate_sha = inventory_sha.get(candidate_inventory_path)
        checks.append({"check": f"{arm}_{mode}_candidate_matches_export_receipt",
                       "pass": bool(candidate_sha) and candidate_sha == report.get("candidate_sha256"),
                       "observed": {"inventory_sha256": candidate_sha,
                                    "export_report_sha256": report.get("candidate_sha256")}})

    sums_path = base / f"post-{arm}/current/archive/SHA256SUMS"
    sums = {}
    if sums_path.is_file():
        for line in sums_path.read_text().splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                sums[parts[1].lstrip("* ")] = parts[0]
    candidates_ok = True
    for mode in ("real", "off", "zero_keepmask", "shuffle_keepmask") if arm == "rpsb" else ("real",):
        key = f"export/{mode}/candidates.json.gz"
        expected = inventory_sha.get(f"{relbase}/post-{arm}/current/export/{mode}/candidates.json.gz")
        candidates_ok &= expected is not None and sums.get(key) == expected
    score_sha = sha(base / f"post-{arm}/current/score/score.json")
    candidate_score_ok = sums.get("score/score.json") == score_sha
    ema_sum = next((value for path, value in sums.items() if path.endswith("/final-ema.pth")), None)
    complete_sum = next((value for path, value in sums.items() if path.endswith("/complete.json")), None)
    checks.append({"check": f"{arm}_archive_sha256sums_bind_outputs",
                   "pass": candidates_ok and candidate_score_ok and ema_sum == ema_actual
                           and complete_sum == sha(base / f"{arm}-60/complete.json"),
                   "observed": {"sha256sum_entries": len(sums), "candidate_banks_match": candidates_ok,
                                "score_matches": candidate_score_ok, "final_ema_matches": ema_sum == ema_actual,
                                "train_complete_matches": complete_sum == sha(base / f"{arm}-60/complete.json")}})

score_data = {}
for arm in ("rpsb", "rgb"):
    p = base / f"post-{arm}/current/score/score.json"
    if p.is_file():
        d = json.loads(p.read_text())
        score_data[arm] = {"path": str(relbase / p.relative_to(base)), "sha256": sha(p),
                           "scope": d.get("scope"), "bootstrap": d.get("bootstrap"),
                           "metrics": d.get("metrics"), "pairs": d.get("pairs")}

def is_raw(rel):
    p = Path(rel)
    if p.parts[0] in ("rpsb-60", "rgb-60"):
        return p.name.startswith("epoch-") or p.name == "updates.jsonl" or ("logs" in p.parts and p.suffix == ".log")
    if p.parts[0] in ("post-rpsb", "post-rgb"):
        return p.suffix == ".log"
    return p.parts[0] == "checks-01" and p.suffix == ".log"

raw_paths = [rel for rel, _ in files if is_raw(rel)]
receipt_paths = [rel for rel, _ in files if not is_raw(rel)]
manifest = {"schema": "mmd-rpsb-final60-archive-v1", "created_unix": time.time(),
            "host": "tx", "remote_root": str(base), "run_root": str(relbase),
            "checks": checks, "all_checks_pass": all(x["pass"] for x in checks),
            "training_and_scoring": score_data, "inventory": inventory,
            "receipt_payload": receipt_paths, "raw_payload": raw_paths,
            "excluded_large_assets": "All .pt/.pth checkpoints and candidates.json.gz files remain on TX and are bound by SHA256 inventory/complete receipts."}
tar = tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz")
raw = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
info = tarfile.TarInfo("archive_manifest.json"); info.size = len(raw); info.mtime = int(time.time())
tar.addfile(info, io.BytesIO(raw))
for rel, p in files:
    category = "raw" if is_raw(rel) else "evidence"
    tar.add(str(p), arcname=f"{category}/{relbase / rel}", recursive=False)
tar.close()
'''


def file_record(path: Path, base: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return {"path": path.relative_to(base).as_posix(), "size_bytes": path.stat().st_size,
            "sha256": h.hexdigest()}


def refresh_local_receipt(output: Path, raw_output: Path, manifest: dict, remote_exit_code: int = 0) -> dict:
    receipt_path = output / "local_archive_receipt.json"
    local_files = [file_record(p, output) for p in sorted(output.rglob("*"))
                   if p.is_file() and p.name not in ("archive_manifest.json", "local_archive_receipt.json")]
    raw_files = [file_record(p, raw_output) for p in sorted(raw_output.rglob("*")) if p.is_file()]
    local_evidence = {x["path"]: x for x in local_files}
    local_raw = {x["path"]: x for x in raw_files}
    raw_paths = set(manifest.get("raw_payload", []))
    expected_evidence, expected_raw = set(), set(raw_paths)
    evidence_mismatches, raw_mismatches = [], []
    for item in manifest.get("inventory", []):
        if item.get("classification"):
            continue
        remote_path = item["path"]
        rel = Path(remote_path).relative_to("runs/ops/rpsb-train-20261208").as_posix()
        if rel in raw_paths:
            expected_raw.add(rel)
            observed = local_raw.get(rel)
        else:
            local_path = f"receipts/{remote_path}"
            expected_evidence.add(local_path)
            observed = local_evidence.get(local_path)
        if (observed is None or observed["size_bytes"] != item["size_bytes"]
                or observed["sha256"] != item["sha256"]):
            (raw_mismatches if rel in raw_paths else evidence_mismatches).append(remote_path)
    evidence_unexpected = sorted(set(local_evidence) - expected_evidence)
    raw_unexpected = sorted(set(local_raw) - expected_raw)
    set_mismatch = sorted((expected_evidence - set(local_evidence)) | (expected_raw - set(local_raw)))
    evidence_mismatches.extend(f"unexpected local evidence: {p}" for p in evidence_unexpected)
    raw_mismatches.extend(f"unexpected local raw payload: {p}" for p in raw_unexpected)
    for path in set_mismatch:
        (raw_mismatches if path in expected_raw else evidence_mismatches).append(f"missing local payload: {path}")
    mismatches = [*evidence_mismatches, *raw_mismatches]
    archive_manifest = output / "archive_manifest.json"
    result = {
        "schema": "mmd-rpsb-final60-local-archive-v1",
        "remote_exit_code": remote_exit_code,
        "all_remote_checks_pass": bool(manifest.get("all_checks_pass")),
        "archive_manifest": {"path": "archive_manifest.json", "sha256": file_record(archive_manifest, output)["sha256"]},
        "evidence_files": local_files,
        "raw_archive_root": str(raw_output),
        "authoritative_raw_archive": str(raw_output),
        "raw_files": raw_files,
        "previous_copy_preserved": "runs/archive/rpsb-train-20261208",
        "previous_copy_note": "An earlier local copy was retained with an extra remote-root directory prefix; it was not deleted. The -verified directory is the canonical raw archive.",
        "evidence_file_hashes_match_manifest": not evidence_mismatches,
        "raw_file_hashes_match_manifest": not raw_mismatches,
        "verified_evidence_files": len(expected_evidence) - len(evidence_unexpected),
        "verified_raw_files": len(expected_raw) - len(raw_unexpected),
        "payload_copies_match_remote_sha256": not mismatches,
        "copy_mismatches": mismatches,
    }
    tmp = receipt_path.with_name(receipt_path.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="tx")
    ap.add_argument("--remote-root", default="/home/luqie/projects/mmd/runs/ops/rpsb-train-20261208")
    ap.add_argument("--output", type=Path, default=Path("docs/evidence/rpsb_final60_archive"))
    ap.add_argument("--raw-output", type=Path, default=Path("runs/archive/rpsb-train-20261208-verified"))
    ap.add_argument("--refresh-receipt-only", action="store_true",
                    help="Rehash the existing local manifest payload without contacting TX or copying files")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.raw_output.mkdir(parents=True, exist_ok=True)
    if args.refresh_receipt_only:
        manifest_path = args.output / "archive_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        result = refresh_local_receipt(args.output, args.raw_output, manifest)
        print(json.dumps({"evidence_files": len(result["evidence_files"]),
                          "raw_files": len(result["raw_files"]),
                          "verified_evidence_files": result["verified_evidence_files"],
                          "verified_raw_files": result["verified_raw_files"],
                          "evidence_file_hashes_match_manifest": result["evidence_file_hashes_match_manifest"],
                          "raw_file_hashes_match_manifest": result["raw_file_hashes_match_manifest"],
                          "payload_copies_match_remote_sha256": result["payload_copies_match_remote_sha256"],
                          "copy_mismatches": result["copy_mismatches"]}, indent=2))
        return 0 if result["payload_copies_match_remote_sha256"] else 2
    remote_root = str(Path(args.remote_root))
    command = ["ssh", args.host, "nice", "-n", "19", "ionice", "-c", "3", "python3", "-", remote_root]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin and proc.stdout and proc.stderr
    proc.stdin.write(REMOTE_AUDIT.encode())
    proc.stdin.close()
    manifest = None
    with tarfile.open(fileobj=proc.stdout, mode="r|gz") as archive:
        for member in archive:
            if member.name.startswith("raw/"):
                raw_prefix = "raw/runs/ops/rpsb-train-20261208/"
                target = args.raw_output / (member.name[len(raw_prefix):] if member.name.startswith(raw_prefix)
                                            else member.name[len("raw/"):])
            elif member.name.startswith("evidence/"):
                target = args.output / "receipts" / member.name[len("evidence/"):]
            else:
                target = args.output / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                continue
            if member.name == "archive_manifest.json":
                payload = source.read()
                target.write_bytes(payload)
                manifest = json.loads(payload)
            else:
                with target.open("wb") as dest:
                    while chunk := source.read(1024 * 1024):
                        dest.write(chunk)
    stderr = proc.stderr.read().decode(errors="replace")
    code = proc.wait()
    if code != 0:
        print(f"remote archive audit exited {code}: {stderr[-2000:]}", file=sys.stderr)
        return code
    if manifest is None:
        print(f"archive manifest missing; remote stderr: {stderr[-2000:]}", file=sys.stderr)
        return 70
    result = refresh_local_receipt(args.output, args.raw_output, manifest, remote_exit_code=code)
    print(json.dumps({"remote_exit_code": code, "all_checks_pass": manifest["all_checks_pass"],
                      "checks": manifest["checks"],
                      "payload_files": len(manifest["receipt_payload"]) + len(manifest["raw_payload"]),
                      "raw_payload_files": len(manifest["raw_payload"]),
                      "payload_copies_match_remote_sha256": result["payload_copies_match_remote_sha256"],
                      "copy_mismatches": result["copy_mismatches"],
                      "inventory_files": len(manifest["inventory"]), "output": str(args.output)},
                     ensure_ascii=False, indent=2))
    return 0 if manifest["all_checks_pass"] and result["payload_copies_match_remote_sha256"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
