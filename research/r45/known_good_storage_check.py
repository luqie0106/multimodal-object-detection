"""Bounded old-file diagnosis and verified Windows-to-24.04 write/read control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

# This module is copied alongside the standalone reader into current-OS tmpfs.
from storage_readonly_check import digest, identity, mount_info, save

EXPECTED = "a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c"


def discard_file_cache(path):
    with path.open("rb") as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-old", action="store_true")
    args = parser.parse_args()
    assert os.uname().release == "6.8.0-41-generic"
    old_mount = mount_info(args.old)
    win_mount = mount_info(args.windows)
    dest_mount = mount_info(args.destination.parent)
    assert old_mount["source"] == "/dev/sda1" and "ro" in old_mount["options"].split(",")
    assert set(old_mount["options"].split(",")) & {"noload", "norecovery"}
    assert win_mount["source"] == "/dev/nvme0n1p3" and "ro" in win_mount["options"].split(",")
    assert dest_mount["source"] == "/dev/sda3", dest_mount
    assert mount_info(args.out.parent)["fstype"] == "tmpfs"
    assert not args.destination.exists()
    args.out.mkdir(exist_ok=False)
    pause = args.windows.parents[2] / "pause_complete.json"
    assert json.loads(pause.read_bytes())["checkpoint_sha256"] == EXPECTED
    started = time.time()
    rows = []
    save(args.out / "inventory.json", {"kernel": os.uname().release,
        "cmdline": Path("/proc/cmdline").read_text().strip(),
        "old_mount": old_mount, "windows_mount": win_mount, "new_mount": dest_mount,
        "old_identity": identity(args.old), "windows_identity": identity(args.windows),
        "old": str(args.old), "windows": str(args.windows), "destination": str(args.destination),
        "expected_sha256": EXPECTED, "file_cache_eviction": "explicitly authorized per-file POSIX_FADV_DONTNEED only",
        "global_cache_eviction": False, "started_at": started})

    def check(path, phase, round_number, mode):
        before = identity(path)
        if mode == "file-cache-discard-then-buffered":
            discard_file_cache(path)
        value = digest(path, direct=mode == "O_DIRECT-aligned-readv")
        row = {"phase": phase, "round": round_number, "method": mode, "path": str(path),
               "sha256": value, "matches_expected": value == EXPECTED,
               "identity_unchanged": identity(path) == before, "at": time.time()}
        rows.append(row)
        save(args.out / "read-checks.json", rows)
        print(json.dumps(row), flush=True)
        assert row["identity_unchanged"]
        return value

    try:
        # Old bytes may be persistently wrong. Diagnose without requiring them
        # to become the original; only variability aborts this diagnostic.
        old_hash = None
        for n in (() if args.skip_old else range(1, 4)):
            for mode in ("buffered-read", "O_DIRECT-aligned-readv", "file-cache-discard-then-buffered"):
                value = check(args.old, "old-file-diagnostic", n, mode)
                if old_hash is None:
                    old_hash = value
                if value != old_hash:
                    raise RuntimeError("Old-file bytes vary across read methods/rounds; stop before copying")
        save(args.out / "old-file-result.json", {"skipped": args.skip_old, "stable_observed_content": None if args.skip_old else True, "checks": 0 if args.skip_old else 9,
            "sha256": old_hash, "matches_original": old_hash == EXPECTED,
            "interpretation": "Same bytes across buffered/direct/per-file-cache-discard reads; supports fixed existing content, not random change within this bounded test."})

        for mode in ("buffered-read", "O_DIRECT-aligned-readv"):
            assert check(args.windows, "windows-original", 1, mode) == EXPECTED, "Windows source does not match pause receipt"

        # Deliberately use a regular bounded read/write copy (no reflink or
        # copy_file_range); fsync both file and directory before readback.
        h = hashlib.sha256()
        copied = 0
        with args.windows.open("rb") as source, args.destination.open("xb") as target:
            for block in iter(lambda: source.read(8 << 20), b""):
                h.update(block)
                target.write(block)
                copied += len(block)
            target.flush()
            os.fsync(target.fileno())
        fd = os.open(args.destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.sync()
        assert h.hexdigest() == EXPECTED and copied == args.windows.stat().st_size
        assert identity(args.destination)["device"] != identity(args.windows)["device"]
        save(args.out / "copy.json", {"source_sha256_during_copy": h.hexdigest(), "bytes": copied,
            "destination": str(args.destination), "destination_identity": identity(args.destination),
            "file_and_directory_fsync": True, "sync_completed": True, "new_partition": "/dev/sda3"})
        for n in range(1, 4):
            for mode in ("buffered-read", "O_DIRECT-aligned-readv"):
                assert check(args.destination, "new-partition-readback", n, mode) == EXPECTED, "New-partition readback differs; stop immediately"
        save(args.out / "accepted.json", {"passed": True, "kernel": os.uname().release,
            "old_file_sha256": old_hash, "old_file_stable_checks": 0 if args.skip_old else 9, "old_matches_original": None if args.skip_old else old_hash == EXPECTED,
            "windows_source_matches_receipt": True, "copied_bytes": copied, "new_partition": "/dev/sda3",
            "new_partition_rounds": 3, "new_partition_checks": 6, "all_new_reads_match_original": True,
            "destination": str(args.destination), "seconds": time.time() - started,
            "scope": "One trusted 3.68GB checkpoint, regular write+fsync+sync, 3 rounds buffered/direct reads; bounded stability evidence, not full-system certification."})
    except BaseException as error:
        save(args.out / "failed.json", {"passed": False, "error": str(error), "completed_checks": len(rows),
            "last_check": rows[-1] if rows else None, "seconds": time.time() - started})
        raise


if __name__ == "__main__":
    main()
