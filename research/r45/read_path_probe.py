"""Bounded buffered/direct comparison with byte/page evidence and I/O counters."""
import argparse
from collections import Counter
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import time

EXPECTED = "a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c"


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def identity(p):
    s = p.stat()
    return dict(inode=s.st_ino, device=s.st_dev, size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def snapshot():
    result = {"time": time.time()}
    for name in ("meminfo", "vmstat", "swaps", "diskstats", "pressure/memory", "pressure/io"):
        result[name] = (Path("/proc") / name).read_text()
    processes = {}
    inaccessible = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdecimal():
            continue
        try:
            io = {k: int(v) for k, v in (line.split(":") for line in (p / "io").read_text().splitlines())}
            processes[p.name] = {"name": (p / "comm").read_text().strip(), "io": io}
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            inaccessible += 1
    result.update(processes=processes, inaccessible_process_io=inaccessible)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=False)
    original = identity(a.file)
    env = {"kernel": os.uname().release, "cmdline": Path("/proc/cmdline").read_text(),
           "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
           "path": str(a.file), "identity": original, "expected": EXPECTED,
           "mounts": subprocess.check_output(["findmnt", "-rn", "-o", "SOURCE,TARGET,FSTYPE,OPTIONS"], text=True),
           "usb_path": str(Path("/sys/block/sda/device").resolve()),
           "iommu_type": Path("/sys/bus/pci/devices/0000:65:00.3/iommu_group/type").read_text().strip(),
           "protocol": "max 3 rounds; buffered then O_DIRECT per 8MiB chunk; 4KiB comparison; stop at first failing full pass",
           "cache_eviction": False, "input_writes": False, "added_background_load": False}
    save(a.out / "environment.json", env)
    results = []
    for round_number in range(1, 4):
        before = snapshot()
        save(a.out / f"round-{round_number}-before.json", before)
        hb, hd = hashlib.sha256(), hashlib.sha256()
        bad_pages = []
        flips, page_offsets, run_lengths = Counter(), Counter(), Counter()
        changed_bytes = single_bits = 0
        first_offsets = []
        samples = []
        started = time.monotonic()
        fd = os.open(a.file, os.O_RDONLY | os.O_DIRECT)
        try:
            with a.file.open("rb", buffering=0) as f, mmap.mmap(-1, 8 << 20) as aligned:
                view = memoryview(aligned)
                try:
                    offset = 0
                    while offset < original["size"]:
                        buffered = f.read(8 << 20)
                        n = os.readv(fd, [view])
                        direct = bytes(view[:n])
                        assert len(buffered) == n and n > 0
                        hb.update(buffered)
                        hd.update(direct)
                        if buffered != direct:
                            for local in range(0, n, 4096):
                                b, d = buffered[local:local+4096], direct[local:local+4096]
                                if b == d:
                                    continue
                                page = offset + local
                                bad_pages.append(page // 4096)
                                positions = [i for i, (x, y) in enumerate(zip(b, d)) if x != y]
                                changed_bytes += len(positions)
                                for i in positions:
                                    xor = b[i] ^ d[i]
                                    flips[f"0x{xor:02x}"] += 1
                                    page_offsets[i] += 1
                                    single_bits += int(xor.bit_count() == 1)
                                    if len(first_offsets) < 128:
                                        first_offsets.append({"offset": page+i, "page": page//4096,
                                                              "offset_in_page": i, "buffered": b[i], "direct": d[i], "xor": xor})
                                start = previous = positions[0]
                                for i in positions[1:]:
                                    if i != previous+1:
                                        run_lengths[previous-start+1] += 1
                                        start = i
                                    previous = i
                                run_lengths[previous-start+1] += 1
                                if len(samples) < 256:
                                    stem = f"page-{page:012x}"
                                    (a.out / (stem+".buffered.bin")).write_bytes(b)
                                    (a.out / (stem+".direct.bin")).write_bytes(d)
                                    samples.append({"offset": page, "length": len(b), "stem": stem,
                                                    "buffered_sha256": hashlib.sha256(b).hexdigest(),
                                                    "direct_sha256": hashlib.sha256(d).hexdigest()})
                        offset += n
                finally:
                    view.release()
        finally:
            os.close(fd)
        after = snapshot()
        save(a.out / f"round-{round_number}-after.json", after)
        row = {"round": round_number, "buffered_sha256": hb.hexdigest(), "direct_sha256": hd.hexdigest(),
               "buffered_matches_expected": hb.hexdigest() == EXPECTED, "direct_matches_expected": hd.hexdigest() == EXPECTED,
               "identity_unchanged": identity(a.file) == original,
               "changed_bytes": changed_bytes, "mismatch_pages": bad_pages, "mismatch_page_count": len(bad_pages),
               "single_bit_differences": single_bits, "xor_histogram": dict(flips),
               "offset_in_4k_page_histogram": dict(page_offsets), "contiguous_run_lengths_within_page": dict(run_lengths),
               "first_differences": first_offsets, "saved_page_samples": samples,
               "samples_capped": len(bad_pages) > len(samples), "seconds": time.monotonic()-started}
        results.append(row)
        save(a.out / "results.json", results)
        print(json.dumps({k:v for k,v in row.items() if k not in ("first_differences", "saved_page_samples", "mismatch_pages", "offset_in_4k_page_histogram")}), flush=True)
        if not (row["buffered_matches_expected"] and row["direct_matches_expected"] and row["identity_unchanged"]):
            break
    save(a.out / "complete.json", {"rounds_completed": len(results), "passed": all(
        r["buffered_matches_expected"] and r["direct_matches_expected"] and r["identity_unchanged"] for r in results),
        "expected_rounds": 3, "cache_eviction": False, "input_writes": False})


if __name__ == "__main__":
    main()
