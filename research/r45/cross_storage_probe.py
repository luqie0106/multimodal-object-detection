"""Read the same verified checkpoint through NVMe and USB SSD paths.

No cache eviction and no writes.  Every method compares against the fixed
trusted SHA and, when two paths disagree, saves both complete 4 KiB pages.
"""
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
CHUNK = 8 << 20
PAGE = 4096

def sha(data):
    return hashlib.sha256(data).hexdigest()

def identity(path):
    s = path.stat()
    return {"inode": s.st_ino, "device": s.st_dev, "size": s.st_size,
            "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}

def snapshot():
    return {name: (Path("/proc") / name).read_text()
            for name in ("meminfo", "vmstat", "swaps", "diskstats", "pressure/io")}

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2))

def direct_reader(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    memory = mmap.mmap(-1, CHUNK)
    return fd, memory, memoryview(memory)

def read_direct(fd, view):
    n = os.readv(fd, [view])
    if n <= 0:
        raise RuntimeError(f"unexpected O_DIRECT EOF/status {n}")
    return bytes(view[:n])

def describe_diffs(out, label, offset, left, right):
    pages = []
    changed = 0
    xors = Counter()
    runs = Counter()
    for local in range(0, min(len(left), len(right)), PAGE):
        a, b = left[local:local+PAGE], right[local:local+PAGE]
        if a == b:
            continue
        positions = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if not positions:
            continue
        page_offset = offset + local
        pages.append(page_offset // PAGE)
        changed += len(positions)
        for i in positions:
            xors[f"0x{a[i] ^ b[i]:02x}"] += 1
        start = prev = positions[0]
        for i in positions[1:]:
            if i != prev + 1:
                runs[prev - start + 1] += 1
                start = i
            prev = i
        runs[prev - start + 1] += 1
        stem = f"{label}-page-{page_offset:012x}"
        (out / (stem + ".left.bin")).write_bytes(a)
        (out / (stem + ".right.bin")).write_bytes(b)
    return {"changed_bytes": changed, "mismatch_pages": pages,
            "mismatch_page_count": len(pages), "xor_histogram": dict(xors),
            "contiguous_run_lengths": dict(runs)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nvme", type=Path, required=True)
    p.add_argument("--ssd", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    ni, si = identity(a.nvme), identity(a.ssd)
    assert ni["size"] == si["size"]
    assert ni["size"] == 3679800403
    env = {
        "kernel": os.uname().release,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "nvme": str(a.nvme), "ssd": str(a.ssd), "size": ni["size"],
        "nvme_identity": ni, "ssd_identity": si, "expected_sha256": EXPECTED,
        "cache_eviction": False, "input_writes": False,
        "mounts": subprocess.check_output(["findmnt", "-rn", "-o", "SOURCE,TARGET,FSTYPE,OPTIONS"], text=True),
    }
    save(a.out / "environment.json", env)
    results = []
    found_failure = False
    for method in ("buffered", "direct", "buffered-warm", "buffered-hot"):
        before = snapshot()
        save(a.out / f"{method}-before.json", before)
        nh = hashlib.sha256(); sh = hashlib.sha256()
        mismatch = {"changed_bytes": 0, "mismatch_pages": [], "mismatch_page_count": 0,
                    "xor_histogram": {}, "contiguous_run_lengths": {}}
        started = time.monotonic()
        nf = sf = None
        nfd = sfd = None
        nm = sm = None
        nv = sv = None
        try:
            if method != "direct":
                nf = a.nvme.open("rb", buffering=0)
                sf = a.ssd.open("rb", buffering=0)
                def get(): return nf.read(CHUNK), sf.read(CHUNK)
            else:
                nfd, nm, nv = direct_reader(a.nvme)
                sfd, sm, sv = direct_reader(a.ssd)
                def get():
                    return read_direct(nfd, nv), read_direct(sfd, sv)
            offset = 0
            while offset < ni["size"]:
                n, s = get()
                if not n or not s or len(n) != len(s):
                    raise RuntimeError(f"length mismatch at {offset}: {len(n)} {len(s)}")
                nh.update(n); sh.update(s)
                if n != s:
                    if mismatch["changed_bytes"] == 0:
                        (a.out / f"{method}-first-chunk.left.bin").write_bytes(n)
                        (a.out / f"{method}-first-chunk.right.bin").write_bytes(s)
                        save(a.out / f"{method}-first-chunk.json", {"offset": offset,
                             "left_source": "nvme", "right_source": "ssd",
                             "left_sha256": sha(n), "right_sha256": sha(s)})
                    d = describe_diffs(a.out, f"{method}-{offset:012x}", offset, n, s)
                    mismatch["changed_bytes"] += d["changed_bytes"]
                    mismatch["mismatch_pages"].extend(d["mismatch_pages"])
                    mismatch["mismatch_page_count"] += d["mismatch_page_count"]
                    for key, value in d["xor_histogram"].items():
                        mismatch["xor_histogram"][key] = mismatch["xor_histogram"].get(key, 0) + value
                    for key, value in d["contiguous_run_lengths"].items():
                        mismatch["contiguous_run_lengths"][key] = mismatch["contiguous_run_lengths"].get(key, 0) + value
                offset += len(n)
        finally:
            for f in (nf, sf):
                if f: f.close()
            for fd, view, memory in ((nfd, nv, nm), (sfd, sv, sm)):
                if view: view.release()
                if memory: memory.close()
                if fd is not None: os.close(fd)
        after = snapshot()
        nhv, shv = nh.hexdigest(), sh.hexdigest()
        row = {"method": method, "nvme_sha256": nhv, "ssd_sha256": shv,
               "nvme_matches_expected": nhv == EXPECTED, "ssd_matches_expected": shv == EXPECTED,
               "nvme_identity_unchanged": identity(a.nvme) == ni,
               "ssd_identity_unchanged": identity(a.ssd) == si,
               "same_bytes": mismatch["changed_bytes"] == 0, **mismatch,
               "seconds": time.monotonic() - started}
        results.append(row)
        save(a.out / f"{method}-after.json", after)
        save(a.out / "results.json", results)
        print(json.dumps({k: v for k, v in row.items() if k not in ("mismatch_pages", "xor_histogram", "contiguous_run_lengths")}), flush=True)
        if not all(row[k] for k in ("nvme_matches_expected", "ssd_matches_expected",
                                    "nvme_identity_unchanged", "ssd_identity_unchanged", "same_bytes")):
            found_failure = True
        # One direct pass diagnoses an initial buffered failure; no full reread
        # after that.  Subsequent diagnostics are restricted to the failed chunk.
        if found_failure and method != "buffered":
            break
    passed = len(results) == 4 and all(
        all(r[k] for k in ("nvme_matches_expected", "ssd_matches_expected",
                           "nvme_identity_unchanged", "ssd_identity_unchanged", "same_bytes"))
        for r in results)
    save(a.out / "complete.json", {"passed": passed, "results": results,
                                  "cache_eviction": False, "input_writes": False})
    raise SystemExit(0 if passed else 2)

if __name__ == "__main__":
    main()
