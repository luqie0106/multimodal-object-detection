"""Bounded same-physical-buffer NVMe/USB reads of already failed regions."""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time

CHUNK = 8 << 20
ROOT = Path(sys.argv[1])
OUT = ROOT / "dma-buffer"
OUT.mkdir(exist_ok=False)
nvme = Path("/mnt/windows/Users/96451/projects/mmd/runs/ops/r45/large-1024-04/formal/native/checkpoints/last.ckpt")
ssd = Path("/home/luqie/projects/mmd/runs/ops/r45/large-1024-04/formal/native/checkpoints/last.ckpt")
trusted = next(r for r in json.loads((ROOT / "warm-results.json").read_text())
               if r["device"] == "nvme" and r["passed"])["chunks"]
offsets = [0x72000000, 0x82800000, 0x97000000, 0xca800000]
libc = ctypes.CDLL(None, use_errno=True)
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
buffers = []
for shift in (0, 512):
    memory = mmap.mmap(-1, CHUNK + 4096, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = ctypes.addressof(ctypes.c_char.from_buffer(memory))
    assert libc.mlock(address, CHUNK + 4096) == 0
    buffers.append((shift, memory, memoryview(memory)[shift:shift+CHUNK], address))
fds = {"nvme": os.open(nvme, os.O_RDONLY | os.O_DIRECT),
       "ssd": os.open(ssd, os.O_RDONLY | os.O_DIRECT)}
pm = os.open("/proc/self/pagemap", os.O_RDONLY)
rows = []
errors = []
def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2))
def snapshot():
    return {n: Path("/proc", n).read_text() for n in ("diskstats", "vmstat", "swaps", "self/io")}
save("before.json", snapshot())
started = time.monotonic()
try:
    # Maximum 1 GiB per device; stop the loop on its first error, then perform
    # exactly one NVMe control read into those same physical pages.
    for sweep in range(16):
        for shift, memory, view, base in buffers:
            for offset in offsets:
                for device in ("nvme", "ssd"):
                    n = os.preadv(fds[device], [view], offset)
                    assert n == CHUNK
                    digest = hashlib.sha256(view).hexdigest()
                    passed = digest == trusted[offset // CHUNK]
                    row = {"sweep": sweep, "shift": shift, "offset": offset,
                           "device": device, "sha256": digest, "passed": passed}
                    rows.append(row)
                    if passed:
                        continue
                    actual = bytes(view)
                    (OUT / "first-error.actual.bin").write_bytes(actual)
                    # A correct cached NVMe block has a hash bound to a full
                    # known-good read; validate again before interpreting bits.
                    with nvme.open("rb", buffering=0) as f:
                        f.seek(offset)
                        expected = f.read(CHUNK)
                    assert hashlib.sha256(expected).hexdigest() == trusted[offset // CHUNK]
                    (OUT / "first-error.expected.bin").write_bytes(expected)
                    positions = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
                    for i in positions:
                        address = base + shift + i
                        entry = struct.unpack("Q", os.pread(pm, 8, (address // 4096) * 8))[0]
                        errors.append({"offset": offset+i, "buffer_offset": i,
                            "virtual_address": hex(address), "pagemap": hex(entry),
                            "physical_address": hex(((entry & ((1<<55)-1))*4096) + address%4096),
                            "expected": expected[i], "actual": actual[i], "xor": actual[i]^expected[i]})
                    # Same locked receive pages, other controller: distinguishes
                    # a currently reproducible destination-memory error.
                    n = os.preadv(fds["nvme"], [view], offset)
                    control = hashlib.sha256(view).hexdigest()
                    (OUT / "same-buffer-nvme-control.bin").write_bytes(view)
                    save("first-error.json", {**row, "differences": errors,
                         "nvme_control_bytes": n, "nvme_same_buffer_sha256": control,
                         "nvme_same_buffer_passed": control == trusted[offset//CHUNK]})
                    raise StopIteration
except StopIteration:
    pass
finally:
    save("results.json", {"reads": rows, "errors": errors, "seconds": time.monotonic()-started,
        "limit_gib_per_device": 1, "first_error_stop": True})
    save("after.json", snapshot())
    for fd in fds.values(): os.close(fd)
    os.close(pm)
    for shift, memory, view, base in buffers:
        view.release(); memory.close()
print(json.dumps({"reads": len(rows), "errors": errors, "seconds": time.monotonic()-started}), flush=True)
