"""Bounded read-only consistency probe of the identified 870 EVO physical disk.

No write-capable handle, no filesystem access, no partition/attribute changes.
The first read is a reference observation, not a known-good original.
"""
import argparse
import ctypes
from ctypes import wintypes as wt
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, r"C:\Users\96451\mmd-hdd-integrity-20261205-01")
from windows_storage_probe import WindowsIO, powershell, write_json, mismatch

CHUNK = 8 << 20
WINDOW = 1 << 30
STARTS = [x << 30 for x in (4, 32, 96, 160)]


def identity():
    return powershell(r"""
    @{disks=@(Get-Disk | Select-Object Number,FriendlyName,SerialNumber,UniqueId,Guid,BusType,Size,LogicalSectorSize,PhysicalSectorSize,OperationalStatus);
      partitions=@(Get-Partition -DiskNumber 2 | Select-Object DiskNumber,PartitionNumber,DriveLetter,Offset,Size,Guid,GptType);
      system_record=(Get-WinEvent -LogName System -MaxEvents 1).RecordId;
      time=(Get-Date).ToString('o')
    } | ConvertTo-Json -Depth 6
    """)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    before = identity()
    write_json(a.out / "identity-before.json", before)
    target = next(d for d in before["disks"] if d["Number"] == 2)
    assert target["FriendlyName"] == "Samsung SSD 870 EVO 500G"
    assert target["Size"] == 500107862016
    assert target["Guid"].lower() == "{c25d3382-668b-4664-9fbd-0dba9c5ccac8}"
    assert target["UniqueId"].upper().startswith("USBSTOR\\DISK&VEN_SAMSUNG&PROD_SSD_870_EVO_500G")
    assert all(not x["DriveLetter"] for x in before["partitions"])
    assert any(x["Guid"].lower() == "{6ee68c54-2e6c-4948-b2ac-75899397d205}" for x in before["partitions"])
    native = WindowsIO()
    native.k.SetFilePointerEx.argtypes = [wt.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wt.DWORD]
    native.k.SetFilePointerEx.restype = wt.BOOL
    native.disk_handles[2] = native.open(r"\\.\PhysicalDrive2", access=0)
    handle = native.open(r"\\.\PhysicalDrive2", flags=0x20000080, access=0x80000000)
    report = {"started_at": time.time(), "passed": False, "error": None, "passes": [],
        "target": target, "access": "GENERIC_READ only", "flags": "FILE_FLAG_NO_BUFFERING",
        "regions": [{"offset": x, "bytes": WINDOW} for x in STARTS],
        "max_read_bytes": 12 << 30, "max_seconds": 900, "read_bytes": 0,
        "reference": "first-pass RAM bytes, SHA-bound; not independently known-good",
        "stop": "first byte/hash difference, I/O error, or deadline", "payload_writes": False}
    deadline = time.monotonic()+900
    stats_before = native.diskstats()
    native.k.SetThreadExecutionState(0x80000001)
    try:
        for region in STARTS:
            baseline = []
            hashes = []
            for round_number in (1, 2, 3):
                started = time.monotonic(); full = hashlib.sha256(); stats = native.diskstats()
                nonzero_chunks = 0
                if not native.k.SetFilePointerEx(handle, region, None, 0):
                    raise ctypes.WinError(ctypes.get_last_error())
                for index in range(WINDOW // CHUNK):
                    if time.monotonic() > deadline:
                        raise TimeoutError("15 minute deadline exceeded")
                    n = wt.DWORD()
                    if not native.k.ReadFile(handle, native.address, CHUNK, ctypes.byref(n), None):
                        raise ctypes.WinError(ctypes.get_last_error())
                    data = ctypes.string_at(native.address, n.value)
                    report["read_bytes"] += n.value
                    if n.value != CHUNK:
                        (a.out / "short-read.bin").write_bytes(data)
                        raise RuntimeError("short raw read")
                    digest = hashlib.sha256(data).hexdigest()
                    full.update(data)
                    if round_number == 1:
                        baseline.append(data); hashes.append(digest)
                        nonzero_chunks += int(data.count(0) != CHUNK)
                    elif digest != hashes[index]:
                        reference = baseline[index]
                        reference_still_bound = hashlib.sha256(reference).hexdigest() == hashes[index]
                        absolute = region+index*CHUNK
                        evidence = mismatch(a.out, "first-difference", absolute//CHUNK, data, reference)
                        (a.out / "first-difference.expected.bin").rename(a.out / "first-difference.baseline.bin")
                        evidence.update(reference="first raw read, not known-good", round=round_number,
                            absolute_disk_offset=absolute, original_baseline_sha256=hashes[index],
                            baseline_ram_unchanged=reference_still_bound,
                            bit_direction_note="relative to first read only; correct direction not established")
                        write_json(a.out / "first-difference.mismatch.json", evidence)
                        report["mismatch"] = evidence
                        raise RuntimeError("raw read mismatch; first differing block preserved")
                after = native.diskstats()
                row = {"region_offset": region, "round": round_number, "bytes": WINDOW,
                    "sha256": full.hexdigest(), "matches_first_pass": round_number == 1 or full.hexdigest() == report["passes"][-round_number+1]["sha256"],
                    "seconds": time.monotonic()-started,
                    "physical_read_bytes": after["2"]["bytes_read"]-stats["2"]["bytes_read"],
                    "physical_written_bytes": after["2"]["bytes_written"]-stats["2"]["bytes_written"]}
                if round_number == 1:
                    row.update(chunk_sha256=hashes, nonzero_chunks=nonzero_chunks)
                report["passes"].append(row)
                write_json(a.out / "running.json", report)
                print(json.dumps({k:v for k,v in row.items() if k != "chunk_sha256"}), flush=True)
                assert row["matches_first_pass"] and row["physical_written_bytes"] == 0
            del baseline
        report["passed"] = True
    except BaseException as exc:
        report["error"] = str(exc)
        (a.out / "traceback.txt").write_text(traceback.format_exc())
    finally:
        native.k.CloseHandle(handle)
        try:
            stats_after = native.diskstats()
            report.update(stats_before=stats_before, stats_after=stats_after,
                target_write_bytes=stats_after["2"]["bytes_written"]-stats_before["2"]["bytes_written"])
            if report["target_write_bytes"]:
                report["passed"] = False
                report["error"] = "target disk write counter changed"
        except OSError as exc:
            report["stats_after_error"] = str(exc)
            report["passed"] = False
        native.close()
        report["finished_at"] = time.time()
        write_json(a.out / "report.json", report)
        (a.out / "exit_code.txt").write_text("0\n" if report["passed"] else "2\n")
    after = identity()
    write_json(a.out / "identity-after.json", after)
    assert after["partitions"] == before["partitions"]
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
