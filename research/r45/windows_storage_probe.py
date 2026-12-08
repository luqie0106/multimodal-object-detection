"""Bounded Windows NVMe/USB integrity comparison; creates only exclusive test files.

Generate the independent manifest on another machine with --manifest-only.
The Windows run uses CreateFileW/ReadFile and VirtualAlloc for aligned direct
reads; IOCTL_DISK_PERFORMANCE distinguishes cached reads from physical I/O.
"""
import argparse
import base64
from collections import Counter
import ctypes
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import traceback

CHUNK = 8 << 20
SIZE = 4 << 30
SEED = b"MMD-Windows-HDD-bit3-isolation-v1\0"
SET_BIT3 = bytes(x | 8 for x in range(256))


def pattern(index):
    mode = index % 4
    if mode < 2:
        data = hashlib.shake_256(SEED + struct.pack("<Q", index)).digest(CHUNK)
        if mode == 1:
            data = data.translate(SET_BIT3)
        data = bytearray(data)
    elif mode == 2:
        data = bytearray(b"\x08" * CHUNK)
    else:
        data = bytearray(b"\xff\xaa\x55\xf7\x2d\x2e\x5a\x28" * (CHUNK // 8))
    for offset in range(0, CHUNK, 4096):
        # Page identities detect page/block substitution despite constant modes.
        struct.pack_into("<QQ", data, offset, index, index * CHUNK + offset)
    # Deliberately exercise the previously failing packet-relative byte.
    for offset in range(627, CHUNK, 1024):
        data[offset] = (0x2d, 0x2e, 0x5a, 0x28)[(offset // 1024 + index) % 4]
    return data


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def manifest():
    full = hashlib.sha256()
    chunks = []
    for index in range(SIZE // CHUNK):
        data = pattern(index)
        full.update(data)
        chunks.append(hashlib.sha256(data).hexdigest())
    return {"format": "MMD-Windows-HDD-bit3-isolation-v1", "bytes": SIZE,
            "chunk_bytes": CHUNK, "sha256": full.hexdigest(), "chunks": chunks,
            "patterns": ["SHAKE256 indexed random", "random with bit3=1",
                         "0x08 with page identity", "ff aa 55 f7 2d 2e 5a 28 with page identity"],
            "sentinel": "each offset%1024=627 cycles 2d,2e,5a,28 (all bit3=1)"}


def powershell(code):
    prefix = "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
    encoded = base64.b64encode((prefix + code).encode("utf-16le")).decode()
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                       capture_output=True, timeout=60)
    if p.returncode:
        raise RuntimeError(p.stderr.decode("utf-8", errors="replace"))
    return json.loads(p.stdout.decode("utf-8-sig"))


def inventory():
    return powershell(r"""
    $part=@(Get-Partition | Where-Object DriveLetter -in 'C','D','E','F','G' |
      Select-Object DiskNumber,PartitionNumber,DriveLetter,Size,Offset)
    $disks=@(Get-Disk | Select-Object Number,FriendlyName,SerialNumber,BusType,Size,PartitionStyle,LogicalSectorSize,PhysicalSectorSize)
    $vol=@(Get-Volume -DriveLetter C,D | Select-Object DriveLetter,FileSystem,Size,SizeRemaining)
    $d=Get-CimInstance Win32_DiskDrive | Where-Object Index -eq ($part | Where-Object DriveLetter -eq 'D').DiskNumber
    $chain=@();$id=$d.PNPDeviceID
    for($i=0;$i -lt 6 -and $id;$i++) {
      $props=@{}
      foreach($key in @('DEVPKEY_Device_Parent','DEVPKEY_Device_LocationPaths','DEVPKEY_Device_Address','DEVPKEY_Device_Service')) {
        $v=Get-PnpDeviceProperty -InstanceId $id -KeyName $key -ErrorAction SilentlyContinue
        if($v){$props[$key]=$v.Data}
      }
      $chain+=@{id=$id;properties=$props};$id=$props['DEVPKEY_Device_Parent']
    }
    @{partitions=$part;disks=$disks;volumes=$vol;usb_chain=$chain;
      os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,LastBootUpTime,FreePhysicalMemory,TotalVisibleMemorySize);
      drivers=@(Get-CimInstance Win32_PnPSignedDriver | Where-Object {$_.DeviceID -match 'VID_152D&PID_1561|VEN_1022&DEV_15B9'} | Select-Object DeviceID,DriverVersion,DriverProviderName,InfName)
    } | ConvertTo-Json -Depth 10
    """)


class WindowsIO:
    def __init__(self):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
        k.CreateFileW.restype = wt.HANDLE
        k.CloseHandle.argtypes = [wt.HANDLE]
        k.ReadFile.argtypes = [wt.HANDLE, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID]
        k.VirtualAlloc.argtypes = [wt.LPVOID, ctypes.c_size_t, wt.DWORD, wt.DWORD]
        k.VirtualAlloc.restype = wt.LPVOID
        k.VirtualFree.argtypes = [wt.LPVOID, ctypes.c_size_t, wt.DWORD]
        k.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD, ctypes.POINTER(wt.DWORD), wt.LPVOID]
        k.SetThreadExecutionState.argtypes = [wt.DWORD]
        self.address = k.VirtualAlloc(None, CHUNK, 0x3000, 4)
        if not self.address:
            raise ctypes.WinError(ctypes.get_last_error())
        assert self.address % 4096 == 0
        self.disk_handles = {}

    def open(self, path, flags=0x80, access=0x80000000):
        h = self.k.CreateFileW(str(path), access, 7, None, 3, flags, None)
        if h == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return h

    def ioctl(self, handle, code, buffer):
        count = wt.DWORD()
        if not self.k.DeviceIoControl(handle, code, buffer, len(buffer), buffer, len(buffer), ctypes.byref(count), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return buffer.raw[:count.value]

    def diskstats(self):
        result = {}
        for number, handle in self.disk_handles.items():
            data = self.ioctl(handle, 0x70020, ctypes.create_string_buffer(88))
            if len(data) < 80:
                raise RuntimeError("short DISK_PERFORMANCE")
            result[str(number)] = {"bytes_read": struct.unpack_from("<q", data, 0)[0],
                                  "bytes_written": struct.unpack_from("<q", data, 8)[0],
                                  "read_count": struct.unpack_from("<I", data, 40)[0],
                                  "write_count": struct.unpack_from("<I", data, 44)[0],
                                  "raw_hex": data.hex()}
        return result

    def usb_speed(self, inv):
        usb = next(x for x in inv["usb_chain"] if x["id"].upper().startswith("USB\\VID_152D&PID_1561"))
        props = usb["properties"]
        hub = props["DEVPKEY_Device_Parent"]
        path = "\\\\?\\" + hub.replace("\\", "#") + "#{f18a0e88-c30c-11d0-8815-00a0c906bed8}"
        h = self.open(path, access=0)
        try:
            port = int(props["DEVPKEY_Device_Address"])
            buf = ctypes.create_string_buffer(1024)
            struct.pack_into("<I", buf, 0, port)
            data = self.ioctl(h, 0x220448, buf)
            vid, pid, rev = struct.unpack_from("<HHH", data, 12)
            assert (vid, pid) == (0x152d, 0x1561)
            v2 = ctypes.create_string_buffer(16)
            struct.pack_into("<IIII", v2, 0, port, 16, 7, 0)
            d2 = self.ioctl(h, 0x22045c, v2)
            flags = struct.unpack_from("<I", d2, 12)[0]
            return {"hub_path": path, "port": port, "vid": hex(vid), "pid": hex(pid),
                    "bcdDevice": hex(rev), "legacy_speed": data[23], "v2_flags": flags,
                    "operating_superspeed": bool(flags & 1), "operating_superspeedplus": bool(flags & 4),
                    "link": "SuperSpeed 5Gbps" if flags & 1 and not flags & 4 else "see raw flags",
                    "ex_hex": data.hex(), "ex_v2_hex": d2.hex()}
        finally:
            self.k.CloseHandle(h)

    def close(self):
        for h in self.disk_handles.values():
            self.k.CloseHandle(h)
        self.k.VirtualFree(self.address, 0, 0x8000)
        self.k.SetThreadExecutionState(0x80000000)


def mismatch(out, label, index, actual, expected):
    # Keep the whole failed block before analysis or further device reads.
    (out / (label + ".actual.bin")).write_bytes(actual)
    (out / (label + ".expected.bin")).write_bytes(expected)
    xors, mod1024, mod512, pages, runs = (Counter() for _ in range(5))
    total = single = bit3clear = 0
    first = []
    previous = start = None
    for i, (got, want) in enumerate(zip(actual, expected)):
        if got == want:
            continue
        offset = index * CHUNK + i
        xor = got ^ want
        total += 1; single += int(xor != 0 and xor & (xor-1) == 0)
        bit3clear += int(xor == 8 and want & 8 != 0)
        xors[hex(xor)] += 1; mod1024[offset % 1024] += 1; mod512[offset % 512] += 1
        pages[offset // 4096] += 1
        if len(first) < 4096:
            first.append({"offset": offset, "offset_mod_1024": offset % 1024,
                          "offset_mod_512": offset % 512, "page_offset": offset % 4096,
                          "expected": want, "actual": got, "xor": xor})
        if previous is None or i != previous + 1:
            if previous is not None: runs[previous-start+1] += 1
            start = i
        previous = i
    if previous is not None: runs[previous-start+1] += 1
    result = {"label": label, "chunk": index, "chunk_offset": index*CHUNK,
              "actual_sha256": hashlib.sha256(actual).hexdigest(),
              "expected_sha256": hashlib.sha256(expected).hexdigest(), "different_bytes": total,
              "single_bit_errors": single, "bit3_cleared": bit3clear,
              "xor_histogram": dict(xors), "offset_mod_1024": dict(mod1024),
              "offset_mod_512": dict(mod512), "pages_changed_bytes": dict(pages),
              "contiguous_error_lengths": dict(runs), "first_differences": first,
              "full_page_overwrites": sum(v == 4096 for v in pages.values())}
    write_json(out / (label + ".mismatch.json"), result)
    return result


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert expected["bytes"] == SIZE and expected["chunk_bytes"] == CHUNK
    write_json(out / "expected.json", expected)
    deadline = time.monotonic() + 900
    native = WindowsIO()
    report = {"started_at": time.time(), "passed": False, "passes": [], "error": None,
              "limits": {"data_bytes_per_disk": SIZE, "read_passes_per_disk": 4,
                         "read_bytes_per_disk": 4*SIZE, "wall_seconds": 900,
                         "additional_C_copy_source_read_bytes": SIZE,
                         "stop": "first mismatch or API error; no retry", "cache_eviction": False}}
    created_dirs = []; created_files = []

    def check_time():
        if time.monotonic() > deadline:
            raise TimeoutError("15 minute test deadline exceeded")

    def validate(data, index, label):
        if hashlib.sha256(data).hexdigest() != expected["chunks"][index]:
            correct = pattern(index)
            assert hashlib.sha256(correct).hexdigest() == expected["chunks"][index]
            report["mismatch"] = mismatch(out, label, index, data, correct)
            raise RuntimeError("Content mismatch; saved actual/expected block; stop")

    try:
        inv = inventory(); write_json(out / "inventory-before.json", inv)
        letters = {p["DriveLetter"]: p["DiskNumber"] for p in inv["partitions"]}
        disks = {d["Number"]: d for d in inv["disks"]}
        assert letters["C"] == 0 and letters["D"] == 1
        assert disks[0]["FriendlyName"] == "HFS512GEM9X174N"
        assert "ST1000DM" in disks[1]["FriendlyName"] and disks[1]["SerialNumber"].strip() == "67020021092B"
        for v in inv["volumes"]:
            assert v["FileSystem"] == "NTFS" and v["SizeRemaining"] > SIZE + (8 << 30)
        write_json(out / "usb-link.json", native.usb_speed(inv))
        for disk in (0, 1):
            native.disk_handles[disk] = native.open("\\\\.\\PhysicalDrive" + str(disk), access=0)
        write_json(out / "diskstats-initial.json", native.diskstats())
        native.k.SetThreadExecutionState(0x80000001)
        paths = {}
        for drive in ("C", "D"):
            directory = Path(drive + ":\\") / args.data_name
            directory.mkdir(exist_ok=False); created_dirs.append(directory)
            paths[drive] = directory / "payload.bin"
        report["test_paths"] = {k: str(v) for k,v in paths.items()}
        write_json(out / "running.json", report)
        h = hashlib.sha256()
        with paths["C"].open("xb", buffering=0) as f:
            created_files.append(paths["C"])
            for index in range(SIZE // CHUNK):
                check_time(); data = pattern(index)
                validate(data, index, "generation")
                assert f.write(data) == CHUNK
                h.update(data)
            os.fsync(f.fileno())
        assert h.hexdigest() == expected["sha256"]
        report["generation"] = {"sha256": h.hexdigest(), "bytes": SIZE, "fsync": True}
        # Copy without overwriting; validate every source block before writing.
        with paths["C"].open("rb", buffering=0) as src, paths["D"].open("xb", buffering=0) as dst:
            created_files.append(paths["D"])
            for index in range(SIZE // CHUNK):
                check_time(); data = src.read(CHUNK)
                validate(data, index, "copy-C-source")
                assert dst.write(data) == CHUNK
            os.fsync(dst.fileno())
        report["copy"] = {"bytes": SIZE, "fsync": True, "source_verified": True}
        write_json(out / "running.json", report)
        # Per drive: two direct passes (different request sizes) then buffered
        # warm/hot passes. The second buffered pass runs immediately after first.
        for drive in ("C", "D"):
            for label, request, direct in (("unbuffered-8MiB", CHUNK, True),
                                            ("unbuffered-1MiB", 1 << 20, True),
                                            ("buffered-warm", CHUNK, False),
                                            ("buffered-hot", CHUNK, False)):
                check_time()
                name = drive + "-" + label
                flags = 0x80 | (0x20000000 if direct else 0)
                handle = native.open(paths[drive], flags=flags)
                before = native.diskstats(); started = time.monotonic(); h = hashlib.sha256()
                row = {"name": name, "drive": drive, "direct": direct, "request_bytes": request,
                       "CreateFile_flags": hex(flags), "bytes": 0, "before": before, "passed": False}
                try:
                    for index in range(SIZE // CHUNK):
                        check_time()
                        block = bytearray()
                        for position in range(0, CHUNK, request):
                            n = wt.DWORD()
                            if not native.k.ReadFile(handle, native.address, request, ctypes.byref(n), None):
                                raise ctypes.WinError(ctypes.get_last_error())
                            data = ctypes.string_at(native.address, n.value)
                            if n.value != request:
                                (out / (name + ".short-read.bin")).write_bytes(data)
                                raise RuntimeError("short read: " + str(n.value))
                            block.extend(data)
                        row["bytes"] += len(block)
                        validate(block, index, name)
                        h.update(block)
                    row["sha256"] = h.hexdigest()
                    assert h.hexdigest() == expected["sha256"]
                    row["passed"] = True
                finally:
                    native.k.CloseHandle(handle)
                    after = native.diskstats()
                    row.update(after=after, seconds=time.monotonic()-started,
                        physical_read_bytes={disk: after[disk]["bytes_read"]-before[disk]["bytes_read"] for disk in before})
                    report["passes"].append(row)
                    write_json(out / "running.json", report)
                    print(json.dumps({k:v for k,v in row.items() if k not in ("before","after")}), flush=True)
        report["passed"] = True
    except BaseException as exc:
        report["error"] = str(exc)
        (out / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        # Only exact files successfully created in this run are removed.
        cleanup = []
        for path in reversed(created_files):
            try:
                path.unlink(); cleanup.append({"path": str(path), "removed": True})
            except OSError as exc:
                cleanup.append({"path": str(path), "removed": False, "error": str(exc)})
        for directory in reversed(created_dirs):
            try:
                directory.rmdir(); cleanup.append({"path": str(directory), "removed": True})
            except OSError as exc:
                cleanup.append({"path": str(directory), "removed": False, "error": str(exc)})
        report["cleanup"] = cleanup
        report["finished_at"] = time.time()
        native.close()
        write_json(out / "report.json", report)
        (out / "exit_code.txt").write_text("0\n" if report["passed"] else "2\n")
    return 0 if report["passed"] else 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest-only", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--data-name")
    a = p.parse_args()
    if a.manifest_only:
        value = manifest(); write_json(a.manifest_only, value)
        print(json.dumps({k:v for k,v in value.items() if k != "chunks"}))
        return 0
    assert os.name == "nt" and a.manifest and a.out
    assert a.data_name and a.data_name.startswith("mmd-integrity-") and all(c.isalnum() or c == '-' for c in a.data_name)
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
