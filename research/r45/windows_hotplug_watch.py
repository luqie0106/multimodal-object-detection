"""Read-only PnP, disk enumeration and event observation, limited to 15 minutes.

Only the known existing HDD performance-counter handle is opened. Payloads,
newly attached disks and volume contents are never opened by this monitor.
"""
import argparse
import ctypes
from ctypes import wintypes as wt
import datetime
import json
import queue
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, r"C:\Users\96451\mmd-hdd-integrity-20261205-01")
from windows_storage_probe import WindowsIO, powershell, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    native = WindowsIO()
    native.disk_handles[1] = native.open(r"\\.\PhysicalDrive1", access=0)
    notifications = queue.Queue()
    cfg = ctypes.WinDLL("cfgmgr32")
    callback_type = ctypes.WINFUNCTYPE(wt.DWORD, wt.HANDLE, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD)
    cfg.CM_Register_Notification.argtypes = [wt.LPVOID, wt.LPVOID, callback_type, ctypes.POINTER(wt.HANDLE)]
    cfg.CM_Register_Notification.restype = wt.DWORD
    cfg.CM_Unregister_Notification.argtypes = [wt.HANDLE]
    registrations = []
    names = ["interface_arrival", "interface_removal", "query_remove", "query_remove_failed",
             "remove_pending", "remove_complete", "custom_event", "instance_enumerated",
             "instance_started", "instance_removed"]
    start = time.monotonic()

    def stamp():
        return {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "elapsed": time.monotonic()-start}

    @callback_type
    def callback(handle, context, action, data, size):
        try:
            raw = ctypes.string_at(data, size)
            kind = struct.unpack_from("<I", raw)[0]
            offset = 24 if kind == 0 else 8
            text = raw[offset:].decode("utf-16le", errors="replace").split("\0", 1)[0]
            notifications.put({**stamp(), "action": names[action] if action < len(names) else action,
                               "filter_type": kind, "device": text, "raw_hex": raw.hex()})
        except BaseException as exc:
            notifications.put({**stamp(), "callback_error": str(exc)})
        return 0

    for kind, flags in ((0, 1), (2, 2)):
        # DWORD[4] + union containing WCHAR InstanceId[200], x64 size 416.
        f = ctypes.create_string_buffer(416)
        struct.pack_into("<IIII", f, 0, 416, flags, kind, 0)
        h = wt.HANDLE()
        result = cfg.CM_Register_Notification(f, None, callback, ctypes.byref(h))
        if result:
            raise RuntimeError("CM_Register_Notification: " + hex(result))
        registrations.append(h)

    last_record = 0
    def snapshot(label):
        nonlocal last_record
        script = r"""
        $last=LAST_RECORD
        $latest=Get-WinEvent -LogName System -MaxEvents 1 -ErrorAction Stop
        $ev=@()
        if($last -gt 0){
          $ev=@(Get-WinEvent -LogName System -FilterXPath "*[System[EventRecordID > $last]]" -ErrorAction SilentlyContinue |
            Select-Object TimeCreated,RecordId,Id,LevelDisplayName,ProviderName,Message)
        }
        @{
          time=(Get-Date).ToString('o');last_record=$latest.RecordId;events=$ev;
          disks=@(Get-CimInstance Win32_DiskDrive | Select-Object Index,Model,SerialNumber,PNPDeviceID,Size,Status);
          storage_disks=@(Get-Disk | Select-Object Number,FriendlyName,SerialNumber,Size,BusType,PartitionStyle,OperationalStatus,IsOffline,IsReadOnly);
          partitions=@(Get-Partition | Select-Object DiskNumber,PartitionNumber,DriveLetter,Size,Offset,Type);
          pnp=@(Get-CimInstance Win32_PnPEntity | Where-Object {$_.PNPDeviceID -match 'VID_152D&PID_1561|USBSTOR|VEN_1022&DEV_15B9|USB\\ROOT_HUB30'} | Select-Object Name,PNPDeviceID,Service,Status,ConfigManagerErrorCode);
          disk_io=@(Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk | Select-Object Name,DiskReadBytesPersec,DiskWriteBytesPersec,CurrentDiskQueueLength)
        } | ConvertTo-Json -Depth 8
        """.replace("LAST_RECORD", str(last_record))
        value = powershell(script)
        last_record = max(last_record, value["last_record"])
        value.update(stamp(), label=label)
        with (a.out / "snapshots.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(value, ensure_ascii=False)+"\n")
        write_json(a.out / "latest.json", value)
        return value

    try:
        baseline = snapshot("baseline")
        assert len(baseline["disks"]) == 2
        assert any(d["Index"] == 1 and "ST1000DM" in d["Model"] for d in baseline["disks"])
        first = native.diskstats()["1"]
        idle_start = time.monotonic()
        idle = []
        while time.monotonic() - idle_start < 10:
            time.sleep(0.5)
            row = {**stamp(), **native.diskstats()["1"]}
            idle.append(row)
        write_json(a.out / "idle-baseline.json", idle)
        last = idle[-1]
        quiet = all(r["bytes_read"] == first["bytes_read"] and r["bytes_written"] == first["bytes_written"] for r in idle)
        write_json(a.out / "ready.json", {**stamp(), "ready": quiet, "hdd_idle_seconds": 10,
            "read_bytes_delta": last["bytes_read"]-first["bytes_read"],
            "write_bytes_delta": last["bytes_written"]-first["bytes_written"],
            "native_pnp_notifications": True, "duration_limit_seconds": 900,
            "writes": "C: monitor logs only", "new_disk_opened": False})
        if not quiet:
            raise RuntimeError("HDD not idle; insertion not ready")
        next_snapshot = time.monotonic()+10
        next_io = time.monotonic()
        while time.monotonic()-start < 900 and not (a.out.parent / "STOP").exists():
            changed = False
            try:
                event = notifications.get(timeout=0.25)
                with (a.out / "pnp-events.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False)+"\n")
                changed = True
            except queue.Empty:
                pass
            now = time.monotonic()
            if now >= next_io:
                try:
                    row = {**stamp(), "disk1": native.diskstats()["1"]}
                except OSError as exc:
                    row = {**stamp(), "existing_hdd_handle_error": str(exc)}
                with (a.out / "hdd-handle.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row)+"\n")
                next_io = now+0.5
            if changed or now >= next_snapshot:
                snapshot("pnp-change" if changed else "periodic")
                next_snapshot = time.monotonic()+10
        snapshot("final")
        write_json(a.out / "complete.json", {**stamp(), "finished": True})
    finally:
        for h in registrations:
            cfg.CM_Unregister_Notification(h)
        native.close()


if __name__ == "__main__":
    main()
