"""Run the frozen R45 read protocol against a ro,noload source from another OS."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path, direct=False):
    h = hashlib.sha256()
    size = path.stat().st_size
    total = 0
    if direct:
        # Same aligned readv implementation as storage_recopy.py.
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            with mmap.mmap(-1, 8 << 20) as buffer:
                view = memoryview(buffer)
                try:
                    while total < size:
                        count = os.readv(fd, [view])
                        if count <= 0:
                            raise IOError("Short direct read")
                        h.update(view[:count])
                        total += count
                finally:
                    view.release()
        finally:
            os.close(fd)
    else:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                h.update(chunk)
                total += len(chunk)
    assert total == size
    return h.hexdigest()


def identity(path):
    st = path.stat()
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def mount_info(path):
    return json.loads(subprocess.check_output(
        ["findmnt", "--json", "--target", str(path)], text=True))["filesystems"][0]


def require_readonly(path):
    mount = mount_info(path)
    options = set(mount["options"].split(","))
    assert mount["source"] == "/dev/sda1" and mount["fstype"] == "ext4", mount
    assert "ro" in options and options.intersection({"noload", "norecovery"}), mount
    return mount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert os.uname().release == "6.8.0-41-generic"
    assert Path(sys.executable).resolve() == Path("/usr/bin/python3").resolve()
    assert mount_info(args.out.parent)["fstype"] == "tmpfs", "Evidence must stay in RAM until copied to Mac"
    mount = require_readonly(args.source)
    baseline = json.loads(args.manifest.read_bytes())
    assets = baseline["assets"]
    assert len(assets) == len({r["path"] for r in assets}) == 13
    for row in assets:
        relative = Path(row["path"])
        assert not relative.is_absolute() and ".." not in relative.parts
    root = args.source / "home/luqie/projects/mmd"
    assert all(str((root / r["path"]).resolve()).startswith(str(root) + "/") for r in assets)
    args.out.mkdir(exist_ok=False)
    started = time.time()
    inventory = {"condition": "installed-Ubuntu24.04-sda3-kernel6.8-source-sda1-ro-noload",
        "not_live_usb": True, "same_ssd_different_os_partition": True,
        "kernel": os.uname().release, "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "cmdline": Path("/proc/cmdline").read_text().strip(), "os_release": Path("/etc/os-release").read_text(),
        "python": sys.version, "python_executable": str(Path(sys.executable).resolve()), "python_sys_path": sys.path,
        "script_sha256": digest(Path(__file__)), "manifest_sha256": digest(args.manifest),
        "original_migration_manifest_sha256": baseline["original_migration_manifest_sha256"],
        "baseline_read_checks_sha256": baseline["baseline_read_checks_sha256"],
        "source_mount": mount, "runtime_root_mount": mount_info(Path("/")),
        "sda_sysfs_path": str(Path("/sys/block/sda/device").resolve()),
        "lsblk": command(["lsblk", "--json", "-o", "NAME,MODEL,TRAN,FSTYPE,UUID,SIZE,RO,MOUNTPOINTS"]),
        "pci_xhci": command(["lspci", "-nnk", "-s", "65:00.3"]),
        "secure_boot": command(["mokutil", "--sb-state"]),
        "usb_speed_mbps": Path("/sys/bus/usb/devices/2-1/speed").read_text().strip(),
        "usb_driver": Path("/sys/bus/usb/devices/2-1:1.0/driver").resolve().name,
        "iommu_domain": Path("/sys/bus/pci/devices/0000:65:00.3/iommu_group/type").read_text().strip(),
        "dma_mask_bits": Path("/sys/bus/pci/devices/0000:65:00.3/dma_mask_bits").read_text().strip(),
        "consistent_dma_mask_bits": Path("/sys/bus/pci/devices/0000:65:00.3/consistent_dma_mask_bits").read_text().strip(),
        "asset_identity": {r["path"]: identity(root / r["path"]) for r in assets},
        "assets": assets, "asset_count": 13, "planned_checks": 78, "started_at": started,
        "cache_eviction": False, "source_asset_writes": False, "training_started": False,
        "protocol": "3 rounds; same 13 assets in same order; buffered then aligned O_DIRECT readv; 8MiB buffers; fail first mismatch"}
    save(args.out / "inventory.json", inventory)
    save(args.out / "kernel-before.json", command(["journalctl", "-k", "-b", "--no-pager"]))
    rows = []
    try:
        for round_number in range(1, 4):
            for record in assets:
                path = root / record["path"]
                for direct in (False, True):
                    require_readonly(path)
                    actual = digest(path, direct)
                    unchanged = identity(path) == inventory["asset_identity"][record["path"]]
                    row = {"round": round_number, "path": record["path"],
                           "method": "O_DIRECT-aligned-readv" if direct else "buffered-read",
                           "sha256": actual, "expected": record["sha256"], "identity_unchanged": unchanged,
                           "passed": actual == record["sha256"] and unchanged, "at": time.time()}
                    rows.append(row)
                    save(args.out / "read-checks.json", rows)
                    print(json.dumps(row), flush=True)
                    if not row["passed"]:
                        raise RuntimeError("Read integrity failed; stop immediately without retry or cache eviction")
        save(args.out / "accepted.json", {"passed": True, "rounds": 3, "checks": len(rows),
            "critical_assets": 13, "kernel": os.uname().release, "condition": inventory["condition"],
            "source_mount": require_readonly(args.source), "not_live_usb": True,
            "cache_eviction": False, "source_asset_writes": False, "training_started": False,
            "seconds": time.time() - started, "finished_at": time.time()})
    except BaseException as error:
        save(args.out / "failed.json", {"passed": False, "error": str(error), "kernel": os.uname().release,
            "condition": inventory["condition"], "completed_checks": len(rows),
            "last_check": rows[-1] if rows else None, "untested_checks": 78 - len(rows),
            "cache_eviction": False, "source_asset_writes": False, "training_started": False,
            "seconds": time.time() - started, "finished_at": time.time()})
        raise
    finally:
        save(args.out / "kernel-after.json", command(["journalctl", "-k", "-b", "--no-pager"]))


if __name__ == "__main__":
    main()
