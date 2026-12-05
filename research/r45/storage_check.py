"""Read-only three-round buffered/O_DIRECT control experiment for R45 assets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.r45.storage_recopy import digest, save, EXPECTED_LAST, RELATIVE


def identity(path):
    st = path.stat()
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest_path = Path.home() / "r45-windows.sha256"
    manifest = {}
    for line in manifest_path.read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = Path(name)
        assert not p.is_absolute() and ".." not in p.parts
        manifest[p] = expected
    assert manifest[Path("formal/native/checkpoints/last.ckpt")] == EXPECTED_LAST
    assert manifest[Path("formal/native/exported_models/exported_last.pt")] == "02153f93b8335af0e9a1ec216f0db72234cb3205f7f8a2eda8b7e9e745a55e3d"
    # Keep the asset order and read methods of the previous dual-disk trial.
    assets = {ROOT / "weights/pretrained/ltdetr/dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt":
              "03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0"}
    data = json.loads((ROOT / "runs/data/mmd-r11-coco/manifest.json").read_bytes())
    assets.update({ROOT / "runs/data/mmd-r11-coco" / n: h for n, h in data["annotation_sha256"].items()})
    assets.update({ROOT / RELATIVE / p: h for p, h in manifest.items() if str(p).startswith("formal/") and
                   (p.suffix in (".ckpt", ".pt") or p.name in ("request.json", "pause_complete.json", "data_identity.json"))})
    inventory = {"condition": args.condition, "started_at": time.time(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "kernel": os.uname().release, "manifest_sha256": digest(manifest_path),
        "lsblk": json.loads(subprocess.check_output(["lsblk", "--json", "-o", "NAME,MODEL,TRAN,FSTYPE,SIZE,MOUNTPOINTS"], text=True)),
        "asset_identity": {str(p.relative_to(ROOT)): identity(p) for p in assets},
        "asset_count": len(assets), "planned_checks": len(assets) * 6,
        "cache_eviction": False, "asset_writes": False}
    save(args.out / "inventory.json", inventory)
    rows = []
    try:
        for round_number in range(1, 4):
            for path, expected in assets.items():
                relative = str(path.relative_to(ROOT))
                for direct in (False, True):
                    actual = digest(path, direct=direct)
                    unchanged = identity(path) == inventory["asset_identity"][relative]
                    row = {"round": round_number, "path": relative,
                           "method": "O_DIRECT-aligned-readv" if direct else "buffered-read",
                           "sha256": actual, "expected": expected, "identity_unchanged": unchanged,
                           "passed": actual == expected and unchanged, "at": time.time()}
                    rows.append(row)
                    save(args.out / "read-checks.json", rows)
                    print(json.dumps(row), flush=True)
                    if not row["passed"]:
                        raise RuntimeError("Read integrity failed; stop immediately, no training or cache eviction")
        save(args.out / "accepted.json", {"passed": True, "rounds": 3, "checks": len(rows),
            "critical_assets": len(assets), "condition": args.condition,
            "manifest_sha256": inventory["manifest_sha256"], "cache_eviction": False,
            "asset_writes": False, "finished_at": time.time()})
    except BaseException as error:
        save(args.out / "failed.json", {"passed": False, "error": str(error), "condition": args.condition,
            "completed_checks": len(rows), "last_check": rows[-1] if rows else None,
            "action": "stop-await-user-usb-port-control", "cache_eviction": False,
            "asset_writes": False, "finished_at": time.time()})
        raise


if __name__ == "__main__":
    main()
