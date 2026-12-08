"""Restore migration artifacts from the read-only Windows source, then gate reads."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = Path("/mnt/windows/Users/96451/projects/mmd")
RELATIVE = Path("runs/ops/r45/large-1024-04")
EXPECTED_LAST = "a130db3a3369803ac0ddef02f0e551be33bd3b3d0148f2ebcb45d204c947af1c"


def digest(path, direct=False):
    h = hashlib.sha256()
    size = path.stat().st_size
    total = 0
    if direct:
        # O_DIRECT requires aligned addresses, offsets, and request lengths.
        # mmap gives page-aligned storage; readv avoids Python's unaligned buffer.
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


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    mounts = json.loads(subprocess.check_output(["findmnt", "--json", "/mnt/windows"], text=True))
    assert "ro" in mounts["filesystems"][0]["options"].split(","), "Windows must be read-only"
    source, target = WINDOWS / RELATIVE, ROOT / RELATIVE
    manifest = {}
    for line in (Path.home() / "r45-windows.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        manifest[relative] = expected
    last = Path("formal/native/checkpoints/last.ckpt")
    pause = json.loads((source / "formal/pause_complete.json").read_bytes())
    assert pause["checkpoint_sha256"] == manifest[last] == EXPECTED_LAST
    assert digest(source / last) == EXPECTED_LAST
    save(args.out / "windows-source.json", {"mount": mounts, "last_sha256": EXPECTED_LAST})
    # Only the known bad formal last and its pre-training admission-04 copy are
    # removed here. Preserve small diagnostic receipts and all original sources.
    (target / last).unlink()
    failed_copy = ROOT / "runs/ops/r45-linux-migration/admission-04/formal"
    assert failed_copy.is_dir()
    shutil.rmtree(failed_copy)
    shutil.copy2(source / last, target / last)
    os.sync()
    repaired = [str(last)]
    verified = []
    # Recheck Best, both RNG sidecars, archives, exports and original receipts.
    for relative, expected in manifest.items():
        path = target / relative
        actual = digest(path)
        if actual != expected:
            assert relative != last, "Fresh last.ckpt copy already differs; stop training"
            assert digest(source / relative) == expected, "Windows asset differs from migration manifest"
            path.unlink()
            shutil.copy2(source / relative, path)
            repaired.append(str(relative))
        verified.append(str(relative))
    os.sync()
    save(args.out / "recopy.json", {"repaired": repaired, "manifest_files": len(verified),
                                   "removed_admission_copy": str(failed_copy)})
    critical = {p: h for p, h in manifest.items() if str(p).startswith("formal/") and
                (p.suffix in (".ckpt", ".pt") or p.name in ("request.json", "pause_complete.json", "data_identity.json"))}
    # Also bind actual pretrained weights and prepared annotations.
    weights = Path("weights/pretrained/ltdetr/dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt")
    assets = {ROOT / weights: "03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0"}
    data = json.loads((ROOT / "runs/data/mmd-r11-coco/manifest.json").read_bytes())
    assets.update({ROOT / "runs/data/mmd-r11-coco" / name: value for name, value in data["annotation_sha256"].items()})
    assets.update({target / p: h for p, h in critical.items()})
    evidence = []
    try:
        for round_number in range(1, 4):
            for path, expected in assets.items():
                for direct in (False, True):
                    actual = digest(path, direct=direct)
                    row = {"round": round_number, "path": str(path.relative_to(ROOT)),
                           "method": "O_DIRECT-aligned-readv" if direct else "buffered-read",
                           "sha256": actual, "expected": expected, "passed": actual == expected}
                    evidence.append(row)
                    save(args.out / "read-checks.json", evidence)
                    print(json.dumps(row), flush=True)
                    assert row["passed"], "Re-copied asset hash differs; stop training and diagnose storage"
        save(args.out / "accepted.json", {"passed": True, "rounds": 3, "checks": len(evidence),
              "critical_assets": len(assets), "repaired": repaired, "windows_read_only": True,
              "finished_at": time.time()})
    except BaseException as error:
        save(args.out / "failed.json", {"passed": False, "error": str(error), "completed_checks": len(evidence),
                                        "action": "stop-training-storage-investigation"})
        raise


if __name__ == "__main__":
    main()
