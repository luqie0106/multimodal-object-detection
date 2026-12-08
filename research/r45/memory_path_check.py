"""Bounded CPU-only anonymous-memory check after observed cached-read corruption."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    block_size = 8 << 20
    size = 4 << 30
    pattern = hashlib.shake_256(b"R45-anonymous-memory-read-path-v1").digest(block_size)
    expected = hashlib.sha256(pattern).hexdigest()
    report = {"bytes": size, "block_bytes": block_size, "expected_block_sha256": expected,
              "sweeps": [], "passed": True, "scope": "bounded userspace check, not full physical RAM validation"}
    with mmap.mmap(-1, size) as memory:
        for offset in range(0, size, block_size):
            memory[offset:offset + block_size] = pattern
        view = memoryview(memory)
        try:
            for sweep in range(3):
                started = time.monotonic()
                failed = []
                for offset in range(0, size, block_size):
                    actual = hashlib.sha256(view[offset:offset + block_size]).hexdigest()
                    if actual != expected:
                        failed.append({"offset": offset, "sha256": actual})
                report["sweeps"].append({"sweep": sweep + 1, "failed_blocks": failed,
                                          "seconds": time.monotonic() - started})
                if failed:
                    report["passed"] = False
                    break
        finally:
            view.release()
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
