"""One direct baseline then two buffered passes, preserving the first bad chunk."""
import argparse
from collections import Counter
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

from read_path_probe import EXPECTED, identity, save, snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    start_identity = identity(a.file)
    save(a.out / "before.json", snapshot())
    fd = os.open(a.file, os.O_RDONLY | os.O_DIRECT)
    results = []
    try:
        with mmap.mmap(-1, 8 << 20) as memory:
            view = memoryview(memory)
            try:
                baseline = []
                total = 0
                full = hashlib.sha256()
                while total < start_identity["size"]:
                    count = os.readv(fd, [view])
                    assert count > 0
                    full.update(view[:count])
                    baseline.append(hashlib.sha256(view[:count]).hexdigest())
                    total += count
                save(a.out / "direct-baseline.json", {"sha256": full.hexdigest(), "chunks": baseline,
                    "chunk_bytes": 8 << 20, "bytes": total, "identity": start_identity})
                assert full.hexdigest() == EXPECTED and total == start_identity["size"], "Direct baseline mismatch"
                for round_number in (1, 2):
                    started = time.monotonic()
                    full = hashlib.sha256()
                    with a.file.open("rb", buffering=0) as stream:
                        for index, expected in enumerate(baseline):
                            chunk = stream.read(8 << 20)
                            full.update(chunk)
                            if hashlib.sha256(chunk).hexdigest() == expected:
                                continue
                            # Preserve the failed bytes before any diagnostic reread.
                            (a.out / "first-bad.buffered.bin").write_bytes(chunk)
                            offset = index * (8 << 20)
                            os.lseek(fd, offset, os.SEEK_SET)
                            count = os.readv(fd, [view])
                            direct = bytes(view[:count])
                            (a.out / "first-bad.direct.bin").write_bytes(direct)
                            positions = [i for i, (x, y) in enumerate(zip(chunk, direct)) if x != y]
                            runs = Counter()
                            if positions:
                                first = previous = positions[0]
                                for i in positions[1:]:
                                    if i != previous + 1:
                                        runs[previous - first + 1] += 1
                                        first = i
                                    previous = i
                                runs[previous - first + 1] += 1
                            save(a.out / "mismatch.json", {"round": round_number, "chunk_offset": offset,
                                "buffered_length": len(chunk), "direct_length": len(direct),
                                "expected_chunk_sha256": expected,
                                "buffered_sha256": hashlib.sha256(chunk).hexdigest(),
                                "direct_sha256": hashlib.sha256(direct).hexdigest(),
                                "direct_matches_baseline": hashlib.sha256(direct).hexdigest() == expected,
                                "different_bytes": len(positions),
                                "contiguous_error_lengths": dict(runs),
                                "page_numbers": sorted({(offset + i)//4096 for i in positions}),
                                "offset_in_4k_histogram": dict(Counter(i % 4096 for i in positions)),
                                "xor_histogram": dict(Counter(f"0x{chunk[i]^direct[i]:02x}" for i in positions)),
                                "single_bit_differences": sum((chunk[i]^direct[i]).bit_count() == 1 for i in positions),
                                "first_differences": [{"offset":offset+i,"buffered":chunk[i],"direct":direct[i],
                                                       "xor":chunk[i]^direct[i]} for i in positions[:256]],
                                "identity_unchanged": identity(a.file) == start_identity})
                            raise RuntimeError("Buffered chunk mismatch; evidence preserved, no retry")
                    assert full.hexdigest() == EXPECTED and identity(a.file) == start_identity
                    results.append({"round": round_number, "sha256": full.hexdigest(),
                                    "seconds": time.monotonic()-started})
                    save(a.out / "buffered-results.json", results)
                    save(a.out / f"after-buffered-{round_number}.json", snapshot())
            finally:
                view.release()
        save(a.out / "complete.json", {"passed": True, "buffered_passes": results,
            "direct_baseline_passed": True, "cache_eviction": False, "input_writes": False})
    except BaseException as error:
        save(a.out / "failed.json", {"passed": False, "error": str(error),
            "completed_buffered_passes": results, "cache_eviction": False, "input_writes": False})
        raise
    finally:
        os.close(fd)
        save(a.out / "after.json", snapshot())


if __name__ == "__main__":
    main()
