"""Fetch the official LT-DETR ConvNeXt-Large COCO detector by HTTP ranges.

The chunk cache is resumable by exact byte count. Each missing chunk is tried
once; the assembled file is atomically published only after size and SHA-256
match the pinned runtime identity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from research.r45.runtime import HASHES

SIZE = 920_562_163
CHUNK_SIZE = 1 << 20
MAX_WORKERS = 8
MAX_ATTEMPTS = 2
CHUNK_TIMEOUT_SECONDS = 60
URL = (
    "https://lightly-train-checkpoints.s3.us-east-1.amazonaws.com/"
    "dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt"
)
FILENAME = URL.rsplit("/", 1)[-1]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunks(size: int = SIZE) -> list[tuple[int, int]]:
    return [(start, min(start + CHUNK_SIZE, size) - 1)
            for start in range(0, size, CHUNK_SIZE)]


def fetch_chunk(start: int, end: int, cache: Path) -> dict:
    expected = end - start + 1
    path = cache / f"chunk-{start:012d}-{end:012d}.part"
    receipt_path = path.with_suffix(path.suffix + ".json")
    if path.is_file() and path.stat().st_size == expected and receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            receipt = {}
        if receipt == {"http_code": 206, "start": start, "end": end,
                       "total": SIZE, "bytes": expected}:
            return {"start": start, "end": end, "bytes": expected,
                    "seconds": 0.0, "reused": True}

    curl = "curl.exe" if os.name == "nt" else "curl"
    failures = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        header_path = cache / f"chunk-{start:012d}-{end:012d}.headers"
        path.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        header_path.unlink(missing_ok=True)
        began = time.monotonic()
        cmd = [
            curl, "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "15", "--max-time", str(CHUNK_TIMEOUT_SECONDS),
            "--range", f"{start}-{end}", "--dump-header", str(header_path),
            "--output", str(path), "--write-out", "%{http_code}", URL,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - began
        http_code = proc.stdout.strip()
        actual = path.stat().st_size if path.exists() else 0
        headers = header_path.read_text(errors="replace") if header_path.exists() else ""
        # curl may write multiple header blocks when redirects are followed.
        # Inspect the last Content-Range field and bind it to this exact request.
        content_ranges = re.findall(
            r"(?im)^content-range\s*:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
            headers,
        )
        expected_header = (str(start), str(end), str(SIZE))
        if (proc.returncode == 0 and http_code == "206" and actual == expected
                and content_ranges and content_ranges[-1] == expected_header):
            header_path.unlink(missing_ok=True)
            receipt_path.write_text(json.dumps({
                "http_code": 206, "start": start, "end": end,
                "total": SIZE, "bytes": expected,
            }, sort_keys=True), encoding="utf-8")
            return {"start": start, "end": end, "bytes": actual,
                    "seconds": round(elapsed, 3),
                    "bytes_per_second": round(actual / elapsed, 1),
                    "reused": False, "attempt": attempt}
        failures.append(
            f"attempt={attempt},curl={proc.returncode},http={http_code or 'none'},"
            f"content_range={content_ranges[-1] if content_ranges else 'none'},"
            f"bytes={actual}/{expected},stderr={proc.stderr.strip()[-500:]}"
        )
    raise RuntimeError(f"chunk {start}-{end} failed after {MAX_ATTEMPTS} attempts: "
                       + " | ".join(failures))


def fetch(destination: Path) -> dict:
    if len(HASHES["large"]) != 64:
        raise RuntimeError("Pinned Large SHA-256 is malformed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual_hash = digest(destination)
        if destination.stat().st_size == SIZE and actual_hash == HASHES["large"]:
            return {"path": str(destination), "bytes": SIZE,
                    "sha256": actual_hash, "already_valid": True,
                    "chunks": 0}
        raise FileExistsError(
            f"Preserving existing file with wrong identity: {destination} "
            f"({destination.stat().st_size} bytes, sha256={actual_hash})"
        )

    cache = destination.with_name(destination.name + ".chunks")
    cache.mkdir(parents=True, exist_ok=True)
    ranges = chunks()
    results = []
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    futures = [executor.submit(fetch_chunk, start, end, cache)
               for start, end in ranges]
    try:
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            rate = result.get("bytes_per_second", 0.0)
            print(
                f"chunk {len(results)}/{len(ranges)} "
                f"{result['start']}-{result['end']} bytes={result['bytes']} "
                f"seconds={result['seconds']} Bps={rate} "
                f"reused={result['reused']} attempt={result.get('attempt', 0)}",
                flush=True,
            )
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    assembling = destination.with_name(destination.name + ".assembling")
    try:
        with assembling.open("wb") as out:
            for start, end in ranges:
                path = cache / f"chunk-{start:012d}-{end:012d}.part"
                expected = end - start + 1
                if path.stat().st_size != expected:
                    raise RuntimeError(f"cached chunk has wrong length: {path}")
                with path.open("rb") as part:
                    shutil.copyfileobj(part, out, length=8 << 20)
        actual_size = assembling.stat().st_size
        if actual_size != SIZE:
            raise RuntimeError(f"assembled size {actual_size}, expected {SIZE}")
        actual_hash = digest(assembling)
        if actual_hash != HASHES["large"]:
            raise RuntimeError(
                f"assembled SHA-256 mismatch: {actual_hash} != {HASHES['large']}"
            )
        assembling.replace(destination)
    except BaseException:
        # Preserve chunks and any assembled bytes for a bounded diagnosis or
        # an explicit next invocation. Never publish an unverified checkpoint.
        raise

    shutil.rmtree(cache)
    return {"path": str(destination), "bytes": SIZE,
            "sha256": HASHES["large"], "already_valid": False,
            "chunks": len(ranges), "chunk_size": CHUNK_SIZE,
            "workers": MAX_WORKERS,
            "mean_chunk_bytes_per_second": round(
                sum(x.get("bytes_per_second", 0.0) for x in results)
                / max(1, sum(not x["reused"] for x in results)), 1),
            "reused_chunks": sum(x["reused"] for x in results)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    result = fetch(args.destination.resolve())
    print(f"verified {result['bytes']} bytes sha256={result['sha256']} "
          f"path={result['path']}", flush=True)
    print(f"fetch_receipt={result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
