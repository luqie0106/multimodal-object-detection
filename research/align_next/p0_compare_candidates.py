"""Compare two gzipped candidate banks without expanding prediction artifacts."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tol", type=float, default=1e-6)
    a = p.parse_args()
    left, right = read(a.left), read(a.right)
    if set(left) != set(right):
        raise RuntimeError("candidate stem sets differ")
    max_abs, value_count, row_count, row_mismatches, label_mismatches = 0.0, 0, 0, 0, 0
    exact = True
    for stem in sorted(left):
        la, ra = left[stem], right[stem]
        if len(la) != len(ra):
            row_mismatches += abs(len(la) - len(ra)) or 1
            exact = False
            continue
        row_count += len(la)
        for x, y in zip(la, ra):
            if len(x) != len(y):
                row_mismatches += 1
                exact = False
                continue
            if int(x[0]) != int(y[0]):
                label_mismatches += 1
                exact = False
            for xv, yv in zip(x[1:], y[1:]):
                delta = abs(float(xv) - float(yv))
                max_abs = max(max_abs, delta)
                value_count += 1
                if not math.isfinite(delta) or delta > a.tol:
                    exact = False
    result = {"left": str(a.left), "right": str(a.right), "left_sha256": sha(a.left), "right_sha256": sha(a.right),
              "stems": len(left), "rows": row_count, "numeric_values": value_count, "max_abs_delta": max_abs,
              "tolerance": a.tol, "row_mismatches": row_mismatches, "label_mismatches": label_mismatches,
              "candidate_values_within_tolerance": exact}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    if not exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
