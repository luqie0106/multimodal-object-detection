"""R10 CPU base: R9 frozen replay + YOLO26 H600 candidates. Read-only; no GPU, no Test1000."""
from hashlib import sha256
from pathlib import Path

from r9_cpu.base import load as load_r9, read_rows, sha

Y26 = Path("runs/val/mmd-r10-cache/yolo26/candidates.json.gz")
Y26_SHA = "12079ee102a06f12a842e3c9c30dd196e9f847c22c5e657d347302b79aabe6ef"  # = report.json candidate_sha256
OUT = Path("runs/val/mmd-r10-cpu")


def load():
    d = load_r9()
    if sha(Y26) != Y26_SHA:
        raise ValueError("YOLO26 candidate cache hash differs")
    y = read_rows(Y26)
    if y.keys() != d["rt"].keys():
        raise ValueError("YOLO26 stems differ")
    d["y26"] = y
    return d
