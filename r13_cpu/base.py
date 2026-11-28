"""R13 CPU base: R10 frozen replay + R12 DEIM candidate banks (plain + native). Read-only; no GPU, no Test1000."""
from pathlib import Path
from r9_cpu.base import load as load_r9, read_rows, sha
from r9_cpu.d2_rt_duplicates_lib import nms

JOB = Path("runs/val/mmd-r12-jobs/job-20261127-221714")
OUT = Path("runs/val/mmd-r13-cpu")
Y26 = Path("runs/val/mmd-r10-cache/yolo26/candidates.json.gz")


def load():
    d = load_r9()
    d["deim"] = read_rows(JOB / "deim-candidates/candidates.json.gz")
    d["deim_native"] = read_rows(JOB / "deim-candidates/native/candidates.json.gz")
    d["y26"] = read_rows(Y26)
    for k in ("deim", "deim_native", "y26"):
        assert d[k].keys() == d["rt"].keys(), k
    d["rt_nms"] = {s: nms(d["rt"][s], .7) for s in d["stems"]}
    return d
