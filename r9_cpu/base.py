"""R9 CPU replay base: frozen F1 12-member H600 candidates + RT-DETR candidates + GT, all read-only.

Run from the repo root with PYTHONPATH=. ; nothing here touches GPU, Test1000 or the R8 queue.
"""
import gzip
import json
from hashlib import sha256
from pathlib import Path

from e05_competition_eval import Box, score_competition, validation_images
from r3_evaluate import VAL
from r4a_quality_geometry import read_truth_archive
from r4b_evaluate import load_history

ROOT = Path(".")
E0 = ROOT / "runs/val/mmd-r8-e0/job-20261126-172344/comparison.json"
CACHE = ROOT / "runs/val/mmd-r9-cache"
TRAIN_ZIP = Path("/Users/hualaiwu/Downloads/Train2000.zip")
NEW = ("r1_1280_flip", "r1_1536", "r1_tiles_2x2", "b2long_1280")
H600_HASH = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
REMOTE_SHA = {  # SHA-256 of the remote files at copy time (ssh Get-FileHash)
    "r1_1280_flip": "224384cc4b51c7ff2f413d284994a05faeb59a43ad0c9e9aa8a7306b56f672b0",
    "r1_1536": "c73d42a3e4b6bbe77bcaf4918b91a6d5f398e02d7336bb35aadfd36334c5064d",
    "r1_tiles_2x2": "a515a73c0d4abebcc9bee5960cb46b866b5e724fc963a9ae53f481acea1ddee8",
    "b2long_1280": "fca713567273d5110f7deb54b0f6e1b091f8f6b5c8e6ab6c71ef120e17c55487",
    "RT": "4263af9034293d800b2ba76678bde7eef52f5bec89c295a3ac9c9357a4237725",
}


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    return {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in rows] for s, rows in raw.items()}


def load():
    e0 = json.loads(E0.read_bytes())
    channels, weights = tuple(e0["f1_channels"]), list(e0["f1_weights"])
    stems_map, members, _ = load_history()  # verifies the 8 historical caches by SHA against R3 report
    stems = list(stems_map)
    for name in NEW:
        path = CACHE / f"r4b-p0-candidates/{name}.json.gz"
        if sha(path) != REMOTE_SHA[name]:
            raise ValueError(f"cache hash differs: {name}")
        members[name] = read_rows(path)
        if members[name].keys() != stems_map.keys():
            raise ValueError(f"stems differ: {name}")
    rt_path = CACHE / "rt-export/candidates.json.gz"
    if sha(rt_path) != REMOTE_SHA["RT"]:
        raise ValueError("RT cache hash differs")
    rt = read_rows(rt_path)
    if rt.keys() != stems_map.keys():
        raise ValueError("RT stems differ")
    images = validation_images(VAL, ROOT)
    truth, dims = read_truth_archive(TRAIN_ZIP, {i.stem: i.name for i in images})
    return {"stems": stems, "channels": channels, "weights": weights, "members": {c: members[c] for c in channels},
            "rt": rt, "truth": truth, "dims": dims, "e0": e0}
