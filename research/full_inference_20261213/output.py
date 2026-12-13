"""Common non-NMS Test1000 receipt for two Full parents. Run from the tx project root."""
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch

ROOT = Path.cwd()
BASE = ROOT / "runs/production/train2000-20261212"
D = Path(__file__).resolve().parent.parent
IDENTITY = ROOT / "runs/data/mmd-test1000-identity/identity.json"
TEST = ROOT / "datasets/Test1000"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Export:
    def __init__(self, arm, checkpoint, checkpoint_sha, config):
        self.started = time.monotonic()
        self.path = D / arm
        self.path.mkdir()
        identity = json.loads(IDENTITY.read_text())
        self.stems = {Path(n).stem: n for n in identity["official_visible_ids"]}
        self.files = identity["files"]
        assert len(self.stems) == 1000 and sha(checkpoint) == checkpoint_sha
        self.report = dict(split="Test1000", checkpoint_path=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                           config_sha256=sha(config), identity_sha256=sha(IDENTITY), ema_used=True, labels_read=False,
                           row_format=["class", "cx", "cy", "w", "h", "confidence"])
        self.values, self.dims = {}, {}

    def add(self, stem, w, h, rows):
        assert stem in self.stems and stem not in self.values and 0 < len(rows) <= 300
        self.values[stem], self.dims[stem] = rows, [w, h]
        if len(self.values) % 100 == 0:
            (self.path / "progress.json").write_text(json.dumps(dict(
                done=len(self.values), of=1000, seconds=time.monotonic() - self.started)))

    def finish(self, source, last_epoch, ema_updates, fingerprint, precision, resize):
        assert self.values.keys() == self.stems.keys()
        path = self.path / "candidates.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump({k: self.values[k] for k in self.stems}, f, allow_nan=False)
        report = dict(**self.report, images=len(self.values), image_stems=list(self.stems), dimensions=self.dims,
                      last_epoch=last_epoch, ema_updates=ema_updates, loaded_ema_sha256=fingerprint,
                      source_sha256=sha(Path(source)), output_sha256=sha(Path(__file__)),
                      candidate_sha256=sha(path), rows_total=sum(map(len, self.values.values())),
                      candidate_contract=dict(precision=precision, resize=resize, resolution=1024, topk=300, nms=False,
                          coordinates="clipped-original-normalized-cxcywh", color="RGB"),
                      peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      seconds=time.monotonic() - self.started, exit_code=0)
        (self.path / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
        print(json.dumps({k: v for k, v in report.items() if k not in ("image_stems", "dimensions")}))
