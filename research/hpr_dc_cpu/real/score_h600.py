"""Use the verified production-credit joint replay; no predictor or head is trained here."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

CORE_SHA = "59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea"
C3_H600_RAW = "168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc"
ARMS = ("REF","T","V")


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1<<20), b""):
            h.update(block)
        return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-core", required=True, type=Path)
    p.add_argument("--original-c3-h600-raw", required=True, type=Path)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--authorized-execution", action="store_true")
    a = p.parse_args()
    from .contract import in_authorized_service
    if not in_authorized_service() or not a.authorized_execution or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        p.error("requires separate locked H600 scoring authorization and CUDA disabled")
    if sha(a.replay_core) != CORE_SHA or sha(a.original_c3_h600_raw) != C3_H600_RAW:
        raise RuntimeError("old mature replay or C3 H600 raw provenance mismatch")
    out = a.run_dir/"score-h600"
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("sealed_mature_joint", a.replay_core)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.OUT = out
    begin = time.monotonic()
    c3s = [i for i,v in enumerate(m.labels) if v == "C3"]
    if len(c3s) != 1:
        raise RuntimeError("expected exactly the original C3 stream, not XFinal or ECDet")
    c3 = c3s[0]
    if any(not m.refs[p] for p in ("P2E2","P13E2")):
        raise RuntimeError("missing sealed mature baseline")
    banks = {"REF": m.take(m.P.read(a.original_c3_h600_raw), thr=.7, minp=0.)}
    if m.streams[c3][1] != banks["REF"]:
        raise RuntimeError("mature C3 not the normalized C3 Final100 H600 candidate bank")
    for arm in ARMS[1:]:
        folder = a.run_dir/f"{arm}-h600"
        report = json.loads((folder/"exported.json").read_text())
        rows = folder/"candidates.json.gz"
        if not report["ok"] or (report["arm"],report["split"],report["images"],report["candidate_sha256"]) != (arm,"H600",600,sha(rows)):
            raise RuntimeError(f"unsealed H600 export for {arm}")
        banks[arm] = m.take(m.P.read(rows), thr=.7, minp=0.)
    results = {"single": {}, "P2E2": {}, "P13E2": {}}
    for arm, rows in banks.items():
        s = m.evaluate({k:m.submit(boxes, 0) for k,boxes in rows.items()}, f"single-{arm}")
        results["single"][arm] = m.stat(s)
    for pool in ("P2E2","P13E2"):
        m.switch(pool)
        agg = {}
        for arm in ARMS:
            preds = {}
            for stem in m.stems:
                pp = [v[stem] for _,v,_ in m.streams]
                pp[c3] = banks[arm][stem]
                result = m.compose(pp,stem,"REF")["REF"]
                if arm=="REF" and result != m.refs[pool][stem]:
                    raise RuntimeError(f"mature baseline did not reproduce exactly: {pool}/{stem}")
                preds[stem] = result
            score = m.evaluate(preds,f"{pool}-{arm}")
            agg[arm] = score
            results[pool][arm] = m.stat(score)
        results[pool]["T-minus"] = {arm:m.delta(agg["T"], agg[arm]) for arm in ("REF","V")}
        # Keep resource/useful stage evidence if the other pool later blocks.
        m.publish(out/f"{pool}.json", dict(reference_hash=CORE_SHA, pool=pool, arms=results[pool]))
    m.publish(out/"results.json",dict(pools=results, elapsed=time.monotonic()-begin,
                                     c3_weight=float(m.ww[c3]), cpu_s=time.process_time()))


if __name__ == "__main__":
    main()

