"""Separate GT-free replay of a single production recipe; never invoked by G1.

All rows use the same interpolation strength. Supply the *matching* prediction
bank, dimensions and published prompt cache, not a bank from another pool.
"""
import argparse
import hashlib
from pathlib import Path

import common as C
import r15_score as P
import r38_r39_evaluate as E

LEVELS = (0, 33, 66, 100)


def interpolate(rows, evidence, size, params, percent):
    if percent not in LEVELS:
        raise ValueError(percent)
    if percent == 0:
        return rows
    target, _, _ = C.apply(rows, evidence, size, "S2", params)
    if percent == 100:
        return target
    # Interpolating normalized cxcywh and pixel xyxy is equivalent (linear).
    p = percent / 100
    return [old if old is new else C.Box(old.category,
            tuple(x + p * (y - x) for x, y in zip(old.xywh, new.xywh)), old.confidence)
            for old, new in zip(rows, target)]


def replay(predictions, dimensions, cache, source, percent, out):
    bank, sizes = E.unpack(P.read(predictions)), P.read(dimensions)
    params = C.load_protocol()["strategies"]["S2"]
    result = {}
    digest = hashlib.sha256()
    for stem, rows in bank.items():
        size = sizes[stem]
        ev = C.read_evidence(cache, stem, {source: bank}, size)[source]
        digest.update(bytes.fromhex(C.sha(C.evidence_path(cache, stem))))
        result[stem] = interpolate(rows, ev, size, params, percent)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "predictions.json.gz"
    E.save_bank(path, result)
    C.write_json(out / "recipe.json", {
        "mode": "production-only", "formula": "S0 + (percent / 100) * (S2 - S0)",
        "percent": percent, "source": source, "images": len(bank),
        "protocol_sha256": C.sha(C.PROTOCOL), "code_sha256": C.sha(__file__),
        "common_sha256": C.sha(C.HERE / "common.py"),
        "input_sha256": C.sha(predictions), "dimensions_sha256": C.sha(dimensions),
        "cache_sha256_of_digests_in_bank_order": digest.hexdigest(),
        "output_sha256": C.sha(path),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "dimensions", "cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--percent", type=int, choices=LEVELS, required=True)
    replay(**vars(parser.parse_args()))
