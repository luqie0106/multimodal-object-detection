"""Cold adapter for a pre-existing L E6 NATIVE/FULL sealed record.

Use original px_rows, core.E.unpack and core.nms from the pinned scorer.
No geometry parser, ordering, NMS, labels, model call or GT here.
"""
import math


def native_ingress(record, arm, *, px_rows, unpack, nms, old_ingress=None):
    if arm not in ("NATIVE", "FULL"):
        raise ValueError("only the locked mature comparison")
    decoded = record["arms"][arm]
    raw = record["raw_query_flat_ids"]
    retained = record["retained_query_flat_ids"][arm]
    width, height = record["width"], record["height"]
    labels, boxes, scores = (decoded[k] for k in ("labels", "boxes", "scores"))
    if width <= 0 or height <= 0 or len(raw) != len(set(raw)):
        raise ValueError("invalid image or undeclared identity collision")
    if not all(type(k) is int and 0 <= k < 900 * 12 for k in raw):
        raise ValueError("wrong raw query domain")
    if not (len(retained) == len(set(retained)) == len(labels) == len(boxes) == len(scores)):
        raise ValueError("split ordinal cannot recover missing identity")
    raw_set = set(raw)
    if any(type(k) is not int or k not in raw_set or k % 12 != cat
           for k, cat in zip(retained, labels, strict=True)):
        raise ValueError("retained query/class identity mismatch")
    to_keep = []
    for k, (x, y, X, Y), p in zip(retained, boxes, scores, strict=True):
        if not all(map(math.isfinite, (x, y, X, Y, p))) or not (0 <= p <= 1):
            raise ValueError("untrusted row")
        if p >= .001 and max(x, 0) < min(X, width) and max(y, 0) < min(Y, height):
            to_keep.append(k)
    rows = px_rows(decoded, width, height)
    stem = "seal_identity_key"
    packed = unpack({stem: rows})[stem]
    if len(packed) != len(to_keep) or any(r.category != k % 12
            for r, k in zip(packed, to_keep, strict=True)):
        raise ValueError("old decoder row-tail correspondence failed")
    ins = {id(b): k for k, b in zip(to_keep, packed, strict=True)}
    survivors = nms([r for r in packed if r.confidence >= .001], .7)
    if any(id(b) not in ins for b in survivors):
        raise ValueError("old NMS changed row objects; prove native ids by instrumenting it, do not match float keys")
    if old_ingress is not None and survivors != old_ingress:
        raise ValueError("original geometry / score / ordering differs")
    return tuple(zip(to_keep, packed, strict=True)), tuple((ins[id(b)], b) for b in survivors)
