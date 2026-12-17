"""CMGA-R control identities and the preregistered mAP-only decision."""
from hashlib import sha256


def donors(rows):
    """stem -> (scene, native resolution, valid-rate bin, A-defined contrast bin).
    Exact stratum only; deterministic selection with replacement. No labels.
    """
    groups = {}
    for stem, (scene, resolution, valid, contrast) in rows.items():
        groups.setdefault((resolution, valid, contrast), []).append((stem, scene))
    result = {}
    for group in groups.values():
        for stem, scene in group:
            candidates = [x for x, s in group if s != scene]
            if not candidates:
                raise ValueError(f"No cross-scene donor for {stem}; do not drop examples")
            result[stem] = min(candidates, key=lambda t:
                sha256(f"20261216:{stem}:{t}".encode()).digest())
    return result


def contrasts(pool):
    """Input: E05 series()['map12'] arrays from DC-R: point, 2400 draws, 5 folds."""
    import numpy as np
    outcome = {}
    for baseline in ("F0", "R", "C", "shiftQ", "donor"):
        delta = pool["I"][:, 0] - pool[baseline][:, 0]
        if delta.shape != (2406,) or not np.isfinite(delta).all():
            raise ValueError("incomplete or nonfinite paired mAP")
        lo, hi = np.quantile(delta[1:2401], [1/120, 119/120])
        folds = delta[2401:]
        outcome[baseline] = dict(pp=float(delta[0]), lo=float(lo), hi=float(hi),
                                 folds=folds.tolist())
        if baseline in ("F0", "R", "C"):
            outcome[baseline]["pass"] = bool(delta[0] >= .10 and lo > 0 and (folds > 0).sum() >= 4)
    return outcome, all(outcome[k]["pass"] for k in ("F0", "R", "C"))
