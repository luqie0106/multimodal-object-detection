"""The narrow PBJ conditional endpoint. No data or dependencies on import."""
from collections import defaultdict
from hashlib import sha256

CUTS = tuple(x / 100 for x in range(50, 100, 5))


def require(test, reason):
    if not test:
        raise ValueError(reason)


def iou(a, b):
    i = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    aa = (a[2]-a[0])*(a[3]-a[1])
    bb = (b[2]-b[0])*(b[3]-b[1])
    return i/(aa+bb-i) if aa+bb-i > 0 else 0.


def pair_target(a, b, same_class_gt):
    """No scene/GT metadata is an input feature; this is only the response."""
    ga, gb = [[(j, iou(box, gt)) for j, gt in enumerate(same_class_gt)] for box in (a, b)]
    a50 = [(j, v) for j, v in ga if v >= .50]
    b50 = [(j, v) for j, v in gb if v >= .50]
    if not a50 or not b50:
        return None, "one_or_both_below_50"
    if len(a50) != 1 or len(b50) != 1:
        return None, "ambiguous_instance"
    if a50[0][0] != b50[0][0]:
        return None, "different_instance"
    va, vb = a50[0][1], b50[0][1]
    d = sum(int(va >= t)-int(vb >= t) for t in CUTS)
    return (d, va-vb), "same_instance"


def donor_permutation(strata, scenes):
    """Guaranteed cross-scene bijection if max scenes' multiplicity <= n/2."""
    require(len(strata) == len(scenes), "strata/scene alignment")
    groups = defaultdict(list)
    for row, key in enumerate(strata):
        groups[key].append(row)
    out = [-1]*len(scenes)
    for key, rows in groups.items():
        by_scene = defaultdict(list)
        for i in rows:
            by_scene[scenes[i]].append(i)
        n = len(rows)
        m = max(map(len, by_scene.values()))
        if 2*m > n:
            continue
        def digest(v):
            return sha256(repr((2026121907, key, v)).encode()).digest()
        ordered = [i for scene in sorted(by_scene, key=digest)
                   for i in sorted(by_scene[scene], key=digest)]
        for k, i in enumerate(ordered):
            out[i] = ordered[(k+m) % n]
        require(set(out[i] for i in rows) == set(rows), "not a permutation")
        require(all(scenes[out[i]] != scenes[i] for i in rows), "same-scene donor")
    return out
