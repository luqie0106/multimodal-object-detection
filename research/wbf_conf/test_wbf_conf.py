"""Bit-level checks of wbf_conf_core against ensemble_boxes.

Run without pytest:  python -B research/wbf_conf/test_wbf_conf.py   (pytest also collects the test_* functions).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_boxes import weighted_boxes_fusion  # noqa: E402

import wbf_conf_core as C  # noqa: E402


def scene(seed, streams=5, per_stream=40, classes=3, dup=True):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.05, 0.6, size=(12, 2))
    boxes, scores, labels = [], [], []
    for _ in range(streams):
        b, s, l = [], [], []
        for k in range(per_stream):
            cx, cy = base[k % 12] + rng.normal(0, 0.01, 2)
            w, h = rng.uniform(0.05, 0.2, 2)
            b.append([cx, cy, min(cx + w, 1), min(cy + h, 1)])
            s.append(float(rng.uniform(0.001, 1)))
            l.append(int(rng.integers(0, classes)))
            if dup and k % 7 == 0:  # same stream repeats a box: the case where library variants diverge
                b.append([cx + 0.002, cy, min(cx + w, 1), min(cy + h, 1)])
                s.append(float(rng.uniform(0.001, 1)))
                l.append(l[-1])
        boxes.append(b), scores.append(s), labels.append(l)
    return boxes, scores, labels


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def check_library(seed, weights):
    boxes, scores, labels = scene(seed)
    clusters, w = C.cluster(boxes, scores, labels, weights, 0.75, 0.001)
    mine = C.aggregate(clusters, w)
    for name, lib in C.LIBRARY_NAME.items():
        b, s, l = weighted_boxes_fusion(boxes, scores, labels, weights=weights, iou_thr=0.75, skip_box_thr=0.001,
                                        conf_type=lib)
        assert np.array_equal(mine[name]["conf"], s), (seed, weights, name)
        assert np.array_equal(mine[name]["coords"], b), (seed, weights, name)
        assert np.array_equal(mine[name]["labels"], l), (seed, weights, name)


def test_library_types_exact():
    for seed in range(6):
        for weights in ([1, 1, 1, 1, 1], [0.159, 0.636, 2, 4, 0.5], [4, 4, 0.5, 0.5, 1]):
            check_library(seed, weights)


def test_new_types_hand_values():
    boxes = [[[0.1, 0.1, 0.5, 0.5]], [[0.1, 0.1, 0.5, 0.5]], [[0.1, 0.1, 0.5, 0.5]], [[0.7, 0.7, 0.9, 0.9]]]
    scores = [[0.8], [0.4], [0.2], [0.9]]
    labels = [[0], [0], [0], [0]]
    weights = [1.0, 2.0, 1.0, 4.0]
    clusters, w = C.cluster(boxes, scores, labels, weights, 0.75, 0.001)
    out = C.aggregate(clusters, w)
    by_n = {int(n): i for i, n in enumerate(out["avg"]["n_streams"])}
    i3, i1 = by_n[3], by_n[1]
    assert close(out["avg"]["conf"][i3], (0.8 * 1 + 0.4 * 2 + 0.2 * 1) / 8)  # absent stream counts as 0
    assert close(out["avg"]["conf"][i1], 0.9 * 4 / 8)
    assert close(out["arith_mean"]["conf"][i3], (0.8 + 0.4 + 0.2) / 3)
    assert close(out["w_mean"]["conf"][i3], (0.8 + 0.8 + 0.2) / 4)
    assert close(out["max_raw"]["conf"][i3], 0.8)
    assert close(out["max_lib"]["conf"][i3], 0.8 / 4)  # library max: max(w*s)/max(w); max(w*s)=0.8
    assert close(out["max_lib"]["conf"][i1], 0.9)
    # no repeats -> the three library averages coincide
    for t in ("box_and_model_avg", "absent_model_aware_avg"):
        assert np.allclose(out[t]["conf"], out["avg"]["conf"])


def test_equal_weights_means_agree_only_when_all_present():
    boxes = [[[0.1, 0.1, 0.5, 0.5]]] * 3
    clusters, w = C.cluster(boxes, [[0.9], [0.6], [0.3]], [[0]] * 3, [1, 1, 1], 0.75, 0.001)
    out = C.aggregate(clusters, w)
    assert close(out["avg"]["conf"][0], 0.6) and close(out["arith_mean"]["conf"][0], 0.6)
    boxes = [[[0.1, 0.1, 0.5, 0.5]], [[0.1, 0.1, 0.5, 0.5]], []]
    clusters, w = C.cluster(boxes, [[0.9], [0.6], []], [[0], [0], []], [1, 1, 1], 0.75, 0.001)
    out = C.aggregate(clusters, w)
    assert close(out["avg"]["conf"][0], 1.5 / 3) and close(out["arith_mean"]["conf"][0], 0.75)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
