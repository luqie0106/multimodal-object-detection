"""One WBF clustering pass, several cluster-confidence aggregations.

Clustering in ensemble_boxes.weighted_boxes_fusion does not depend on ``conf_type`` (the sort key, the matcher and the
coordinate average all use score*weight), so the clusters can be built once and scored several ways. The loop below
reuses the library's own ``prefilter_boxes``, ``find_matching_box_fast`` and ``get_weighted_box`` so that cluster
membership and coordinates are the library's. Confidence formulas for the four library types copy the library's
post-loop code operation by operation (including its float32 round trips); ``test_wbf_conf.py`` and the job's
verification step compare them with the library bit for bit.

Per cluster with n boxes, member score s_i, stream weight w_i, M streams, W = sum of all stream weights:

* avg                    sum(w_i s_i)/n * min(M,n)/W        (= sum(w_i s_i)/W when no stream repeats; absent = 0)
* max_lib                max(w_i s_i)/max(w)                (library 'max': weight scaled, NOT the raw maximum)
* box_and_model_avg      library hybrid; equals avg unless a stream repeats inside a cluster
* absent_model_aware_avg library; equals avg unless a stream repeats inside a cluster
* max_raw                max(s_i)                           (true maximum, independent of weights)
* arith_mean             mean(s_i)                          (unweighted, no absent penalty)
* w_mean                 sum(w_i s_i)/sum(w_i)              (weighted by present boxes only, no absent penalty)
"""
from __future__ import annotations

import numpy as np
from ensemble_boxes.ensemble_boxes_wbf import find_matching_box_fast, get_weighted_box, prefilter_boxes

CONF_TYPES = ("avg", "max_lib", "max_raw", "box_and_model_avg", "absent_model_aware_avg", "arith_mean", "w_mean")
LIBRARY_NAME = {"avg": "avg", "max_lib": "max", "box_and_model_avg": "box_and_model_avg",
                "absent_model_aware_avg": "absent_model_aware_avg"}


def cluster(boxes_list, scores_list, labels_list, weights, iou_thr, skip_box_thr):
    """Return (clusters, weights). clusters: list over labels of (weighted_boxes[n,8], members list)."""
    weights = np.array(weights)
    filtered = prefilter_boxes(boxes_list, scores_list, labels_list, weights, skip_box_thr)
    clusters = []
    for label in filtered:
        arr = filtered[label]
        new_boxes = []
        weighted = np.empty((0, 8))
        for j in range(len(arr)):
            index, _ = find_matching_box_fast(weighted, arr[j], iou_thr)
            if index != -1:
                new_boxes[index].append(arr[j])
                weighted[index] = get_weighted_box(new_boxes[index], "avg")
            else:
                new_boxes.append([arr[j].copy()])
                weighted = np.vstack((weighted, arr[j].copy()))
        clusters.append((weighted, new_boxes))
    return clusters, weights


def aggregate(clusters, weights, types=CONF_TYPES, allows_overflow=False):
    """-> {type: dict(coords[N,4], labels[N], conf[N], n_boxes[N], n_streams[N], stream_mask[N])} in library order."""
    count = len(weights)
    total = weights.sum()
    wmax = weights.max()
    rows = {t: [] for t in types}
    coords, labels, support = [], [], []
    for weighted, members in clusters:
        for i, group in enumerate(members):
            mem = np.asarray(group)
            n = len(mem)
            ws, ww, model = mem[:, 1], mem[:, 2], mem[:, 3]
            first = weighted[i, 1]
            summed_w = weighted[i, 2]
            unique, idx = np.unique(model, return_index=True)
            mask = 0
            for u in unique.astype(int):
                mask |= 1 << u
            coords.append(weighted[i, 4:])
            labels.append(weighted[i, 0])
            support.append((n, len(unique), mask))
            for t in types:
                if t == "avg":
                    v = first * min(count, n) / total if not allows_overflow else first * n / total
                elif t == "max_lib":
                    top = ws.max()
                    v = (float(np.float32(top)) if n > 1 else top) / wmax
                elif t == "box_and_model_avg":
                    v = first * n / summed_w
                    v = v * ww[idx].sum() / total
                elif t == "absent_model_aware_avg":
                    absent = np.ones(count, dtype=bool)
                    absent[unique.astype(int)] = False
                    v = first * n / (summed_w + weights[absent].sum())
                elif t == "max_raw":
                    v = (ws / ww).max()
                elif t == "arith_mean":
                    v = (ws / ww).mean()
                elif t == "w_mean":
                    v = ws.sum() / ww.sum()
                else:
                    raise ValueError(t)
                rows[t].append(v)
    if not coords:
        empty = dict(coords=np.zeros((0, 4)), labels=np.zeros(0), conf=np.zeros(0), n_boxes=np.zeros(0, int),
                     n_streams=np.zeros(0, int), stream_mask=np.zeros(0, np.int64))
        return {t: empty for t in types}
    coords = np.asarray(coords)
    labels = np.asarray(labels)
    sup = np.asarray(support, dtype=np.int64)
    out = {}
    for t in types:
        conf = np.asarray(rows[t], dtype=np.float64)
        order = conf.argsort()[::-1]  # same call as the library (quicksort, reversed) so ties permute identically
        out[t] = dict(coords=coords[order], labels=labels[order], conf=conf[order], n_boxes=sup[order, 0],
                      n_streams=sup[order, 1], stream_mask=sup[order, 2])
    return out
