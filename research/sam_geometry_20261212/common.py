"""Shared SAM-G1 helpers: frozen assets, evidence files, geometry and strategies.

Numpy only. Pixel boxes are continuous original-image xyxy with the unified
scorer's convention: pixel column j covers [j, j + 1), IoU has no +1 term, and
normalized boxes are the evaluator's (cx, cy, w, h) divided by (W, H).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from e05_competition_eval import Box, valid_box, validation_images  # noqa: E402

PROTOCOL = HERE / "protocol.json"
SOURCES = ("ECDet", "P2E2", "P13E2")
FIELDS = ("prompt", "sam", "area", "inside", "iou_pred", "stability", "ncomp", "largest")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol():
    return json.loads(PROTOCOL.read_text(encoding="utf-8"))


def write_json(path, value):
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(plain(value), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- frozen assets

def h600(root, protocol):
    """Manifest-order stems, RGB paths, dims {stem: (W, H)} and scene/fold maps. No GT."""
    import r15_score as P
    import r38_r39_evaluate as E
    spec = P.read(root / protocol["spec"])
    images = validation_images(E.checked(root, spec["manifest"]), root / protocol["dataset"])
    stems = [p.stem for p in images]
    dims = P.read(E.checked(root, spec["dimensions"]))
    folds = P.read(E.checked(root, spec["folds"]))["folds"]
    scene = {r["stem"]: r["scene"] for rows in folds for r in rows}
    fold = {r["stem"]: i for i, rows in enumerate(folds) for r in rows}
    if len(stems) != 600 or set(scene) != set(stems) or not set(stems) <= set(dims):
        raise ValueError("H600 manifest, folds and dimensions do not cover the same 600 images")
    return spec, stems, dict(zip(stems, images)), {s: tuple(dims[s]) for s in stems}, scene, fold


def truth(root, spec, stems):
    import r38_r39_evaluate as E
    gt, _ = E.truth_inputs(root, spec, stems)
    return gt


def load_source(root, record, stems):
    """SHA-checked frozen candidate file -> {stem: [Box]} in its stored row order."""
    import r15_score as P
    import r38_r39_evaluate as E
    raw = P.read(E.checked(root, record))
    if record.get("selector"):
        raw = raw[record["selector"]]
    if set(raw) != set(stems):
        raise ValueError(f"Candidate coverage differs from H600: {record['path']}")
    bank = E.unpack(raw)
    return {s: bank[s] for s in stems}


def load_sources(root, protocol, stems):
    return {name: load_source(root, protocol["sources"][name], stems) for name in SOURCES}


# ------------------------------------------------------------------- geometry

def to_pixel(boxes, size):
    """[Box] -> (n, 4) continuous original-pixel xyxy (no clipping, no +1)."""
    W, H = size
    if not boxes:
        return np.zeros((0, 4))
    return np.array([b.xyxy for b in boxes], dtype=np.float64) * np.array([W, H, W, H], dtype=np.float64)


def to_box(xyxy, size, like):
    """Continuous pixel xyxy -> evaluator Box; class and confidence are copied from `like`."""
    W, H = size
    x1, x2 = np.clip([xyxy[0], xyxy[2]], 0.0, W)
    y1, y2 = np.clip([xyxy[1], xyxy[3]], 0.0, H)
    return Box(like.category, (float((x1 + x2) / 2 / W), float((y1 + y2) / 2 / H),
                               float((x2 - x1) / W), float((y2 - y1) / H)), like.confidence)


def sam_prompt(xyxy, size, resolution=1024):
    """Continuous box -> SAM2 box prompt in original pixels.

    SAM2 trains box prompts with sam2.utils.misc.mask_to_box (inclusive last pixel
    index in the resized frame) and the prompt encoder adds +0.5 to every corner.
    A continuous right edge X2 therefore corresponds to index X2*s - 1, i.e. X2 - W/res
    in the original frame (s = res / W). The left/top edges are already pixel starts.
    """
    W, H = size
    p = np.array(xyxy, dtype=np.float64, copy=True)
    p[:, 2] = np.maximum(p[:, 2] - W / resolution, p[:, 0])
    p[:, 3] = np.maximum(p[:, 3] - H / resolution, p[:, 1])
    return p


def iou_pairs(a, b):
    """Row-wise IoU of (n, 4) xyxy arrays; NaN rows give NaN."""
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        out = inter / union
    out[union <= 0] = 0.0
    return out


def outward(box, gt):
    """Outward-signed edge errors (L, T, R, B): positive = box extends beyond GT."""
    return np.stack([gt[:, 0] - box[:, 0], gt[:, 1] - box[:, 1], box[:, 2] - gt[:, 2], box[:, 3] - gt[:, 3]], 1)


def strategy(name, d, m, valid, params):
    """Pre-registered coordinate rules. Returns new xyxy and a per-row changed flag.

    S0: original. S1: SAM mask box when the mask is non-empty.
    S2: each edge moves half-way to the SAM edge only if that move is at most
        `max_move_fraction` of the original box extent along the edge normal.
    """
    if name == "S0":
        return d.copy(), np.zeros(len(d), bool)
    if name == "S1":
        out = np.where(valid[:, None], m, d)
        return out, valid & np.any(out != d, 1)
    if name == "S2":
        delta = np.where(valid[:, None], m - d, 0.0)
        extent = np.stack([d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]] * 2, 1)  # w, h, w, h
        gate = np.abs(delta) <= params["max_move_fraction"] * extent
        out = d + params["step"] * np.where(gate, delta, 0.0)
        return out, np.any(out != d, 1)
    raise ValueError(name)


def apply(rows, ev, size, name, params):
    """Strategy on one image. Unchanged rows keep their original Box objects.

    Rows the unified scorer already drops (invalid geometry) are never edited, so a
    rule cannot turn a discarded row into a new scored candidate.
    """
    d = to_pixel(rows, size)
    m = ev["sam"]
    valid = (ev["area"] > 0) & np.array([valid_box(b) for b in rows], bool).reshape(-1)
    out, changed = strategy(name, d, np.where(valid[:, None], m, d), valid, params)
    return [to_box(out[i], size, b) if changed[i] else b for i, b in enumerate(rows)], changed, out - d


# -------------------------------------------------------------------- evidence

def evidence_path(directory, stem):
    return Path(directory) / "images" / f"{stem}.npz"


def save_evidence(path, size, per_source, timing):
    payload = {"W": np.int64(size[0]), "H": np.int64(size[1])}
    for name, fields in per_source.items():
        for key in FIELDS:
            payload[f"{name}__{key}"] = fields[key]
    for key, value in timing.items():
        payload[f"t__{key}"] = np.float64(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def read_evidence(directory, stem, rows, size):
    """Per-source evidence aligned to the frozen rows; the stored prompts must match exactly."""
    with np.load(evidence_path(directory, stem)) as z:
        if (int(z["W"]), int(z["H"])) != tuple(size):
            raise ValueError(f"Evidence image size differs from dimensions.json: {stem}")
        out = {}
        for name, boxes in rows.items():
            ev = {key: z[f"{name}__{key}"] for key in FIELDS}
            if not np.array_equal(ev["prompt"], to_pixel(boxes[stem], size)):
                raise ValueError(f"Evidence rows are not aligned with frozen {name} candidates: {stem}")
            out[name] = ev
        return out


def stage_stems(directory, stage):
    record = json.loads((Path(directory) / f"stage-{stage}.json").read_text(encoding="utf-8"))
    if record.get("exit_code") != 0:
        raise ValueError(f"Stage A {stage} did not complete")
    return record["stems"]


# ------------------------------------------------------------------ statistics

def size_band(side, edges):
    """Index of the half-open band [edge_k, edge_k+1) containing each value."""
    return np.searchsorted(np.asarray(edges, float), side, side="right")


def crowd_band(ioa, edges):
    """0 for exactly edges[0], then the bands (edges_k, edges_k+1] and above the last edge."""
    return np.searchsorted(np.asarray(edges, float), ioa, side="left")


def scene_draws(stems, scene, draws, seed):
    """Per-image scene-multinomial weights, identical to the EB/EH fixed-pool protocol."""
    scenes = sorted({scene[s] for s in stems})
    sid = np.array([scenes.index(scene[s]) for s in stems])
    return np.random.default_rng(seed).multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=draws)[:, sid]


def ratio_diff_ci(num_a, den_a, num_b, den_b, weights):
    """Point and percentile CI of sum(num_a)/sum(den_a) - sum(num_b)/sum(den_b) on shared draws."""
    point = num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum() if den_a.sum() and den_b.sum() else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (weights @ num_a) / (weights @ den_a) - (weights @ num_b) / (weights @ den_b)
    boot = boot[np.isfinite(boot)]
    return {"point": float(point), "ci95": np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) else None}


def ratio_ci(num, den, weights, scale=1.0):
    """Point and percentile CI of sum(num)/sum(den) under per-image bootstrap weights."""
    point = scale * num.sum() / den.sum() if den.sum() else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = scale * (weights @ num) / (weights @ den)
    boot = boot[np.isfinite(boot)]
    return {"point": float(point), "ci95": np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) else None}
