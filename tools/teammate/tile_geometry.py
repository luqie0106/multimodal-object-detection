"""Pure-python tile geometry for R10 native-resolution tiling (no torch/numpy so it can be unit-tested anywhere).

Windows are square tiles of side `tile` with the requested fractional overlap; the last window on each axis is flush with the
image border. An image smaller than the tile on either axis is NOT tiled (whole-image fallback, handled by the caller).
All box coordinates here are pixels, (x1, y1, x2, y2); nothing is clipped.
"""

from math import ceil


def positions(length, tile, overlap):
    if length <= tile:
        return [0]
    step = tile * (1 - overlap)
    count = ceil((length - tile) / step) + 1
    raw = [round(i * step) for i in range(count)]
    raw[-1] = length - tile
    return raw


def windows(width, height, tile, overlap):
    """Row-major list of (x0, y0) top-left corners, or [] when the image must use the whole-image fallback."""
    if width < tile or height < tile:
        return []
    return [(x, y) for y in positions(height, tile, overlap) for x in positions(width, tile, overlap)]


def to_original(box, window):
    """Tile-pixel box -> original-image pixel box (pure translation, tile input is native: no scaling)."""
    x0, y0 = window
    return (box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0)


def to_tile(box, window):
    x0, y0 = window
    return (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)


def internal_edges(window, tile, width, height):
    """Which sides of the window are internal tile boundaries (not the original image border): (left, top, right, bottom)."""
    x0, y0 = window
    return (x0 > 0, y0 > 0, x0 + tile < width, y0 + tile < height)


def edge_touch(box_tile, window, tile, width, height, margin=2.0):
    """Prediction edge-touching (R2): a box edge within `margin` px of the tile border.

    Returns (internal, border): touching an internal tile boundary vs touching the original image border. A box edge can
    lie beyond the tile (pre-clip coordinates), which also counts as touching."""
    left, top, right, bottom = internal_edges(window, tile, width, height)
    x1, y1, x2, y2 = box_tile
    sides = (x1 < margin, y1 < margin, x2 > tile - margin, y2 > tile - margin)
    internal = any(s and i for s, i in zip(sides, (left, top, right, bottom)))
    border = any(s and not i for s, i in zip(sides, (left, top, right, bottom)))
    return internal, border


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def dedup(rows, threshold=0.70):
    """Class-aware NMS across windows. rows: (label, score, (x1, y1, x2, y2), tile_id). Keeps the highest score; stable order."""
    kept, by_label = [], {}
    for row in sorted(rows, key=lambda r: -r[1]):
        group = by_label.setdefault(row[0], [])
        if all(iou(k[2], row[2]) < threshold for k in group):
            group.append(row)
            kept.append(row)
    return kept


def check_fallback_contract(sidecar, expect):
    """Whole-image fallback cache must be the same model/preprocess/data as the tile run, or refuse.

    sidecar: dict read from <cache>.json; expect: dict with checkpoint_sha256, imgsz, holdout_sha256, image_list_sha256, candidate_sha256
    (the last one is the hash of the cache file actually being read). Raises ValueError listing every mismatch."""
    bad = [f"{k}: sidecar={sidecar.get(k)!r} expected={v!r}" for k, v in expect.items() if sidecar.get(k) != v]
    if sidecar.get("status") != "complete":
        bad.append(f"status: {sidecar.get('status')!r}")
    if sidecar.get("ir_override", "none") != "none":
        bad.append(f"ir_override: {sidecar.get('ir_override')!r}")
    if bad:
        raise ValueError("fallback cache contract mismatch: " + "; ".join(bad))


def merge_without_fallback(base, with_slice, fallback_stems):
    """Fusion-arm assembly: images that fell back to a whole-image result get EXACTLY the base arm's output (no extra vote)."""
    return {s: (base[s] if s in fallback_stems else with_slice[s]) for s in base}
