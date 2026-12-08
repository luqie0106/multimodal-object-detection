"""Minimal B3 edge-visible box fusion core.

Input clusters must already be frozen by the caller's B0 WBF association.  This
module never matches candidates or changes confidence/member membership; it
only recomputes each coordinate from members whose corresponding edge is visible.
"""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Sequence


EDGE_NAMES = ("left", "top", "right", "bottom")


@dataclass(frozen=True)
class EdgeMember:
    source_id: str
    category: int
    score: float
    source_weight: float
    xyxy: tuple[float, float, float, float]
    visible: tuple[bool, bool, bool, bool]
    whole_image_anchor: bool = False


@dataclass(frozen=True)
class FrozenCluster:
    category: int
    confidence: float
    baseline_xyxy: tuple[float, float, float, float]
    members: tuple[EdgeMember, ...]


@dataclass(frozen=True)
class EdgeFusionResult:
    category: int
    confidence: float
    xyxy: tuple[float, float, float, float] | None
    member_count: int
    edge_observation_counts: tuple[int, int, int, int]
    recomputed_edges: tuple[str, ...]
    anchor_fallback_edges: tuple[str, ...]
    drop_reason: str | None


@dataclass(frozen=True)
class ClippedR10Box:
    xyxy: tuple[float, float, float, float] | None
    clipped_sides: tuple[str, ...]


def _exact_int(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"boolean is not an integer {field}: {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid integer field {field}: {value!r}") from exc
    if not isfinite(number) or not number.is_integer():
        raise ValueError(f"non-integer {field}: {value!r}")
    return int(number)


def tile_positions(length: int, tile: int, overlap: float) -> list[int]:
    """Reproduce the R10 collector's flush-to-border window positions."""
    if length <= 0 or tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("image length/tile must be positive and overlap in [0, 1)")
    if length <= tile:
        return [0]
    step = tile * (1 - overlap)
    count = ceil((length - tile) / step) + 1
    starts = [round(i * step) for i in range(count)]
    starts[-1] = length - tile
    return starts


def r10_windows(width: int, height: int, tile: int = 768, overlap: float = 0.2) -> list[tuple[int, int]]:
    """Row-major R10 window origins; [] indicates whole-image fallback."""
    if width < tile or height < tile:
        return []
    return [(x, y) for y in tile_positions(height, tile, overlap)
            for x in tile_positions(width, tile, overlap)]


def r10_edge_visibility(
    tile_xyxy: Sequence[float], window_xy: Sequence[int], image_wh: Sequence[int],
    tile: int = 768, margin: float = 2.0,
) -> tuple[bool, bool, bool, bool]:
    """Return left/top/right/bottom visibility using the frozen R2 <2px rule.

    A side touching an interior tile edge is marked unobservable. A side at the
    real image boundary stays visible. Coordinates are pre-clip tile pixels, as
    stored in the R10 raw row schema.
    """
    if len(tile_xyxy) != 4 or len(window_xy) != 2 or len(image_wh) != 2:
        raise ValueError("expected tile xyxy, window xy, and image width/height")
    x1, y1, x2, y2 = map(float, tile_xyxy)
    x0, y0 = (_exact_int(v, "window coordinate") for v in window_xy)
    width, height = (_exact_int(v, "image dimension") for v in image_wh)
    if not all(isfinite(v) for v in (x1, y1, x2, y2, margin)):
        raise ValueError("non-finite tile coordinate or margin")
    if width <= 0 or height <= 0 or tile <= 0 or margin < 0:
        raise ValueError("image dimensions/tile must be positive and margin non-negative")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"reversed or zero-area tile box: {(x1, y1, x2, y2)}")

    internal = (x0 > 0, y0 > 0, x0 + tile < width, y0 + tile < height)
    touches = (x1 < margin, y1 < margin, x2 > tile - margin, y2 > tile - margin)
    return tuple(not (is_internal and touches_edge)
                 for is_internal, touches_edge in zip(internal, touches))  # type: ignore[return-value]


def r10_raw_row_visibility(
    row: Sequence[float], image_wh: Sequence[int], tile: int = 768,
    overlap: float = 0.2, margin: float = 2.0,
) -> tuple[bool, bool, bool, bool]:
    """Decode R10 raw row [tile_id,label,score,tx1,ty1,tx2,ty2,ox1,oy1,ox2,oy2,...]."""
    if len(row) != 13:
        raise ValueError(f"unexpected R10 raw row width: {len(row)} (expected 13)")
    width, height = (_exact_int(v, "image dimension") for v in image_wh)
    windows = r10_windows(width, height, tile, overlap)
    tile_id = _exact_int(row[0], "tile_id")
    _exact_int(row[1], "category")
    if not windows or tile_id < 0 or tile_id >= len(windows):
        raise ValueError(f"raw tile id {tile_id} is invalid for image {image_wh}")
    return r10_edge_visibility(row[3:7], windows[tile_id], image_wh, tile, margin)


def clip_r10_original_box(xyxy: Sequence[float], image_wh: Sequence[int]) -> ClippedR10Box:
    """Apply the explicit clipping used by historical R10 B0 and expose it for audit.

    Callers must count ``clipped_sides`` and dropped zero-area rows. This helper
    does not run implicitly inside ``r10_member_from_raw_row`` or the fusion core.
    """
    if len(xyxy) != 4 or len(image_wh) != 2:
        raise ValueError("expected original xyxy and image (width, height)")
    x1, y1, x2, y2 = map(float, xyxy)
    width, height = (_exact_int(v, "image dimension") for v in image_wh)
    if not all(isfinite(v) for v in (x1, y1, x2, y2)) or width <= 0 or height <= 0:
        raise ValueError("non-finite box or invalid image dimensions")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"reversed or zero-area raw box: {(x1, y1, x2, y2)}")
    clipped = (min(width, max(0.0, x1)), min(height, max(0.0, y1)),
               min(width, max(0.0, x2)), min(height, max(0.0, y2)))
    sides = tuple(name for name, old, new in zip(EDGE_NAMES, (x1, y1, x2, y2), clipped) if old != new)
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return ClippedR10Box(None, sides)
    return ClippedR10Box(clipped, sides)


def r10_member_from_raw_row(
    row: Sequence[float], image_wh: Sequence[int], source_id: str,
    source_weight: float = 1.0, tile: int = 768, overlap: float = 0.2,
    margin: float = 2.0, clipped_xyxy: Sequence[float] | None = None,
) -> EdgeMember:
    """Create one cut-view member; clipping is opt-in and must be separately audited."""
    if len(row) != 13:
        raise ValueError(f"unexpected R10 raw row width: {len(row)} (expected 13)")
    return EdgeMember(
        source_id=source_id,
        category=_exact_int(row[1], "category"),
        score=float(row[2]),
        source_weight=float(source_weight),
        xyxy=tuple(map(float, row[7:11] if clipped_xyxy is None else clipped_xyxy)),
        visible=r10_raw_row_visibility(row, image_wh, tile, overlap, margin),
        whole_image_anchor=False,
    )


def _validate_cluster(cluster: FrozenCluster, image_wh: Sequence[int]) -> tuple[int, int]:
    if len(image_wh) != 2:
        raise ValueError("image_wh must be (width, height)")
    width, height = (_exact_int(v, "image dimension") for v in image_wh)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if not isfinite(cluster.confidence) or not 0 <= cluster.confidence <= 1:
        raise ValueError(f"invalid frozen cluster confidence: {cluster.confidence}")
    if len(cluster.baseline_xyxy) != 4 or not all(isfinite(v) for v in cluster.baseline_xyxy):
        raise ValueError("invalid frozen B0 coordinate")
    bx1, by1, bx2, by2 = cluster.baseline_xyxy
    if bx1 < 0 or by1 < 0 or bx2 > width or by2 > height:
        raise ValueError(f"frozen B0 box outside image bounds: {cluster.baseline_xyxy}")
    if bx2 <= bx1 or by2 <= by1:
        raise ValueError(f"reversed or zero-area frozen B0 box: {cluster.baseline_xyxy}")
    if not cluster.members:
        raise ValueError("frozen cluster cannot be empty")
    for index, member in enumerate(cluster.members):
        prefix = f"member[{index}] {member.source_id}"
        if member.category != cluster.category:
            raise ValueError(f"class mismatch inside frozen WBF cluster: {prefix}")
        if len(member.xyxy) != 4 or len(member.visible) != 4:
            raise ValueError(f"invalid box/visibility arity: {prefix}")
        if not all(isfinite(v) for v in member.xyxy):
            raise ValueError(f"non-finite box coordinate: {prefix}")
        if not isfinite(member.score) or not 0.001 < member.score <= 1:
            raise ValueError(f"invalid or below-cutoff score: {prefix} score={member.score}")
        if not isfinite(member.source_weight) or member.source_weight <= 0:
            raise ValueError(f"invalid source weight: {prefix} weight={member.source_weight}")
        x1, y1, x2, y2 = member.xyxy
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            raise ValueError(f"out-of-image box (no silent clipping): {prefix} box={member.xyxy} size={image_wh}")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"reversed or zero-area original box: {prefix} box={member.xyxy}")
        if any(type(value) is not bool for value in member.visible):
            raise ValueError(f"visibility flags must be booleans: {prefix}")
        if member.whole_image_anchor and not all(member.visible):
            raise ValueError(f"whole-image anchor must expose all four edges: {prefix}")
    return width, height


def fuse_frozen_cluster(cluster: FrozenCluster, image_wh: Sequence[int]) -> EdgeFusionResult:
    """Recompute four coordinates while preserving frozen B0 members and score.

    Each edge uses all visible members with the existing WBF coordinate weight
    ``score * source_weight``. A whole-image member participates as a visible
    observation; if no tile member sees an edge, the matching whole-image
    member supplies that edge. Without an anchor, any unrecoverable edge drops
    the cluster. No cross-cluster edge association or GT access occurs here.
    """
    _validate_cluster(cluster, image_wh)
    values: list[float] = []
    counts: list[int] = []
    recomputed: list[str] = []
    fallback: list[str] = []
    missing: list[str] = []

    for edge_index, edge_name in enumerate(EDGE_NAMES):
        if all(member.visible[edge_index] for member in cluster.members):
            # Preserve the exact B0 float32 accumulator result on untouched sides.
            values.append(cluster.baseline_xyxy[edge_index])
            counts.append(len(cluster.members))
            continue

        recomputed.append(edge_name)
        visible_tiles = [m for m in cluster.members
                         if not m.whole_image_anchor and m.visible[edge_index]]
        if visible_tiles:
            contributors = [m for m in cluster.members if m.visible[edge_index]]
        else:
            anchors = [m for m in cluster.members if m.whole_image_anchor]
            if anchors:
                contributors = anchors
                fallback.append(edge_name)
            else:
                contributors = []
                missing.append(edge_name)

        counts.append(len(contributors))
        if not contributors:
            values.append(float("nan"))
            continue
        total_weight = sum(member.score * member.source_weight for member in contributors)
        if not isfinite(total_weight) or total_weight <= 0:
            raise ValueError(f"invalid edge weight sum for {edge_name}")
        coordinate = sum(member.xyxy[edge_index] * member.score * member.source_weight
                         for member in contributors) / total_weight
        if not isfinite(coordinate):
            raise ValueError(f"non-finite fused {edge_name} coordinate")
        values.append(coordinate)

    if missing:
        return EdgeFusionResult(cluster.category, cluster.confidence, None, len(cluster.members),
                                tuple(counts), tuple(recomputed), tuple(fallback),
                                "unrecoverable_edges:" + ",".join(missing))

    x1, y1, x2, y2 = values
    width, height = (_exact_int(v, "image dimension") for v in image_wh)
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError(f"fused box outside image bounds: {(x1, y1, x2, y2)} size={image_wh}")
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"edge fusion reversed or collapsed box: {(x1, y1, x2, y2)}")
    return EdgeFusionResult(cluster.category, cluster.confidence, (x1, y1, x2, y2),
                            len(cluster.members), tuple(counts), tuple(recomputed), tuple(fallback), None)
