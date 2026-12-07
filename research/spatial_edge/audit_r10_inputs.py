"""Read-only SHA and schema audit for the directly transferred R10 inputs."""

import gzip
import hashlib
import json
import sys
from pathlib import Path


EXPECTED_RAW_SHA = "399e1da09c1004da3d4e3db0287d86884ad3bf804b4536ceb18f121fa43e7c78"
EXPECTED_HOLDOUT_SHA = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
EXPECTED_IMAGE_LIST_SHA = "9355235334b4d26576fb35fa359e6d9db89136eebce4529e10d1a76cce4ed693"
EXPECTED_FIELDS = [
    "tile_id", "label", "score", "tx1", "ty1", "tx2", "ty2",
    "ox1", "oy1", "ox2", "oy2", "internal_touch", "border_touch",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_gzip_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main(root: Path) -> dict:
    transfer = json.loads((root / "transfer-receipt.json").read_text(encoding="utf-8"))
    transfers = []
    for item in transfer["files"]:
        destination = Path(item["destination"])
        try:
            relative_destination = destination.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"transfer destination is outside input root: {destination}") from exc
        path = root / relative_destination
        actual_sha = sha256(path)
        actual_bytes = path.stat().st_size
        matches = actual_sha == item["sha256"] and actual_bytes == item["bytes"]
        if not matches:
            raise ValueError(f"transfer receipt mismatch: {path.name}")
        transfers.append({"file": path.name, "bytes": actual_bytes, "sha256": actual_sha,
                          "matches_transfer_receipt": matches})

    raw_path = root / "route2-r10-a1-tile768.raw.json.gz"
    raw_sha = sha256(raw_path)
    if raw_sha != EXPECTED_RAW_SHA:
        raise ValueError(f"R10 raw SHA differs: {raw_sha}")
    raw = read_gzip_json(raw_path)
    if raw.get("tile") != 768 or raw.get("overlap") != 0.2 or raw.get("fields") != EXPECTED_FIELDS:
        raise ValueError("raw tile contract differs")
    images = raw.get("images")
    if not isinstance(images, dict) or len(images) != 600:
        raise ValueError("expected 600 raw image records")

    fallback_stems = []
    tiled_stems = []
    rows_per_tiled_image = []
    tile_ids = set()
    row_widths = set()
    reversed_or_zero_area = 0
    outside_original_image = 0
    internal_touch_count = 0
    border_touch_count = 0
    for stem, record in images.items():
        if record.get("fallback"):
            fallback_stems.append(stem)
            if record.get("rows"):
                raise ValueError(f"fallback image has tile rows: {stem}")
            continue
        tiled_stems.append(stem)
        width, height = record["size"]
        rows = record.get("rows", [])
        rows_per_tiled_image.append(len(rows))
        for row in rows:
            row_widths.add(len(row))
            if len(row) != 13:
                raise ValueError(f"unexpected raw row width for {stem}: {len(row)}")
            if isinstance(row[0], bool) or int(row[0]) != row[0]:
                raise ValueError(f"non-integer tile ID for {stem}: {row[0]!r}")
            tile_ids.add(int(row[0]))
            x1, y1, x2, y2 = map(float, row[7:11])
            reversed_or_zero_area += int(x2 <= x1 or y2 <= y1)
            outside_original_image += int(x1 < 0 or y1 < 0 or x2 > width or y2 > height)
            internal_touch_count += int(bool(row[11]))
            border_touch_count += int(bool(row[12]))

    total_rows = sum(rows_per_tiled_image)
    if len(tiled_stems) != 551 or len(fallback_stems) != 49 or total_rows != 991800:
        raise ValueError(f"unexpected tile coverage: tiled={len(tiled_stems)} fallback={len(fallback_stems)} rows={total_rows}")

    caches = {}
    for stem in ("route2-dfine-l8_s0-last", "route2-r10-a0-whole768", "route2-r10-a1-tile768"):
        sidecar_path = root / f"{stem}.json"
        candidate_path = root / f"{stem}.json.gz"
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        candidate_sha = sha256(candidate_path)
        if sidecar.get("status") != "complete" or sidecar.get("candidate_sha256") != candidate_sha:
            raise ValueError(f"candidate/sidecar contract differs: {stem}")
        if sidecar.get("holdout_sha256") != EXPECTED_HOLDOUT_SHA or sidecar.get("image_list_sha256") != EXPECTED_IMAGE_LIST_SHA:
            raise ValueError(f"candidate split identity differs: {stem}")
        cache = read_gzip_json(candidate_path)
        if set(cache) != set(images):
            raise ValueError(f"candidate image stems differ from raw: {stem}")
        counts = [len(rows) for rows in cache.values()]
        caches[stem] = {
            "sha256": candidate_sha,
            "image_count": len(cache),
            "candidate_rows": sum(counts),
            "min_rows_per_image": min(counts),
            "max_rows_per_image": max(counts),
            "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
            "holdout_sha256": sidecar.get("holdout_sha256"),
            "image_list_sha256": sidecar.get("image_list_sha256"),
        }

    raw_meta = {
        "path": raw_path.as_posix(),
        "sha256": raw_sha,
        "bytes": raw_path.stat().st_size,
        "tile": raw["tile"],
        "overlap": raw["overlap"],
        "images": len(images),
        "tiled_images": len(tiled_stems),
        "fallback_images": len(fallback_stems),
        "rows": total_rows,
        "rows_per_tiled_image": sorted(set(rows_per_tiled_image)),
        "row_widths": sorted(row_widths),
        "tile_ids": sorted(tile_ids),
        "reversed_or_zero_area_raw_rows": reversed_or_zero_area,
        "out_of_original_image_raw_rows_before_b0_clip": outside_original_image,
        "internal_touch_rows": internal_touch_count,
        "original_border_touch_rows": border_touch_count,
        "holdout_sha256": EXPECTED_HOLDOUT_SHA,
        "image_list_sha256": EXPECTED_IMAGE_LIST_SHA,
    }
    result = {
        "status": "verified",
        "transfer": {"exit_code": transfer["exit_code"], "ended_at": transfer["ended_at"],
                      "route": transfer["transport"], "files": transfers},
        "raw": raw_meta,
        "candidate_caches": caches,
        "scene_file_present": (root / "historical-scene.json").is_file(),
        "h600_manifest_present": (root / "source-h600-manifest.txt").is_file(),
    }
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} INPUTS_DIR")
    output = main(Path(sys.argv[1]))
    print(json.dumps(output, indent=2, ensure_ascii=False))
