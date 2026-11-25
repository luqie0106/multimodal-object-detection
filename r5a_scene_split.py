"""Create a deterministic, group-isolated R5-A split from reviewed Train2000 evidence."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
from random import Random
from zipfile import ZipFile

from e05_competition_eval import CLASSES
from train_bt import read_lines, verify_split


SPLIT_DIR = Path(".e02-split")
REVIEWED_SCENES = Path("runs/val/mmd-r4a-scene-reviewed.json")
SEED = 20261124
TARGETS = {"fit": 1500, "select": 200, "evaluate": 300}


def official_images():
    """Return all 2000 official Train2000 visible paths, preserving source order."""
    verify_split(SPLIT_DIR)
    names = ("multimodal_train_70.txt", "multimodal_val_30.txt")
    lines = [line for name in names for line in read_lines(SPLIT_DIR / name)]
    by_stem = {}
    for line in lines:
        stem = PureWindowsPath(line).stem.casefold()
        if stem in by_stem:
            raise ValueError(f"Duplicate Train2000 stem in official manifests: {stem}")
        by_stem[stem] = line
    if len(by_stem) != 2000:
        raise ValueError(f"Expected 2000 official Train2000 images, found {len(by_stem)}")
    return by_stem


def read_scene_evidence(path, stems):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if record.get("reviewed") is not True:
        raise ValueError("R5-A requires the reviewed R4-A scene grouping")
    groups = record["scene_groups"]
    if set(groups) != set(stems):
        missing = sorted(set(stems) - set(groups))
        extra = sorted(set(groups) - set(stems))
        raise ValueError(f"Reviewed scene groups do not cover Train2000: missing={len(missing)}, extra={len(extra)}")
    return record, groups


def read_class_ids(labels_root, stems):
    class_ids = {}
    box_rows = {}
    for stem in stems:
        path = labels_root / f"{stem}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Train2000 label: {path}")
        boxes = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Expected YOLO label with five fields at {path}:{line_number}")
            category = int(fields[0])
            if category < 0 or category >= len(CLASSES):
                raise ValueError(f"Class ID outside official 12-class range at {path}:{line_number}")
            xywh = tuple(map(float, fields[1:]))
            if not all(0 <= value <= 1.01 for value in xywh) or xywh[2] <= 0 or xywh[3] <= 0:
                raise ValueError(f"Invalid normalized box at {path}:{line_number}")
            boxes.append((category, xywh))
        box_rows[stem] = boxes
        class_ids[stem] = {category for category, _ in boxes}
    return class_ids, box_rows


def read_archive_labels(archive, stems):
    class_ids, box_rows = {}, {}
    names = set(archive.namelist())
    for stem in stems:
        path = f"labels/{stem}.txt"
        if path not in names:
            raise FileNotFoundError(f"Missing Train2000 label in archive: {path}")
        boxes = []
        for line_number, line in enumerate(archive.read(path).decode("utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Expected YOLO label with five fields at {path}:{line_number}")
            category = int(fields[0])
            if category < 0 or category >= len(CLASSES):
                raise ValueError(f"Class ID outside official 12-class range at {path}:{line_number}")
            xywh = tuple(map(float, fields[1:]))
            if not all(0 <= value <= 1.01 for value in xywh) or xywh[2] <= 0 or xywh[3] <= 0:
                raise ValueError(f"Invalid normalized box at {path}:{line_number}")
            boxes.append((category, xywh))
        box_rows[stem] = boxes
        class_ids[stem] = {category for category, _ in boxes}
    return class_ids, box_rows


def _candidate_score(group_stems, role_stems, present_classes, role_box_counts, group_classes,
                    group_box_counts, total_box_counts, target):
    before = (len(role_stems) - target) / target
    after = (len(role_stems) + len(group_stems) - target) / target
    size_cost = after * after - before * before
    group = group_classes[group_stems[0]]
    missing = len(group - present_classes)
    class_cost = 0
    if total_box_counts is not None:
        for category, total in total_box_counts.items():
            expected = total * target / 2000
            current = role_box_counts[category]
            addition = group_box_counts[group_stems[0]][category]
            scale = max(expected, 1)
            class_cost += (((current + addition - expected) / scale) ** 2
                           - ((current - expected) / scale) ** 2)
        class_cost /= len(total_box_counts)
    return size_cost + 0.5 * class_cost - 0.02 * missing


def assign_groups(groups, class_ids=None, boxes=None):
    """Assign every scene component once, balancing target sizes and available classes."""
    grouped = defaultdict(list)
    for stem, group in groups.items():
        grouped[group].append(stem)
    components = [sorted(stems) for stems in grouped.values()]
    Random(SEED).shuffle(components)
    components.sort(key=len, reverse=True)
    roles = {role: [] for role in TARGETS}
    role_classes = {role: set() for role in TARGETS}
    role_box_counts = {role: Counter() for role in TARGETS}
    group_classes = {
        stems[0]: set().union(*(class_ids[stem] for stem in stems)) if class_ids is not None else set()
        for stems in components
    }
    group_box_counts = {
        stems[0]: Counter(category for stem in stems for category, _ in boxes[stem])
        for stems in components
    } if boxes is not None else {stems[0]: Counter() for stems in components}
    total_box_counts = Counter(category for counts in group_box_counts.values() for category, count in counts.items()
                               for _ in range(count)) if boxes is not None else None

    for stems in components:
        if len(stems) > min(TARGETS["select"], TARGETS["evaluate"]) * 0.25:
            role = "fit"
        else:
            role = min(
                TARGETS,
                key=lambda name: (
                    _candidate_score(stems, roles[name], role_classes[name], role_box_counts[name],
                                     group_classes, group_box_counts, total_box_counts, TARGETS[name]),
                    len(roles[name]) / TARGETS[name], name),
            )
        roles[role].extend(stems)
        if class_ids is not None:
            role_classes[role].update(group_classes[stems[0]])
        role_box_counts[role].update(group_box_counts[stems[0]])
    return {role: sorted(stems) for role, stems in roles.items()}


def audit_exact_duplicates(visible_root, stems):
    if visible_root is None:
        return None
    digest_stems = defaultdict(list)
    for stem in stems:
        path = visible_root / f"{stem}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing Train2000 visible image: {path}")
        digest_stems[sha256(path.read_bytes()).hexdigest()].append(stem)
    return sum(len(members) * (len(members) - 1) // 2 for members in digest_stems.values())


def audit_archive(archive, stems):
    """Check archive modality coverage and exact visible duplicates without extraction."""
    info = {item.filename: item for item in archive.infolist() if not item.is_dir()}
    modalities = ("visible", "infrared", "depth", "labels")
    files = {
        modality: {Path(name).stem.casefold() for name in info if name.startswith(f"{modality}/")}
        for modality in modalities
    }
    expected = set(stems)
    mismatch = {modality: {"missing": sorted(expected - files[modality]),
                           "extra": sorted(files[modality] - expected)}
                for modality in modalities if files[modality] != expected}
    zero_length = [name for name, item in info.items()
                   if any(name.startswith(f"{modality}/") for modality in modalities) and item.file_size == 0]
    candidates = defaultdict(list)
    for stem in stems:
        image_name = next((name for name in (f"visible/{stem}.jpg", f"visible/{stem}.png") if name in info), None)
        if image_name is None:
            raise FileNotFoundError(f"Missing Train2000 visible image in archive: {stem}")
        image_info = info[image_name]
        candidates[(image_info.file_size, image_info.CRC)].append((stem, image_name))
    exact_pairs = []
    for candidate_group in candidates.values():
        if len(candidate_group) < 2:
            continue
        for index, (left_stem, left_name) in enumerate(candidate_group):
            left_bytes = archive.read(left_name)
            for right_stem, right_name in candidate_group[index + 1:]:
                if left_bytes == archive.read(right_name):
                    exact_pairs.append((left_stem, right_stem))
    if mismatch:
        raise ValueError(f"Train2000 modality filename mismatch: {mismatch}")
    if zero_length:
        raise ValueError(f"Zero-length Train2000 files: {zero_length[:10]}")

    dimensions = {modality: {} for modality in modalities[:3]}
    for modality in modalities[:3]:
        for stem in stems:
            name = next((candidate for candidate in (f"{modality}/{stem}.jpg", f"{modality}/{stem}.png")
                         if candidate in info), None)
            if name is None:
                raise FileNotFoundError(f"Missing {modality} image in archive: {stem}")
            dimensions[modality][stem] = image_shape(archive, name)
    mismatched_dimensions = [stem for stem in stems
                             if len({dimensions[modality][stem][:2] for modality in modalities[:3]}) != 1]
    if mismatched_dimensions:
        raise ValueError(f"Train2000 modality dimensions differ: {mismatched_dimensions[:10]}")
    channel_counts = {modality: dict(Counter(shape[2] for shape in values.values()))
                      for modality, values in dimensions.items()}
    return exact_pairs, {"modalities_checked": list(modalities), "stem_mismatch_count": 0,
                         "zero_length_files": 0, "exact_duplicate_pairs": len(exact_pairs),
                         "spatial_dimensions_match_all_triplets": True,
                         "jpeg_component_count_histograms": channel_counts}


def image_shape(archive, name):
    """Read JPEG/PNG dimensions and stored component count without extracting images."""
    with archive.open(name) as image:
        header = image.read(26)
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            if header[12:16] != b"IHDR":
                raise ValueError(f"PNG IHDR unavailable: {name}")
            color_type = header[25]
            components = {0: 1, 2: 3, 3: 3, 4: 2, 6: 4}.get(color_type)
            if components is None:
                raise ValueError(f"Unsupported PNG color type {color_type}: {name}")
            width = int.from_bytes(header[16:20], "big")
            height = int.from_bytes(header[20:24], "big")
            return width, height, components
        if header[:2] != b"\xff\xd8":
            raise ValueError(f"Expected JPEG or PNG data: {name}")
        image.seek(2)
        start_of_frame = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while True:
            byte = image.read(1)
            if not byte:
                break
            if byte != b"\xff":
                continue
            marker = image.read(1)
            while marker == b"\xff":
                marker = image.read(1)
            if not marker or marker == b"\x00":
                continue
            code = marker[0]
            if code in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
                continue
            length_bytes = image.read(2)
            if len(length_bytes) != 2:
                break
            length = int.from_bytes(length_bytes, "big")
            segment = image.read(length - 2)
            if len(segment) != length - 2:
                break
            if code in start_of_frame:
                if len(segment) < 6:
                    break
                height = int.from_bytes(segment[1:3], "big")
                width = int.from_bytes(segment[3:5], "big")
                return width, height, segment[5]
    raise ValueError(f"JPEG frame dimensions unavailable: {name}")


def merge_duplicate_groups(groups, pairs):
    parent = {group: group for group in groups.values()}

    def root(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for left, right in pairs:
        first, second = sorted((root(groups[left]), root(groups[right])))
        parent[second] = first
    return {stem: root(group) for stem, group in groups.items()}


def summarize(groups, splits, class_ids=None, boxes=None, scene_record=None, exact_duplicate_pairs=None):
    component_sizes = Counter(groups.values())
    status_counts = Counter()
    review = (scene_record or {}).get("scene_review", {})
    retained = review.get("retained_group_status", {})
    for group_id in set(groups.values()):
        status = retained.get(group_id)
        status_counts[status or "no_explicit_status"] += 1

    result = {
        "role_images": {role: len(stems) for role, stems in splits.items()},
        "role_groups": {role: len({groups[stem] for stem in stems}) for role, stems in splits.items()},
        "role_largest_group_images": {
            role: max(Counter(groups[stem] for stem in stems).values()) for role, stems in splits.items()
        },
        "group_count": len(component_sizes),
        "largest_group_images": max(component_sizes.values()),
        "group_size_histogram": {str(size): count for size, count in sorted(Counter(component_sizes.values()).items())},
        "reviewed_group_status_counts": dict(sorted(status_counts.items())),
        "scene_id_evidence": "No authoritative acquisition scene IDs were available in R4-A review.",
    }
    if class_ids is not None and boxes is not None:
        result["roles"] = {}
        for role, stems in splits.items():
            category_images = Counter(category for stem in stems for category in class_ids[stem])
            category_boxes = Counter(category for stem in stems for category, _ in boxes[stem])
            size_buckets = Counter()
            for stem in stems:
                for _, (_, _, width, height) in boxes[stem]:
                    area = width * height
                    size_buckets["small_area_le_0.01"] += area <= 0.01
                    size_buckets["medium_area_0.01_to_0.1"] += 0.01 < area <= 0.1
                    size_buckets["large_area_gt_0.1"] += area > 0.1
            result["roles"][role] = {
                "images": len(stems),
                "boxes": sum(category_boxes.values()),
                "class_image_counts": {CLASSES[i]: category_images[i] for i in range(len(CLASSES))},
                "class_box_counts": {CLASSES[i]: category_boxes[i] for i in range(len(CLASSES))},
                "box_area_counts": dict(size_buckets),
                "unsupported_classes": [CLASSES[i] for i in range(len(CLASSES)) if not category_boxes[i]],
            }
    visual_pairs = review.get("visual_pairs_grouped")
    result["duplicate_and_near_duplicate_evidence"] = {
        "reviewed_visual_pairs_grouped": visual_pairs,
        "geometry_candidate_pairs": len(review.get("geometry_links", [])),
        "supplemental_alias_links": len(review.get("additional_supplemental_links", [])),
        "exact_duplicate_pair_count": exact_duplicate_pairs,
        "exact_duplicates_scanned": exact_duplicate_pairs is not None,
        "note": "Visual and geometric candidate links were conservatively retained in the reviewed groups. Exact file hashes are scanned when --visible-root is supplied.",
    }
    return result


def build_manifest(images, reviewed_record, groups, splits, scene_split_path=REVIEWED_SCENES,
                   class_ids=None, boxes=None, exact_duplicate_pairs=None, archive_audit=None):
    stem_to_path = images
    group_for_stem = groups
    reverse = defaultdict(set)
    for stem, group in groups.items():
        reverse[group].add(stem)
    for role, stems in splits.items():
        if len(set(stems)) != len(stems):
            raise ValueError(f"Duplicate stem in {role}")
    membership = {}
    for role, stems in splits.items():
        for stem in stems:
            if stem not in stem_to_path:
                raise ValueError(f"Split contains non-Train2000 image: {stem}")
            prior = membership.setdefault(group_for_stem[stem], role)
            if prior != role:
                raise ValueError(f"Scene group crosses roles: {group_for_stem[stem]}")
    if set(membership) != set(reverse):
        raise ValueError("Role assignment omitted one or more scene groups")

    review = reviewed_record.get("scene_review", {})
    link_pairs = [pair[:2] for pair in review.get("geometry_links", [])]
    link_pairs.extend(review.get("additional_supplemental_links", []))
    if any(groups[left] != groups[right] for left, right in link_pairs):
        raise ValueError("A reviewed visual or supplemental link crosses scene groups")

    stats = summarize(groups, splits, class_ids, boxes, reviewed_record, exact_duplicate_pairs)
    stats["cross_role_reviewed_link_pairs"] = 0
    if archive_audit is not None:
        stats["archive_integrity"] = archive_audit
    blockers = []
    counts = stats["role_images"]
    if not 1400 <= counts["fit"] <= 1600:
        blockers.append(f"Fit has {counts['fit']} images, outside the required 1400–1600 range")
    if not 200 <= counts["evaluate"] <= 350:
        blockers.append(f"E has {counts['evaluate']} images, outside the required 200–350 range")
    if class_ids is None:
        blockers.append("Train2000 labels were unavailable, so class support and label-integrity statistics are unverified")
    else:
        for role in ("fit", "select", "evaluate"):
            missing = stats["roles"][role]["unsupported_classes"]
            if missing:
                blockers.append(f"{role} lacks ground-truth support for: {', '.join(missing)}")
    # Group boundaries are verified against the reviewed map. R4-A itself records weak
    # visual links, singletons without scene IDs and no authoritative scene identifiers.
    status = "healthy" if not blockers else "blocked"
    manifest = {
        "schema_version": 1,
        "status": status,
        "seed": SEED,
        "targets": TARGETS,
        "splits": {role: [stem_to_path[stem] for stem in stems] for role, stems in splits.items()},
        "groups": dict(sorted(groups.items())),
        "stats": stats,
        "blockers": blockers,
        "evidence": {
            "scene_group_source": str(scene_split_path),
            "scene_group_source_sha256": sha256(scene_split_path.read_bytes()).hexdigest(),
            "official_manifest_sha256": {
                name: sha256((SPLIT_DIR / name).read_bytes()).hexdigest()
                for name in ("multimodal_train_70.txt", "multimodal_val_30.txt")
            },
            "scene_review_method": reviewed_record["scene_review"]["method"],
            "scene_link_rule": reviewed_record["scene_review"]["scene_link_rule"],
            "uncertainty": "Visual/name-based conservative groups; no authoritative scene IDs. R4-A review notes possible over-grouping and missed links.",
            "model_scores_used": False,
            "test1000_used": False,
        },
    }
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-split", type=Path, default=REVIEWED_SCENES)
    parser.add_argument("--labels-root", type=Path)
    parser.add_argument("--visible-root", type=Path)
    parser.add_argument("--train-archive", type=Path,
                        help="Audit an existing Train2000 zip in place without extracting it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    images = official_images()
    reviewed_record, groups = read_scene_evidence(args.scene_split, images)
    if args.labels_root and args.train_archive:
        parser.error("Choose either --labels-root or --train-archive")
    archive_audit = None
    if args.train_archive:
        with ZipFile(args.train_archive) as archive:
            duplicate_pairs, archive_audit = audit_archive(archive, images)
            groups = merge_duplicate_groups(groups, duplicate_pairs)
            class_ids, boxes = read_archive_labels(archive, images)
        exact_duplicate_pairs = len(duplicate_pairs)
    elif args.labels_root:
        class_ids, boxes = read_class_ids(args.labels_root, images)
        exact_duplicate_pairs = audit_exact_duplicates(args.visible_root, images) if args.visible_root else None
    else:
        class_ids = boxes = None
        exact_duplicate_pairs = audit_exact_duplicates(args.visible_root, images) if args.visible_root else None
    splits = assign_groups(groups, class_ids, boxes)
    manifest = build_manifest(images, reviewed_record, groups, splits, args.scene_split,
                              class_ids, boxes, exact_duplicate_pairs, archive_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": manifest["status"],
                      "role_images": manifest["stats"]["role_images"],
                      "role_groups": manifest["stats"]["role_groups"],
                      "blockers": manifest["blockers"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
