"""Build and validate the scene-group inputs for the R4-A screening experiment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PureWindowsPath
from random import Random
from zipfile import ZipFile

import numpy as np

from e05_competition_eval import CLASSES, read_labels, write_json
from train_bt import read_lines, verify_split


SPLIT_DIR = Path(".e02-split")
ROLES = ("fit", "select", "quality", "evaluate")
SEED = 20261124
ROLE_FRACTIONS = (0.62, 0.08, 0.15, 0.15)


def stem_list(path):
    return [PureWindowsPath(line).stem.casefold() for line in read_lines(path)]


def official_lists():
    verify_split(SPLIT_DIR)
    names = ("multimodal_train_70.txt", "multimodal_val_30.txt")
    return [{PureWindowsPath(line).stem.casefold(): line for line in read_lines(SPLIT_DIR / name)} for name in names]


def validate_split(split, train, historical, *, require_review=True):
    groups, roles = split["scene_groups"], split["roles"]
    if require_review and split["reviewed"] is not True:
        raise ValueError("Scene assignments need human review before fold collection or evaluation")
    if set(groups) != set(train) | set(historical) or any(not group for group in groups.values()):
        raise ValueError("Scene assignments must cover the original training and historical manifests")
    if set(roles) != set(ROLES):
        raise ValueError("Expected fit, select, quality and evaluate roles")
    claimed = {groups[stem]: "historical" for stem in historical}
    used = set()
    for role, stems in roles.items():
        if not stems or len(set(stems)) != len(stems) or set(stems) - set(train):
            raise ValueError(f"{role} must contain distinct images from the original training side")
        if used.intersection(stems):
            raise ValueError(f"{role} repeats images from another role")
        used.update(stems)
        for stem in stems:
            if claimed.setdefault(groups[stem], role) != role:
                raise ValueError(f"Scene {groups[stem]} crosses roles at {stem}")
    return roles


def load_split(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    train, historical = official_lists()
    validate_split(record, train, historical)
    return record, train


def draft_scene_groups(archive, train, historical):
    """Flag filename, exact file and visual links for review, using no labels here."""
    import cv2

    images = {Path(f.filename).stem.casefold(): f for f in archive.infolist()
              if not f.is_dir() and Path(f.filename).parent.as_posix() == "visible"}
    stems = sorted(set(train) | set(historical))
    if images.keys() != set(stems):
        raise ValueError("Train archive image stems differ from the official snapshots")
    parents = {stem: stem for stem in stems}

    def root(stem):
        while parents[stem] != stem:
            stem = parents[stem]
        return stem

    def connect(left, right):
        a, b = sorted((root(left), root(right)))
        parents[b] = a

    prefixes, exact_files = {}, {}
    thumbnails, phashes, dhashes = [], [], []
    for stem in stems:
        prefix, _, frame = stem.rpartition("_")
        if prefix and frame.isdigit():
            connect(stem, prefixes.setdefault(prefix, stem))
        image = images[stem]
        raw = archive.read(image)
        exact = exact_files.setdefault((image.file_size, image.CRC), image)
        if exact != image and archive.read(exact) == raw:
            connect(stem, Path(exact.filename).stem.casefold())
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        thumbnail = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        low = cv2.dct(thumbnail)[:8, :8].ravel()[1:]
        thumbnails.append(thumbnail)
        phashes.append(low > np.median(low))
        dhashes.append(thumbnail[:, 1:] > thumbnail[:, :-1])

    thumbnails, phashes, dhashes = map(np.asarray, (thumbnails, phashes, dhashes))
    edges = []
    for i, stem in enumerate(stems):
        near = np.flatnonzero(np.count_nonzero(phashes[i + 1:] != phashes[i], axis=1) <= 6) + i + 1
        near = near[np.mean(dhashes[near] != dhashes[i], axis=(1, 2)) <= .16]
        near = near[np.mean(abs(thumbnails[near] - thumbnails[i]), axis=(1, 2)) <= 14]
        for j in near:
            connect(stem, stems[j])
            edges.append([stem, stems[j]])
    return {stem: root(stem) for stem in stems}, edges


def assign_roles(groups, train, historical, classes):
    historical_groups = {groups[stem] for stem in historical}
    grouped = defaultdict(list)
    for stem in sorted(train):
        if groups[stem] not in historical_groups:
            grouped[groups[stem]].append(stem)
    total = sum(map(len, grouped.values()))
    target = dict(zip(ROLES, (total * fraction for fraction in ROLE_FRACTIONS)))
    order = list(grouped.values())
    Random(SEED).shuffle(order)
    roles = {role: [] for role in ROLES}
    group_classes = {stems[0]: set().union(*(classes[stem] for stem in stems)) for stems in order}
    class_groups = Counter(category for labels in group_classes.values() for category in labels)
    assigned, class_counts = set(), {role: Counter() for role in ROLES}

    def assign(role, stems):
        roles[role].extend(stems)
        assigned.add(stems[0])
        class_counts[role].update(group_classes[stems[0]])

    # Use training-side class IDs only to seed whole groups before any predictions exist.
    for category in sorted(class_groups, key=lambda c: (class_groups[c], c)):
        for role in ("evaluate", "quality", "select", "fit"):
            minimum = 2 if class_groups[category] >= 6 and role in ("evaluate", "quality") else 1
            while class_counts[role][category] < minimum:
                eligible = [stems for stems in order if stems[0] not in assigned and category in group_classes[stems[0]]]
                if not eligible:
                    break
                assign(role, min(eligible, key=len))

    for stems in sorted(order, key=len, reverse=True):
        if stems[0] not in assigned:
            role = max(ROLES, key=lambda key: (target[key] - len(roles[key])) / target[key])
            assign(role, stems)
    return {key: sorted(value) for key, value in roles.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draft = commands.add_parser("draft", help="Create a provisional scene split from the official archive")
    draft.add_argument("--train-zip", type=Path, required=True)
    draft.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Export detector manifests from a reviewed split")
    prepare.add_argument("--split", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "draft":
        from zipfile import Path as ZipPath

        train, historical = official_lists()
        with ZipFile(args.train_zip) as archive:
            groups, edges = draft_scene_groups(archive, train, historical)
            source = ZipPath(archive)
            classes = {stem: {box.category for box in read_labels(source / "labels" / f"{stem}.txt")[0]} for stem in train}
            roles = assign_roles(groups, train, historical, classes)
            counts = {role: Counter(CLASSES[c] for stem in stems for c in classes[stem])
                      for role, stems in roles.items()}
        record = {"reviewed": False, "scene_groups": groups, "roles": roles, "visual_links": edges,
                  "class_image_counts_at_draft": counts}
        validate_split(record, train, historical, require_review=False)
        args.output.mkdir()
        write_json(args.output / "scene_split.draft.json", record)
        print(json.dumps({"role_images": {k: len(v) for k, v in roles.items()},
                          "excluded_train_images": len(train) - sum(map(len, roles.values())),
                          "visual_links": len(edges), "class_image_counts": counts}, indent=2))
        return
    record, train = load_split(args.split)
    args.output.mkdir()
    for role in ("fit", "select"):
        (args.output / f"{role}.txt").write_text(
            "".join(f"{train[stem]}\n" for stem in record["roles"][role]), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
