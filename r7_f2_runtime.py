"""R7 F2 cache contract and guarded launch helpers.

This module deliberately does not alter the frozen R4-B runtime. The four new
views are identified by their own cache IDs; old F1 members must be supplied
with their original sidecars intact.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from r7_f2_recipe import registration
from e06_inference_eval import INFERENCE
from r4b_collect_candidates import Channel, FROZEN_CONFIG, HOLDOUT_HASH, PROTOCOL, WBF_IOU, digest, inputs, load_cached


def completed_checkpoint(checkpoint):
    """Admit only the completed 150-epoch R1-full last.pt recorded by its marker."""
    checkpoint = Path(checkpoint)
    if checkpoint.name != "last.pt" or checkpoint.parent.name != "weights":
        raise ValueError("F2 requires the completed R1-full weights/last.pt checkpoint")
    if not checkpoint.parent.parent.name.startswith("mmd-r7-r1-full-"):
        raise ValueError("Checkpoint is not from the registered R1-full run family")
    marker = checkpoint.parent.parent / "bt_complete.json"
    record = json.loads(marker.read_bytes())
    checkpoint_hash = digest(checkpoint)
    expected = {
        "planned_epochs": 150, "completed_epochs": 150, "train_images": 2000,
        "health_images": 600, "modality": "rgb", "checkpoint_sha256": checkpoint_hash,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"R1-full completion marker does not match the 150-epoch checkpoint: {marker}")
    if record.get("run") != checkpoint.parent.parent.name:
        raise ValueError("R1-full completion marker run name differs from checkpoint directory")
    return checkpoint_hash, digest(marker)


def new_channels(recipe):
    """Return the four R1-full views in registered order."""
    rows = recipe["variants"]["F2-add"]["members"]
    return [row for row in rows if row.get("source") == "r1_full"]


def candidate_id(row):
    return row.get("cache_id", row["channel"])


def verify_candidate(root, cache_id, expected):
    """Validate candidate bytes and sidecar identity before any fusion."""
    result = load_cached(root, {"grid": 0, **expected, "channel": cache_id}, load_rows=True)
    if result is None:
        raise FileNotFoundError(root / f"{cache_id}.json")
    return result


def f1_cache_requirements(recipe, root, variant="F2-add"):
    """Return legacy F1 cache IDs; sidecars are intentionally not rewritten."""
    rows = recipe["variants"][variant]["members"]
    required = [row["channel"] for row in rows if row.get("source") != "r1_full"]
    missing = [name for name in required if not (root / f"{name}.json").is_file()]
    if missing:
        raise FileNotFoundError("Missing original F1 candidate sidecars: " + ", ".join(missing))
    return required


def _runtime_recipe():
    """Build the narrow recipe object expected by the frozen R4-B collector."""
    import r4b_collect_candidates as r4b

    config = registration()
    channels = {candidate_id(row): Channel("r1_full", row["imgsz"], row["flip"], row["grid"]) for row in new_channels(config)}
    # The collector records both configuration and runtime identities per new cache.
    runtime = sha256((r4b.runtime_sha256(Path(__file__).resolve().parent) + digest(Path(__file__))).encode()).hexdigest()
    return {
        "version": "mmd-r7-f2-v1", "channels": channels,
        "weights": [row["weight"] for row in new_channels(config)],
        "configuration_sha256": sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "runtime_sha256": runtime, "source_base_commit": "r4b-f1-frozen-runtime-archive",
    }


def _new_expected(checkpoint, checkpoint_hash, scope, row, image_count, image_hash, runtime_hash):
    return {
        "protocol": PROTOCOL, "scope": scope, "channel": candidate_id(row),
        "image_count": image_count, "image_list_sha256": image_hash,
        "holdout_sha256": HOLDOUT_HASH if scope == "holdout" else None,
        "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "imgsz": row["imgsz"], "flip": row["flip"], "grid": row["grid"],
        "inference_options": {**INFERENCE, "imgsz": row["imgsz"]}, "runtime_sha256": runtime_hash,
    }


def load_new_members(checkpoint, checkpoint_hash, scope, root, images, image_hash, plan):
    runtime_hash = _runtime_recipe()["runtime_sha256"]
    stems = {image.stem for image in images}
    records, members = {}, {}
    for row in new_channels(plan):
        name = candidate_id(row)
        expected = _new_expected(checkpoint, checkpoint_hash, scope, row, len(images), image_hash, runtime_hash)
        records[name], members[name] = verify_candidate(root, name, expected)
        if set(members[name]) != stems:
            raise ValueError(f"{name}: image IDs differ from the requested F2 scope")
    return records, members


def collect(scope, checkpoint, cache_root, *, dataset, device="0", stop_file=None):
    """Collect only the four new R1-full views through the existing R4-B inference path."""
    import r4b_collect_candidates as r4b

    checkpoint = Path(checkpoint)
    checkpoint_hash, _ = completed_checkpoint(checkpoint)
    recipe = _runtime_recipe()
    images, image_hash = inputs(scope, dataset)
    # The R4-B helper locates recipe candidates beside output under a fixed folder.
    output = cache_root.parent / "inference"
    original_root = r4b.candidate_root
    previous_weight = r4b.WEIGHTS.get("r1_full")
    r4b.candidate_root = lambda _output, _recipe: cache_root
    r4b.WEIGHTS["r1_full"] = (checkpoint, checkpoint_hash)
    try:
        import torch
        import ultralytics
        expected_ultralytics = Path(__file__).resolve().parent / "ultralytics" / "__init__.py"
        if Path(ultralytics.__file__).resolve() != expected_ultralytics:
            raise ValueError(f"Wrong Ultralytics fork: {ultralytics.__file__}")
        if not device.isdecimal() or int(device) >= torch.cuda.device_count():
            raise ValueError(f"Expected an existing CUDA device index, got {device}")
        properties = torch.cuda.get_device_properties(int(device))
        print(f"{scope}: {len(images)} inputs, list_sha256={image_hash}; "
              f"{properties.name}, VRAM={properties.total_memory}", flush=True)
        print(f"R1-full checkpoint SHA-256 verified: {checkpoint_hash}", flush=True)
        for name in recipe["channels"]:
            r4b.collect_channel(scope, name, dataset, output, device, stop_file, recipe)
    finally:
        r4b.candidate_root = original_root
        if previous_weight is None:
            del r4b.WEIGHTS["r1_full"]
        else:
            r4b.WEIGHTS["r1_full"] = previous_weight
    return cache_root


def _f1_expected(name, scope, images, image_hash):
    """Rebuild exact F1 sidecar identity from the archived frozen configuration."""
    import r4b_collect_candidates as r4b
    import json as _json
    from e06_inference_eval import INFERENCE

    config = _json.loads(FROZEN_CONFIG.read_bytes())
    member = next(row for row in config["versions"]["best"]["members"] if row["channel"] == name)
    model = member["model"]
    if model not in r4b.WEIGHTS:
        raise ValueError(f"No frozen F1 checkpoint identity for {model}")
    path, weight_hash = r4b.WEIGHTS[model]
    expected = {
        "protocol": r4b.PROTOCOL, "scope": scope, "channel": name,
        "image_count": len(images), "image_list_sha256": image_hash,
        "holdout_sha256": r4b.HOLDOUT_HASH if scope == "holdout" else None,
        "checkpoint": path.as_posix(), "checkpoint_sha256": weight_hash,
        "imgsz": member["imgsz"], "flip": member["flip"], "grid": member["grid"],
        "inference_options": {**INFERENCE, "imgsz": member["imgsz"]},
    }
    # Holdout candidates were collected under the original P0 path, whose
    # sidecars intentionally predate the Test1000 runtime fingerprint field.
    if scope == "test":
        expected["runtime_sha256"] = config["runtime_sha256"]
    return expected


def load_f1_cache(root, name, scope, images, image_hash, stems):
    """Load an old cache only if its sidecar exactly matches frozen F1 provenance."""
    from r4b_collect_candidates import load_cached

    expected = _f1_expected(name, scope, images, image_hash)
    loaded = load_cached(root, expected, load_rows=True)
    if loaded is None:
        raise FileNotFoundError(root / f"{name}.json")
    record, rows = loaded
    if set(rows) != set(stems):
        raise ValueError(f"{name}: image IDs differ from the frozen F1 list")
    return record, rows


def fuse_member_rows(member_specs, stem, new_members, old_members):
    """Apply the frozen member order and weights for one synthetic/test image."""
    from postproc_eval import fuse, submit

    rows, weights = ordered_member_inputs(member_specs, stem, new_members, old_members)
    return submit(fuse(rows, 0.75, weights), 0)


def ordered_member_inputs(member_specs, stem, new_members, old_members):
    rows, weights = [], []
    for row in member_specs:
        name = candidate_id(row)
        bank = new_members if row.get("source") == "r1_full" else old_members
        rows.append(bank[name][stem])
        weights.append(row["weight"])
    return rows, weights


def validate_test_ids(archive_ids, extracted_ids, expected_count=1000):
    if (len(archive_ids) != expected_count
            or len({Path(name).stem.casefold() for name in archive_ids}) != expected_count):
        raise ValueError(f"Official Test1000 ZIP must contain exactly {expected_count} visible image IDs")
    if list(extracted_ids) != list(archive_ids):
        raise ValueError("Extracted Test1000 image list differs from the official ZIP")


def pack_test1000(checkpoint, old_cache_root, new_cache_root, dataset, test_zip, variant, output):
    """Build and independently verify one F2 Test1000 results.zip."""
    from e05_competition_eval import write_json
    from make_results_zip import check_archive, write_archive
    from zipfile import ZipFile
    from pathlib import PurePosixPath
    from make_results_zip import IMAGE_SUFFIXES

    plan = registration()
    if variant not in plan["variants"]:
        raise ValueError(f"Unknown F2 variant: {variant}")
    images, image_hash = inputs("test", dataset)
    stems = [image.stem for image in images]
    with ZipFile(test_zip) as archive:
        ids = sorted(name for name in archive.namelist()
                     if name.startswith("visible/") and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES)
    validate_test_ids(ids, [image.relative_to(dataset).as_posix() for image in images])

    checkpoint_hash, completion_sha256 = completed_checkpoint(checkpoint)
    new_records, new_members = load_new_members(Path(checkpoint), checkpoint_hash, "test", new_cache_root,
                                                images, image_hash, plan)
    selected = plan["variants"][variant]["members"]
    needed_old = [row["channel"] for row in selected if row.get("source") != "r1_full"]
    old_members, old_records = {}, {}
    for name in needed_old:
        record, rows = load_f1_cache(old_cache_root, name, "test", images, image_hash, stems)
        old_records[name], old_members[name] = record, rows
    predictions = {}
    for stem in stems:
        predictions[stem] = fuse_member_rows(selected, stem, new_members, old_members)
    output.mkdir(parents=True, exist_ok=False)
    ids_path = output / "test_ids.json"
    ids_path.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    archive = output / "results.zip"
    write_archive(predictions, archive)
    parsed = check_archive(archive, stems)
    manifest = {
        "scope": "Test1000", "protocol": "mmd-r7-f2-per-member-provenance-v1",
        "variant": variant, "images": len(parsed), "image_list_sha256": image_hash,
        "test_ids_sha256": digest(ids_path), "registration_sha256": digest(Path(__file__).with_name("r7_f2_v1.json")),
        "settings": plan["settings"], "training_complete_sha256": completion_sha256,
        "weights": [row["weight"] for row in selected], "wbf_iou": WBF_IOU,
        "boxes": sum(map(len, parsed.values())), "archive_sha256": digest(archive),
        "checkpoint_sha256": checkpoint_hash,
        "members": [new_records[candidate_id(row)] if row.get("source") == "r1_full" else old_records[row["channel"]]
                    for row in selected],
    }
    write_json(output / "submission_manifest.json", manifest)
    # Re-open both records and archive as the independent post-write verification pass.
    reread = json.loads((output / "submission_manifest.json").read_bytes())
    if digest(archive) != reread["archive_sha256"] or len(check_archive(archive, stems)) != 1000:
        raise ValueError("F2 Test1000 archive failed post-write verification")
    return manifest


def score_h600(checkpoint, new_cache_root, dataset, output):
    """Diagnostic only: compare both F2 variants on the train-overlapping H600."""
    from e05_competition_eval import read_labels, score_competition, write_json

    checkpoint_hash, completion_sha256 = completed_checkpoint(checkpoint)
    plan = registration()
    images, image_hash = inputs("holdout", dataset)
    stems = [image.stem for image in images]
    _, new = load_new_members(Path(checkpoint), checkpoint_hash, "holdout", new_cache_root, images, image_hash, plan)

    # This is the same provenance-checked frozen F1 source used by the R5-A
    # replacement analysis: historical inputs plus the validated R4-B caches.
    from r5a_f1_replacement import frozen_state, historical_inputs
    _, f1_channels, _, f1_report = frozen_state()
    f1_members, _ = historical_inputs(images, f1_channels, f1_report)
    legacy_rows = [row for row in plan["variants"]["F2-add"]["members"] if row.get("source") != "r1_full"]
    truth = {image.stem: read_labels(dataset / "labels" / f"{image.stem}.txt")[0] for image in images}
    results = {}
    cases = {"F1": {"members": legacy_rows}, **plan["variants"]}
    for variant, data in cases.items():
        predictions = {stem: fuse_member_rows(data["members"], stem, new, f1_members) for stem in stems}
        results[variant] = score_competition(truth, predictions)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "h600_diagnostic_only.json", {
        "scope": "H600 diagnostic only", "trained_on": "R1-full checkpoint includes these 600 images",
        "checkpoint_sha256": checkpoint_hash, "training_complete_sha256": completion_sha256,
        "image_list_sha256": image_hash, "variants": results,
        "mAP50-95_delta_pp_vs_F1": {name: 100 * (results[name]["mAP50-95"] - results["F1"]["mAP50-95"])
                                   for name in plan["variants"]},
    })
    return results


def verify_test1000(result_dir, test_zip, old_cache_root, new_cache_root, checkpoint, dataset):
    """Verify Test1000 IDs, all referenced member sidecars, ZIP CRC and archive hash."""
    from make_results_zip import IMAGE_SUFFIXES, check_archive
    from zipfile import ZipFile
    from pathlib import PurePosixPath

    manifest = json.loads((result_dir / "submission_manifest.json").read_bytes())
    with ZipFile(test_zip) as archive:
        ids = sorted(name for name in archive.namelist()
                     if name.startswith("visible/") and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES)
    if (manifest["protocol"] != "mmd-r7-f2-per-member-provenance-v1"
            or manifest["scope"] != "Test1000" or manifest["images"] != 1000):
        raise ValueError("Result or official archive does not contain 1,000 Test1000 images")
    images, image_hash = inputs("test", dataset)
    validate_test_ids(ids, [image.relative_to(dataset).as_posix() for image in images])
    if image_hash != manifest["image_list_sha256"]:
        raise ValueError("Test1000 extracted image fingerprint differs from the packaged result")
    expected_hash = sha256("".join(f"{name}\n" for name in ids).encode()).hexdigest()
    if manifest["image_list_sha256"] != expected_hash:
        raise ValueError("Packaged image list differs from official Test1000 IDs")
    checkpoint_hash, completion_sha256 = completed_checkpoint(checkpoint)
    if checkpoint_hash != manifest["checkpoint_sha256"] or completion_sha256 != manifest["training_complete_sha256"]:
        raise ValueError("R1-full checkpoint changed since packaging")
    ids_path = result_dir / "test_ids.json"
    if json.loads(ids_path.read_bytes()) != ids or digest(ids_path) != manifest["test_ids_sha256"]:
        raise ValueError("Packaged Test1000 ID manifest differs from official ZIP")
    if manifest["registration_sha256"] != digest(Path(__file__).with_name("r7_f2_v1.json")):
        raise ValueError("F2 pre-registration file changed since packaging")
    if manifest["settings"] != registration()["settings"]:
        raise ValueError("F2 inference settings differ from pre-registration")
    variant = manifest["variant"]
    members = registration()["variants"][variant]["members"]
    if (len(members) != len(manifest["members"]) or manifest["wbf_iou"] != WBF_IOU
            or manifest["weights"] != [row["weight"] for row in members]):
        raise ValueError("Manifest member count or fusion settings differ from frozen F2 recipe")
    runtime_hash = _runtime_recipe()["runtime_sha256"]
    for row, record in zip(members, manifest["members"]):
        name = candidate_id(row)
        root = new_cache_root if row.get("source") == "r1_full" else old_cache_root
        sidecar = json.loads((root / f"{name}.json").read_bytes())
        if sidecar != record:
            raise ValueError(f"Manifest member provenance differs: {name}")
        if row.get("source") == "r1_full":
            expected = _new_expected(Path(checkpoint), checkpoint_hash, "test", row, len(images), image_hash, runtime_hash)
        else:
            expected = _f1_expected(name, "test", images, image_hash)
        if load_cached(root, expected) is None:
            raise FileNotFoundError(root / f"{name}.json")
    archive = result_dir / "results.zip"
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError("results.zip hash differs from manifest")
    parsed = check_archive(archive, [PurePosixPath(name).stem for name in ids])
    if len(parsed) != 1000 or sum(map(len, parsed.values())) != manifest["boxes"]:
        raise ValueError("results.zip content differs from manifest")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("show-plan", "verify-f1-cache", "collect", "score", "pack", "verify"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--old-cache-root", type=Path)
    parser.add_argument("--new-cache-root", type=Path)
    parser.add_argument("--test-zip", type=Path)
    parser.add_argument("--scope", choices=("holdout", "test"), default="test")
    parser.add_argument("--variant", choices=("F2-replace", "F2-add"), default="F2-replace")
    parser.add_argument("--device", default="0")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    recipe = registration()
    if args.mode == "show-plan":
        for row in new_channels(recipe):
            print(f"{candidate_id(row)}\timgsz={row['imgsz']}\tflip={row['flip']}\tgrid={row['grid']}\tweight={row['weight']}")
        print("F2-replace keeps the eight non-R1 F1 members and replaces four R1 views.")
        print("F2-add keeps all twelve F1 members and appends these four views.")
        print("Use the original F1 cache directory unchanged; preserve each sidecar and tile provenance file.")
    elif args.mode == "verify-f1-cache":
        if args.cache_root is None or args.dataset is None:
            parser.error("verify-f1-cache requires --cache-root and --dataset")
        images, image_hash = inputs("test", args.dataset)
        stems = [image.stem for image in images]
        names = f1_cache_requirements(recipe, args.cache_root, args.variant)
        for name in names:
            load_f1_cache(args.cache_root, name, "test", images, image_hash, stems)
        print("Verified exact F1 candidate provenance:", ", ".join(names))
    elif args.mode == "collect":
        if not all((args.checkpoint, args.dataset, args.cache_root)):
            parser.error("collect requires --checkpoint, --dataset, and --cache-root")
        collect(args.scope, args.checkpoint, args.cache_root, dataset=args.dataset,
                device=args.device, stop_file=args.stop_file)
    elif args.mode == "score":
        if not all((args.checkpoint, args.dataset, args.new_cache_root, args.output)):
            parser.error("score requires checkpoint, dataset, new cache root, and output")
        score_h600(args.checkpoint, args.new_cache_root, args.dataset, args.output)
    elif args.mode == "pack":
        if not all((args.checkpoint, args.dataset, args.old_cache_root, args.new_cache_root,
                    args.test_zip, args.output)):
            parser.error("pack requires checkpoint, dataset, both cache roots, test ZIP, and output")
        pack_test1000(args.checkpoint, args.old_cache_root, args.new_cache_root, args.dataset,
                      args.test_zip, args.variant, args.output)
    else:
        if not all((args.checkpoint, args.old_cache_root, args.new_cache_root, args.test_zip, args.output)):
            parser.error("verify requires checkpoint, both cache roots, test ZIP, and result directory")
        if args.dataset is None:
            parser.error("verify also requires --dataset")
        verify_test1000(args.output, args.test_zip, args.old_cache_root, args.new_cache_root,
                        args.checkpoint, args.dataset)


if __name__ == "__main__":
    main()
