"""R8 F3: replace three F2-replace views with Train2000 full checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from r7_f2_runtime import (
    _f1_expected, candidate_id, load_f1_cache, load_new_members, validate_test_ids,
    completed_checkpoint as checked_r1,
)
from r4b_collect_candidates import Channel, digest, inputs, load_cached, runtime_sha256
from r7_f2_recipe import registration as f2_registration

ROOT = Path(__file__).resolve().parent
REGISTRATION = ROOT / "r7_f2_v1.json"
VERSION = "mmd-r8-f3-v1"
FULL_RUNS = {
    "r0_full": "mmd-r8-e1-R0-full-",
    "b2long_full": "mmd-r8-e1-B2Long-full-",
}
FULL_IDENTITY = {"r0_full": (0, 1024, 4, "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"),
                 "b2long_full": (1, 1024, 4, "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5")}
FULL_SPECS = {
    "r0_1024": ("r0_full", 1024, False, 0),
    "b2long_1024": ("b2long_full", 1024, False, 0),
    "b2long_1280": ("b2long_full", 1280, False, 0),
}
F3_SOURCES = ("r8_f3.py", "r14_test_identity.py", "r7_f2_runtime.py", "r7_f2_recipe.py", "r7_f2_v1.json",
              "r4b_collect_candidates.py", "r4b_submission.py", "e05_competition_eval.py",
              "e06_inference_eval.py", "make_results_zip.py", "postproc_eval.py",
              "multimodal_config.py", "train_bt.py", "r5a_f1_replacement.py", "LICENSE")


def registration():
    plan = json.loads(REGISTRATION.read_bytes())
    frozen = f2_registration()
    if plan != frozen:
        raise ValueError("F2 pre-registration file differs from its frozen registration function")
    members = [dict(row) for row in plan["variants"]["F2-replace"]["members"]]
    for row in members:
        channel = row["channel"]
        if channel in FULL_SPECS:
            model, size, flip, grid = FULL_SPECS[channel]
            row.update(model=model, imgsz=size, flip=flip, grid=grid, source="f3_full")
            row["cache_id"] = "f3_" + channel
    plan["variants"] = {"F3": {"members": members}}
    return plan


def checked_full(checkpoint, model):
    checkpoint = Path(checkpoint)
    family = FULL_RUNS[model]
    if checkpoint.name != "last.pt" or checkpoint.parent.name != "weights" or not checkpoint.parent.parent.name.startswith(family):
        raise ValueError(f"{model} requires completed {family}*/weights/last.pt")
    marker = checkpoint.parent.parent / "bt_complete.json"
    record = json.loads(marker.read_bytes())
    checkpoint_hash = digest(checkpoint)
    required = {"planned_epochs": 150, "completed_epochs": 150, "train_images": 2000,
                "health_images": 600, "modality": "rgb", "checkpoint_sha256": checkpoint_hash,
                "run": checkpoint.parent.parent.name}
    if any(record.get(k) != v for k, v in required.items()):
        raise ValueError(f"{model} completion marker does not match the 150-epoch Train2000 checkpoint")
    seed, imgsz, batch, initial_sha = FULL_IDENTITY[model]
    provenance = json.loads((checkpoint.parent.parent / "provenance.json").read_bytes())
    args_record = provenance.get("arguments", {})
    if (int(args_record.get("epochs", -1)) != 150 or int(args_record.get("imgsz", -1)) != imgsz
            or int(args_record.get("batch", -1)) != batch or int(args_record.get("seed", -1)) != seed
            or args_record.get("modality") != "rgb" or args_record.get("full") != "True"
            or args_record.get("fixed_adamw") != "True"):
        raise ValueError(f"{model} provenance arguments do not match the registered E1 training identity")
    if record.get("initial_weights_sha256") != initial_sha or provenance.get("initial_weights_sha256") != initial_sha:
        raise ValueError(f"{model} initial weights SHA-256 differs from the registered initialization")
    return checkpoint_hash, digest(marker)


def full_rows(plan):
    return [row for row in plan["variants"]["F3"]["members"] if row.get("source") == "f3_full"]


def fuse_f3_member_rows(member_specs, stem, full_members, old_members):
    from postproc_eval import fuse, submit
    rows, weights = [], []
    full_ids = {candidate_id(row) for row in member_specs if row.get("source") == "f3_full"}
    r1_ids = {candidate_id(row) for row in member_specs if row.get("source") == "r1_full"}
    for row in member_specs:
        name = candidate_id(row)
        bank = full_members if name in full_ids or name in r1_ids else old_members
        rows.append(bank[name][stem])
        weights.append(row["weight"])
    return submit(fuse(rows, .75, weights), 0)


def _expected(checkpoint, checkpoint_hash, scope, row, images, image_hash, runtime_hash):
    model = row["model"]
    return {"protocol": "r4b-p0-v1", "scope": scope, "channel": candidate_id(row),
            "image_count": len(images), "image_list_sha256": image_hash,
            "holdout_sha256": None, "checkpoint": Path(checkpoint).as_posix(),
            "checkpoint_sha256": checkpoint_hash, "imgsz": row["imgsz"], "flip": row["flip"],
            "grid": row["grid"], "inference_options": {"batch": 1, "rect": True, "half": False,
            "conf": 0.001, "iou": 0.7, "max_det": 1000, "agnostic_nms": False,
            "augment": False, "imgsz": row["imgsz"]}, "runtime_sha256": runtime_hash}


def _runtime_recipe(checkpoints, historical_source_sha256=None):
    import r4b_collect_candidates as r4b
    config = registration()
    rows = full_rows(config)
    channels = {candidate_id(row): Channel(row["model"], row["imgsz"], row["flip"], row["grid"]) for row in rows}
    rt = sha256((runtime_sha256(ROOT) + (historical_source_sha256 or digest(Path(__file__)))).encode()).hexdigest()
    config_hash = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return {"version": VERSION, "channels": channels, "weights": [row["weight"] for row in rows],
            "configuration_sha256": config_hash, "runtime_sha256": rt,
            "source_base_commit": "r7-f2-frozen-runtime"}


def collect(checkpoints, cache_root, dataset, device="0", stop_file=None):
    import r4b_collect_candidates as r4b
    plan = registration()
    hashes = {model: checked_full(checkpoints[model], model)[0] for model in FULL_RUNS}
    recipe = _runtime_recipe(checkpoints)
    images, image_hash = inputs("test", dataset)
    root_before = r4b.candidate_root
    previous = {model: r4b.WEIGHTS.get(model) for model in FULL_RUNS}
    r4b.candidate_root = lambda _output, _recipe: cache_root
    for model in FULL_RUNS:
        r4b.WEIGHTS[model] = (Path(checkpoints[model]), hashes[model])
    try:
        import torch
        import ultralytics
        expected_ultra = ROOT / "ultralytics" / "__init__.py"
        if Path(ultralytics.__file__).resolve() != expected_ultra.resolve():
            raise ValueError(f"Wrong Ultralytics fork: {ultralytics.__file__}")
        if not device.isdecimal() or int(device) >= torch.cuda.device_count():
            raise ValueError(f"Expected an existing CUDA device index, got {device}")
        output = cache_root.parent / "inference"
        for name in recipe["channels"]:
            r4b.collect_channel("test", name, dataset, output, device, stop_file, recipe)
    finally:
        r4b.candidate_root = root_before
        for model, value in previous.items():
            if value is None:
                r4b.WEIGHTS.pop(model, None)
            else:
                r4b.WEIGHTS[model] = value
    return cache_root


def load_full(checkpoints, cache_root, images, image_hash, plan, historical_source_sha256=None):
    runtime_hash = _runtime_recipe(checkpoints, historical_source_sha256)["runtime_sha256"]
    stems = {p.stem for p in images}
    records, members = {}, {}
    for row in full_rows(plan):
        model = row["model"]
        checkpoint_hash, _ = checked_full(checkpoints[model], model)
        expected = _expected(checkpoints[model], checkpoint_hash, "test", row, images, image_hash, runtime_hash)
        name = candidate_id(row)
        result = load_cached(cache_root, {"grid": 0, **expected, "channel": name}, load_rows=True)
        if result is None:
            raise FileNotFoundError(cache_root / f"{name}.json")
        records[name], members[name] = result
        if set(members[name]) != stems:
            raise ValueError(f"{name}: image IDs differ from Test1000")
    return records, members


def pack_test1000(checkpoints, r1_checkpoint, old_cache_root, r1_cache_root, new_cache_root, dataset, test_zip, output):
    from e05_competition_eval import write_json
    from make_results_zip import IMAGE_SUFFIXES, check_archive, write_archive
    with ZipFile(test_zip) as zf:
        ids = sorted(n for n in zf.namelist() if n.startswith("visible/") and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)
    images, image_hash = inputs("test", dataset)
    validate_test_ids(ids, [p.relative_to(dataset).as_posix() for p in images])
    plan = registration()
    full_records, full_members = load_full(checkpoints, new_cache_root, images, image_hash, plan)
    r1_hash, _ = checked_r1(r1_checkpoint)
    from r7_f2_recipe import registration as f2_registration
    r1_records, r1_members = load_new_members(r1_checkpoint, r1_hash, "test", r1_cache_root,
                                              images, image_hash, f2_registration())
    full_members.update(r1_members)
    stems = [p.stem for p in images]
    full_names = {candidate_id(row) for row in full_rows(plan)}
    old_records, old_members = {}, {}
    for row in plan["variants"]["F3"]["members"]:
        if row.get("source") == "r1_full":
            continue
        if candidate_id(row) not in full_names and row["channel"] not in old_members:
            record, data = load_f1_cache(old_cache_root, row["channel"], "test", images, image_hash, stems)
            old_records[row["channel"]], old_members[row["channel"]] = record, data
    selected = plan["variants"]["F3"]["members"]
    predictions = {stem: fuse_f3_member_rows(selected, stem, full_members, old_members) for stem in stems}
    output.mkdir(parents=True, exist_ok=False)
    ids_path = output / "test_ids.json"
    ids_path.write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    archive = output / "results.zip"
    write_archive(predictions, archive)
    parsed = check_archive(archive, stems)
    marker_hashes = {model: checked_full(checkpoints[model], model)[1] for model in FULL_RUNS}
    manifest = {"scope": "Test1000", "protocol": VERSION, "variant": "F3", "images": len(parsed),
                "image_list_sha256": image_hash, "test_ids_sha256": digest(ids_path),
                "registration_sha256": digest(REGISTRATION), "weights": [r["weight"] for r in selected],
                "wbf_iou": 0.75, "boxes": sum(map(len, parsed.values())), "archive_sha256": digest(archive),
                "training_complete_sha256": marker_hashes,
                "checkpoints": {m: checked_full(checkpoints[m], m)[0] for m in FULL_RUNS},
                "r1_checkpoint_sha256": r1_hash,
                "members": [full_records[candidate_id(r)] if r.get("source") == "f3_full" else
                            r1_records[candidate_id(r)] if r.get("source") == "r1_full" else old_records[r["channel"]] for r in selected]}
    write_json(output / "submission_manifest.json", manifest)
    verify_test1000(output, test_zip, old_cache_root, r1_cache_root, new_cache_root, checkpoints, dataset, r1_checkpoint)
    return manifest


def preflight(checkpoints, r1_checkpoint, old_cache_root, r1_cache_root, dataset, test_zip):
    """Validate all frozen inputs and retained caches before the GPU collector starts."""
    for model, checkpoint in checkpoints.items(): checked_full(checkpoint, model)
    r1_hash, _ = checked_r1(r1_checkpoint)
    with ZipFile(test_zip) as zf:
        ids = sorted(n for n in zf.namelist() if n.startswith("visible/") and PurePosixPath(n).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"))
    images, image_hash = inputs("test", dataset)
    validate_test_ids(ids, [p.relative_to(dataset).as_posix() for p in images])
    plan = registration()
    stems = [p.stem for p in images]
    for row in plan["variants"]["F3"]["members"]:
        if row.get("source") == "f3_full": continue
        if row.get("source") == "r1_full":
            continue
        load_f1_cache(old_cache_root, row["channel"], "test", images, image_hash, stems)
    from r7_f2_recipe import registration as f2reg
    r1_records, _ = load_new_members(r1_checkpoint, r1_hash, "test", r1_cache_root,
                                     images, image_hash, f2reg())
    if len(r1_records) != 4:
        raise ValueError("Expected all four verified R1-full Test1000 routes")
    print(f"Preflight passed: Test1000={len(images)}; verified three E1 checkpoints, retained F1 caches, and four R1-full caches")
    return len(images)


def verify_test1000(result_dir, test_zip, old_cache_root, r1_cache_root, new_cache_root, checkpoints, dataset, r1_checkpoint, *, test_identity=None):
    from make_results_zip import IMAGE_SUFFIXES, check_archive
    historical_source_sha256 = None
    if test_identity is not None:
        if test_zip is not None:
            raise ValueError('Choose exactly one official Test1000 identity source')
        from r14_test_identity import load, historical_f3_sha
        identity = load(test_identity, dataset)
        ids = identity['official_visible_ids']
        historical_source_sha256 = historical_f3_sha(identity)
    else:
        with ZipFile(test_zip) as zf:
            ids = sorted(n for n in zf.namelist() if n.startswith("visible/") and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)
    images, image_hash = inputs("test", dataset)
    validate_test_ids(ids, [p.relative_to(dataset).as_posix() for p in images])
    manifest = json.loads((result_dir / "submission_manifest.json").read_bytes())
    if manifest.get("protocol") != VERSION or manifest.get("images") != 1000 or manifest.get("image_list_sha256") != image_hash:
        raise ValueError("F3 result manifest does not match official Test1000")
    if json.loads((result_dir / "test_ids.json").read_bytes()) != ids or digest(result_dir / "test_ids.json") != manifest["test_ids_sha256"]:
        raise ValueError("Test1000 ID manifest differs from official ZIP")
    plan = registration()
    selected = plan["variants"]["F3"]["members"]
    if manifest["registration_sha256"] != digest(REGISTRATION) or manifest["weights"] != [r["weight"] for r in selected]:
        raise ValueError("F3 registration or weights changed")
    full_names = {candidate_id(r) for r in full_rows(plan)}
    r1_hash, _ = checked_r1(r1_checkpoint)
    r1_records, _ = load_new_members(r1_checkpoint, r1_hash, "test", r1_cache_root, images, image_hash, f2_registration())
    if len(manifest["members"]) != len(selected):
        raise ValueError("F3 manifest member count differs")
    for row, recorded in zip(selected, manifest["members"]):
        name = candidate_id(row)
        if row.get("source") == "f3_full":
            model = row["model"]
            ckhash, markerhash = checked_full(checkpoints[model], model)
            expected = _expected(checkpoints[model], ckhash, "test", row, images, image_hash, _runtime_recipe(checkpoints, historical_source_sha256)["runtime_sha256"])
            root = new_cache_root
            if manifest["checkpoints"].get(model) != ckhash or manifest["training_complete_sha256"].get(model) != markerhash:
                raise ValueError(f"{model} full checkpoint identity differs")
        elif row.get("source") == "r1_full":
            expected = r1_records[name]
            root = r1_cache_root
            if manifest.get("r1_checkpoint_sha256") != r1_hash:
                raise ValueError("R1-full checkpoint identity differs")
        else:
            expected = _f1_expected(name, "test", images, image_hash)
            root = old_cache_root
        side = json.loads((root / f"{name}.json").read_bytes())
        if side != recorded or load_cached(root, expected) is None:
            raise ValueError(f"F3 member provenance differs: {name}")
    archive = result_dir / "results.zip"
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError("results.zip SHA-256 differs from F3 manifest")
    parsed = check_archive(archive, [PurePosixPath(n).stem for n in ids])
    if len(parsed) != 1000 or sum(map(len, parsed.values())) != manifest["boxes"]:
        raise ValueError("F3 results ZIP content differs from manifest")
    return manifest


def pack_project(result_dir, test_zip, output, old_cache_root, r1_cache_root, new_cache_root, checkpoints, dataset, r1_checkpoint, f1_code):
    import ast
    from r4b_collect_candidates import FROZEN_CONFIG, runtime_files
    from r4b_submission import TRAIN_FILES
    from r7_f2_code_package import F2_FILES, check_local_dependencies
    verify_test1000(result_dir, test_zip, old_cache_root, r1_cache_root, new_cache_root, checkpoints, dataset, r1_checkpoint)
    f1_code = Path(f1_code)
    from r4b_submission import verify_package
    f1_prefix, _ = verify_package(f1_code)
    with ZipFile(f1_code) as zf:
        if zf.read(f"{f1_prefix}/mmd_r4b_frozen.json") != FROZEN_CONFIG.read_bytes():
            raise ValueError("F1 code package configuration differs from the frozen local reference")
        requirements = zf.read(f"{f1_prefix}/requirements.txt")
    paths = {*runtime_files(ROOT), *map(Path, (*TRAIN_FILES, *F2_FILES, *F3_SOURCES)), FROZEN_CONFIG.relative_to(ROOT)}
    for name in ("r8_e1.py", "run_mmd_r8_f3_windows.ps1"):
        if (ROOT / name).is_file(): paths.add(Path(name))
    files = {path.as_posix(): (ROOT / path).read_bytes() for path in sorted(paths)}
    check_local_dependencies(files)
    files["submission_manifest.json"] = (result_dir / "submission_manifest.json").read_bytes()
    files["requirements.txt"] = requirements
    files["submission/mmd-r4b-f1-v1-code.zip"] = f1_code.read_bytes()
    files["README.md"] = ("# mmd-r8-f3-v1\n\nF3 replaces r0_1024, b2long_1024 and b2long_1280 with corresponding "
                         "Train2000 150-epoch RGB checkpoints. It retains the four verified R1-full routes and "
                         "the other frozen F2-replace members. Results are Test1000 inference only. The archive "
                         "includes the pinned Ultralytics runtime and frozen F1 package, but excludes datasets "
                         "and checkpoint tensors.\n").encode()
    files["f3_registration.json"] = json.dumps(registration(), indent=2).encode()
    records = {n: {"bytes": len(b), "sha256": sha256(b).hexdigest()} for n, b in files.items()}
    files["SHA256.json"] = json.dumps(records, sort_keys=True, indent=2).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(f"{VERSION}/{name}", data)
    verify_project(output)
    return len(files) + 1


def verify_project(path):
    with ZipFile(path) as zf:
        if zf.testzip():
            raise ValueError("Corrupt project ZIP")
        prefix = VERSION + "/"
        names = set(zf.namelist())
        if any(not n.startswith(prefix) for n in names):
            raise ValueError("Project ZIP must have one F3 top-level directory")
        records = json.loads(zf.read(prefix + "SHA256.json"))
        if names != {prefix + n for n in (*records, "SHA256.json")}:
            raise ValueError("Project ZIP members differ from SHA256 manifest")
        for name, record in records.items():
            data = zf.read(prefix + name)
            if len(data) != record["bytes"] or sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Project file hash mismatch: {name}")
    return len(names)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("show-plan", "preflight", "collect", "pack", "verify", "pack-project", "verify-project"))
    p.add_argument("--r0-checkpoint", type=Path); p.add_argument("--b2long-checkpoint", type=Path); p.add_argument("--r1-checkpoint", type=Path)
    p.add_argument("--dataset", type=Path); p.add_argument("--cache-root", type=Path)
    p.add_argument("--old-cache-root", type=Path); p.add_argument("--r1-cache-root", type=Path); p.add_argument("--new-cache-root", type=Path)
    p.add_argument("--test-zip", type=Path); p.add_argument("--output", type=Path)
    p.add_argument("--result-dir", type=Path); p.add_argument("--device", default="0")
    p.add_argument("--stop-file", type=Path); p.add_argument("--f1-code", type=Path, default=ROOT / "submission/mmd-r4b-f1-v1-code.zip")
    a = p.parse_args()
    if a.mode == "show-plan":
        for row in registration()["variants"]["F3"]["members"]:
            print(f"{row['channel']}\t{row['model']}\t{row['imgsz']}\t{row['weight']}\t{row.get('source')}")
        print("H600 scoring is intentionally not part of F3.")
        return
    checkpoints = {"r0_full": a.r0_checkpoint, "b2long_full": a.b2long_checkpoint}
    if a.mode == "collect":
        if not all((a.r0_checkpoint, a.b2long_checkpoint, a.dataset, a.cache_root)): p.error("collect needs checkpoints, dataset, cache root")
        collect(checkpoints, a.cache_root, a.dataset, a.device, a.stop_file); return
    if a.mode == "verify-project":
        print(f"Verified {verify_project(a.output)} project members"); return
    if not all((a.r0_checkpoint, a.b2long_checkpoint, a.r1_checkpoint, a.dataset, a.old_cache_root, a.r1_cache_root, a.new_cache_root, a.test_zip)):
        p.error("pack/verify require R0/B2Long/R1 checkpoints, dataset, both caches and --test-zip")
    if a.mode == "preflight":
        preflight(checkpoints, a.r1_checkpoint, a.old_cache_root, a.r1_cache_root, a.dataset, a.test_zip); return
    if a.mode == "pack":
        if a.output is None: p.error("pack requires --output")
        result = pack_test1000(checkpoints, a.r1_checkpoint, a.old_cache_root, a.r1_cache_root, a.new_cache_root, a.dataset, a.test_zip, a.output)
        print(f"Packed F3 Test1000: {result['images']} images, {result['boxes']} boxes")
    elif a.mode == "verify":
        result = verify_test1000(a.result_dir, a.test_zip, a.old_cache_root, a.r1_cache_root, a.new_cache_root, checkpoints, a.dataset, a.r1_checkpoint)
        print(f"Verified F3 Test1000: {result['images']} images, sha256={result['archive_sha256']}")
    elif a.mode == "pack-project":
        if a.result_dir is None or a.output is None: p.error("pack-project requires --result-dir and --output")
        print(f"Built project package with {pack_project(a.result_dir, a.test_zip, a.output, a.old_cache_root, a.r1_cache_root, a.new_cache_root, checkpoints, a.dataset, a.r1_checkpoint, a.f1_code)} files")


if __name__ == "__main__":
    main()
