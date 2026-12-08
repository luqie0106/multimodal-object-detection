"""Package an F2 project version without data or checkpoint tensors."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from r4b_collect_candidates import FROZEN_CONFIG, runtime_files
from r4b_submission import TRAIN_FILES, verify_package
from r7_f2_recipe import registration


ROOT = Path(__file__).resolve().parent
F1_ARCHIVE = ROOT / "submission/mmd-r4b-f1-v1-code.zip"
F2_FILES = (
    "r7_f2_recipe.py", "r7_f2_v1.json", "r7_f2_runtime.py", "r7_f2_code_package.py",
    "r4b_submission.py", "run_mmd_r7_f2_windows.ps1", "r7_night_recovery.py", "r5a_windows_process.ps1", "LICENSE",
    "bt1ab_candidate_eval.py", "bt1ab_followup_eval.py", "r3_evaluate.py", "r3_long_eval.py",
    "r4a_quality_geometry.py", "r4a_scene_split.py", "r4b_evaluate.py", "r5a_collect_candidates.py",
    "r5a_evaluate.py", "r5a_f1_replacement.py", "r7_11m_complement.py",
)


def check_local_dependencies(files):
    """Reject a missing project module, including imports inside CLI branches."""
    for name, data in files.items():
        if not name.endswith(".py") or "/" in name:
            continue
        for node in ast.walk(ast.parse(data, filename=name)):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.level == 0
                       else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in filter(None, modules):
                source = module.split(".")[0] + ".py"
                if (ROOT / source).is_file() and source not in files:
                    raise ValueError(f"Project archive dependency missing: {name} imports {source}")


def build(result_dir, old_archive, output):
    manifest_path = result_dir / "submission_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    variant = manifest["variant"]
    plan = registration()
    members = plan["variants"][variant]["members"]
    if (manifest["scope"] != "Test1000" or manifest["images"] != 1000
            or manifest["weights"] != [member["weight"] for member in members]
            or [row["channel"] for row in manifest["members"]] != [row.get("cache_id", row["channel"]) for row in members]
            or sha256((result_dir / "results.zip").read_bytes()).hexdigest() != manifest["archive_sha256"]):
        raise ValueError("F2 result does not match the pre-registered recipe or archive hash")

    prefix, _ = verify_package(old_archive)
    with ZipFile(old_archive) as archived:
        if archived.read(f"{prefix}/mmd_r4b_frozen.json") != FROZEN_CONFIG.read_bytes():
            raise ValueError("Archived F1 configuration differs from the frozen reference")
        requirements = archived.read(f"{prefix}/requirements.txt")
    relative = {*runtime_files(ROOT), *map(Path, (*TRAIN_FILES, *F2_FILES)), FROZEN_CONFIG.relative_to(ROOT)}
    files = {path.as_posix(): (ROOT / path).read_bytes() for path in sorted(relative)}
    check_local_dependencies(files)
    files["requirements.txt"] = requirements
    files["submission/mmd-r4b-f1-v1-code.zip"] = old_archive.read_bytes()
    files["r7_submission_manifest.json"] = manifest_path.read_bytes()
    files["README.md"] = (
        f"# MMD R7 {variant}\n\n"
        "Original F1 weights and cached candidates are bound to their recorded SHA-256 values. "
        "The original F1 runtime is in `submission/mmd-r4b-f1-v1-code.zip`. Rebuild missing original caches "
        "with that code in an isolated directory. Keep the generated sidecars intact.\n\n"
        "Use `python r7_f2_runtime.py --help` for the collection and package commands. "
        "See the root `requirements.txt` for dependencies. "
        "Use the official competition data and the recorded `last.pt` from the completed R1-full run. "
        "This project archive contains neither the competition dataset nor model tensors.\n"
    ).encode()
    index = {name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)} for name, data in files.items()}
    files["SHA256.json"] = json.dumps(index, indent=2, sort_keys=True).encode()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".partial")
    folder = f"mmd-r7-{variant.lower()}-v1"
    with ZipFile(staged, "w", ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(f"{folder}/{name}", data)
    _, count = verify_package(staged)
    staged.replace(output)
    print(f"Built {output}: {count} code and provenance files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--f1-code", type=Path, default=F1_ARCHIVE)
    args = parser.parse_args()
    build(args.result_dir, args.f1_code, args.output)


if __name__ == "__main__":
    main()
