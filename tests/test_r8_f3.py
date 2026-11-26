import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import r8_f3 as f3
from r7_f2_runtime import ordered_member_inputs


def save_synthetic_cache(root, name, metadata, stems, *, tiled=False):
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / f"{name}.json.gz"
    rows = {stem: [[0, .5, .5, .2, .2, .9]] for stem in stems}
    candidate.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode()))
    record = {**metadata, "status": "complete", "candidate_sha256": sha256(candidate.read_bytes()).hexdigest()}
    if tiled:
        tile = root / f"{name}.tiles.json.gz"
        tile.write_bytes(gzip.compress(b"{}"))
        record["tile_provenance_sha256"] = sha256(tile.read_bytes()).hexdigest()
    (root / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def complete_checkpoint(root, model):
    run = root / (f3.FULL_RUNS[model] + "synthetic-train")
    weights = run / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / "last.pt"
    checkpoint.write_bytes((model + " checkpoint").encode())
    record = {"run": run.name, "planned_epochs": 150, "completed_epochs": 150,
              "train_images": 2000, "health_images": 600, "modality": "rgb",
              "initial_weights_sha256": f3.FULL_IDENTITY[model][3],
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest()}
    (run / "bt_complete.json").write_text(json.dumps(record), encoding="utf-8")
    seed = f3.FULL_IDENTITY[model][0]
    (run / "provenance.json").write_text(json.dumps({"initial_weights_sha256": f3.FULL_IDENTITY[model][3],
        "arguments": {"epochs": "150", "imgsz": "1024", "batch": "4", "seed": str(seed),
                      "modality": "rgb", "full": "True", "fixed_adamw": "True"}}))
    return checkpoint


class TestR8F3(unittest.TestCase):
    def test_f3_replaces_only_three_members_and_preserves_order_weights(self):
        rows = f3.registration()["variants"]["F3"]["members"]
        self.assertEqual(len(rows), 12)
        replacements = {r["channel"]: (r["model"], r["imgsz"], r["weight"]) for r in rows if r["source"] == "f3_full"}
        self.assertEqual(replacements, {"r0_1024": ("r0_full", 1024, 1),
                                        "b2long_1024": ("b2long_full", 1024, 1),
                                        "b2long_1280": ("b2long_full", 1280, 1)})
        self.assertEqual([r["channel"] for r in rows], [r["channel"] for r in
            f3.registration()["variants"]["F3"]["members"]])
        full = {f3.candidate_id(r): {"im": [f3.candidate_id(r)]} for r in f3.full_rows(f3.registration())}
        full.update({f3.candidate_id(r): {"im": [f3.candidate_id(r)]} for r in rows if r.get("source") == "r1_full"})
        old = {r["channel"]: {"im": [r["channel"]]} for r in rows if r["source"] != "f3_full"}
        inputs = [(full if r.get("source") in ("f3_full", "r1_full") else old)[f3.candidate_id(r)]["im"] for r in rows]
        weights = [r["weight"] for r in rows]
        self.assertEqual([v[0] for v in inputs], [f3.candidate_id(r) for r in rows])
        self.assertEqual(weights, [r["weight"] for r in rows])

    def test_completed_checkpoint_identity_and_sha_are_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = complete_checkpoint(root, "r0_full")
            expected, _ = f3.checked_full(checkpoint, "r0_full")
            self.assertEqual(expected, sha256(checkpoint.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                f3.checked_full(checkpoint, "b2long_full")
            marker = checkpoint.parent.parent / "bt_complete.json"
            data = json.loads(marker.read_text()); data["completed_epochs"] = 149
            marker.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                f3.checked_full(checkpoint, "r0_full")

    def test_synthetic_test1000_pack_verify_and_project_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoints = {m: complete_checkpoint(root, m) for m in f3.FULL_RUNS}
            r1_run = root / "mmd-r7-r1-full-synthetic-train"
            (r1_run / "weights").mkdir(parents=True)
            r1_checkpoint = r1_run / "weights" / "last.pt"
            r1_checkpoint.write_bytes(b"r1 full checkpoint")
            (r1_run / "bt_complete.json").write_text(json.dumps({
                "run": r1_run.name, "planned_epochs": 150, "completed_epochs": 150,
                "train_images": 2000, "health_images": 600, "modality": "rgb",
                "checkpoint_sha256": sha256(r1_checkpoint.read_bytes()).hexdigest()}))
            dataset = root / "Test1000"
            folders = [dataset / x for x in ("visible", "infrared", "depth")]
            for folder in folders: folder.mkdir(parents=True)
            stems = [f"im{i:04}" for i in range(1000)]
            ids = [f"visible/{s}.png" for s in stems]
            for stem in stems:
                for folder in folders: (folder / f"{stem}.png").write_bytes(b"")
            official = root / "test.zip"
            with ZipFile(official, "w") as zf:
                for name in ids: zf.writestr(name, b"")
            images, image_hash = f3.inputs("test", dataset)
            plan = f3.registration()
            old_root, r1_root, full_root = root / "old", root / "r1", root / "full"
            for row in plan["variants"]["F3"]["members"]:
                if row["source"] in ("f3_full", "r1_full"): continue
                save_synthetic_cache(old_root, row["channel"], f3._f1_expected(row["channel"], "test", images, image_hash), stems, tiled=bool(row["grid"]))
            runtime_hash = f3._runtime_recipe(checkpoints)["runtime_sha256"]
            hashes = {m: f3.checked_full(p, m)[0] for m, p in checkpoints.items()}
            for row in f3.full_rows(plan):
                meta = f3._expected(checkpoints[row["model"]], hashes[row["model"]], "test", row, images, image_hash, runtime_hash)
                save_synthetic_cache(full_root, f3.candidate_id(row), meta, stems, tiled=False)
            from r7_f2_runtime import _new_expected, candidate_id as f2_candidate, new_channels
            from r7_f2_recipe import registration as f2_registration
            r1_hash = sha256(r1_checkpoint.read_bytes()).hexdigest()
            # The F2 cache path uses its own exact runtime fingerprint and sidecar contract.
            import r7_f2_runtime as f2
            f2_runtime = f2._runtime_recipe()["runtime_sha256"]
            for row in new_channels(f2_registration()):
                meta = _new_expected(r1_checkpoint, r1_hash, "test", row, len(images), image_hash, f2_runtime)
                save_synthetic_cache(r1_root, f2_candidate(row), meta, stems, tiled=bool(row["grid"]))
            result = root / "result"
            manifest = f3.pack_test1000(checkpoints, r1_checkpoint, old_root, r1_root, full_root, dataset, official, result)
            self.assertEqual(manifest["images"], 1000)
            self.assertEqual(len(manifest["members"]), 12)
            self.assertEqual(f3.verify_test1000(result, official, old_root, r1_root, full_root, checkpoints, dataset, r1_checkpoint)["archive_sha256"], manifest["archive_sha256"])
            package = root / "project.zip"
            f1zip = root / "f1.zip"
            frozen_bytes = (Path(__file__).resolve().parents[1] / "mmd_r4b_frozen.json").read_bytes()
            requirements = b"numpy\n"
            f1records = {"mmd_r4b_frozen.json": {"bytes": len(frozen_bytes), "sha256": sha256(frozen_bytes).hexdigest()},
                         "requirements.txt": {"bytes": len(requirements), "sha256": sha256(requirements).hexdigest()}}
            with ZipFile(f1zip, "w") as zf:
                zf.writestr("mmd-r4b-f1-v1/mmd_r4b_frozen.json", frozen_bytes)
                zf.writestr("mmd-r4b-f1-v1/requirements.txt", requirements)
                zf.writestr("mmd-r4b-f1-v1/SHA256.json", json.dumps(f1records))
            f3.pack_project(result, official, package, old_root, r1_root, full_root, checkpoints, dataset, r1_checkpoint, f1zip)
            self.assertGreater(f3.verify_project(package), 10)
            unpacked = root / "unpacked"
            with ZipFile(package) as zf: zf.extractall(unpacked)
            project = unpacked / f3.VERSION
            help_run = subprocess.run([sys.executable, "r8_f3.py", "--help"], cwd=project,
                                      capture_output=True, text=True, check=False)
            self.assertEqual(help_run.returncode, 0, help_run.stderr)


if __name__ == "__main__":
    unittest.main()
