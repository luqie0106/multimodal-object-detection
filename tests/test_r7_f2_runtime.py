import gzip
import json
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from zipfile import ZipFile

from r7_f2_recipe import registration
from r7_f2_runtime import (candidate_id, f1_cache_requirements, fuse_member_rows,
                           completed_checkpoint, new_channels, ordered_member_inputs, validate_test_ids,
                           verify_candidate)
import r7_f2_runtime as f2


def save_synthetic_cache(root, name, metadata, stems, *, tiled=False):
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / f"{name}.json.gz"
    rows = {stem: [[0, 0.5, 0.5, 0.2, 0.2, 0.9] for _ in range(1)] for stem in stems}
    candidate.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode()))
    record = {**metadata, "status": "complete", "candidate_sha256": sha256(candidate.read_bytes()).hexdigest()}
    if tiled:
        tile = root / f"{name}.tiles.json.gz"
        tile.write_bytes(gzip.compress(b"{}"))
        record["tile_provenance_sha256"] = sha256(tile.read_bytes()).hexdigest()
    (root / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def make_complete_checkpoint(root):
    run = root / "mmd-r7-r1-full-synthetic-train"
    weights = run / "weights"
    weights.mkdir(parents=True)
    checkpoint = weights / "last.pt"
    checkpoint.write_bytes(b"synthetic completed checkpoint")
    marker = {
        "run": run.name, "planned_epochs": 150, "completed_epochs": 150,
        "train_images": 2000, "health_images": 600, "modality": "rgb",
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
    }
    (run / "bt_complete.json").write_text(json.dumps(marker), encoding="utf-8")
    return checkpoint


class TestR7F2Runtime(unittest.TestCase):
    def test_four_cache_ids_and_fixed_transforms(self):
        rows = new_channels(registration())
        self.assertEqual([candidate_id(row) for row in rows], [
            "r1full_1280", "r1full_1280_flip", "r1full_1536", "r1full_tiles_2x2",
        ])
        self.assertEqual([(row["imgsz"], row["flip"], row["grid"], row["weight"]) for row in rows], [
            (1280, False, 0, 2), (1280, True, 0, 1), (1536, False, 0, 1), (704, False, 2, .5),
        ])

    def test_old_f1_cache_requirements_keep_original_ids(self):
        recipe = registration()
        expected = [row["channel"] for row in recipe["variants"]["F2-add"]["members"]
                    if row.get("source") != "r1_full"]
        self.assertEqual(len(expected), 12)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in expected:
                (root / f"{name}.json").write_text("{}", encoding="utf-8")
            self.assertEqual(f1_cache_requirements(recipe, root, "F2-add"), expected)
            replace = [row["channel"] for row in recipe["variants"]["F2-replace"]["members"]
                       if row.get("source") != "r1_full"]
            self.assertEqual(f1_cache_requirements(recipe, root, "F2-replace"), replace)

    def test_candidate_verification_checks_provenance_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "r1full_1280.json.gz"
            candidate.write_bytes(gzip.compress(b'{"x":[]}'))
            record = {
                "channel": "r1full_1280", "scope": "test", "checkpoint_sha256": "abc",
                "image_list_sha256": "def", "imgsz": 1280, "flip": False, "grid": 0,
                "status": "complete", "candidate_sha256": sha256(candidate.read_bytes()).hexdigest(),
            }
            (root / "r1full_1280.json").write_text(json.dumps(record), encoding="utf-8")
            got, rows = verify_candidate(root, "r1full_1280", {"checkpoint_sha256": "abc", "scope": "test"})
            self.assertEqual(got["channel"], "r1full_1280")
            self.assertEqual(rows, {"x": []})
            with self.assertRaises(ValueError):
                verify_candidate(root, "r1full_1280", {"checkpoint_sha256": "wrong"})

    def test_synthetic_f2_fusion_dispatch_uses_separate_old_and_new_banks(self):
        recipe = registration()
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        fake = SimpleNamespace(fuse=lambda rows, iou, ws: (rows, iou, ws), submit=lambda x, cutoff: x)
        with patch.dict(sys.modules, {"postproc_eval": fake}):
            for variant, expected_len in (("F2-replace", 12), ("F2-add", 16)):
                selected = recipe["variants"][variant]["members"]
                old = {row["channel"]: {"im": [row["channel"]]} for row in selected
                       if row.get("source") != "r1_full"}
                new = {candidate_id(row): {"im": [candidate_id(row)]} for row in selected
                       if row.get("source") == "r1_full"}
                inputs, weights = ordered_member_inputs(selected, "im", new, old)
                self.assertEqual(len(inputs), expected_len)
                self.assertEqual([rows[0] for rows in inputs if rows[0].startswith("r1full_")], [
                    "r1full_1280", "r1full_1280_flip", "r1full_1536", "r1full_tiles_2x2",
                ])
                self.assertEqual(weights, [row["weight"] for row in selected])
                fused, iou, used_weights = fuse_member_rows(selected, "im", new, old)
                self.assertEqual(iou, 0.75)
                self.assertEqual(used_weights, weights)
                self.assertEqual(fused, inputs)

    def test_synthetic_archive_id_validation(self):
        ids = ["visible/a.jpg", "visible/b.png"]
        validate_test_ids(ids, ids, expected_count=2)
        with self.assertRaises(ValueError):
            validate_test_ids(ids, ["visible/a.jpg", "visible/c.png"], expected_count=2)
        with self.assertRaises(ValueError):
            validate_test_ids(ids, ids[:1], expected_count=2)

    def test_checkpoint_must_match_complete_training_marker(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "mmd-r7-r1-full-test-train"
            weights = run / "weights"
            weights.mkdir(parents=True)
            checkpoint = weights / "last.pt"
            checkpoint.write_bytes(b"checkpoint bytes")
            record = {
                "run": run.name, "planned_epochs": 150, "completed_epochs": 150,
                "train_images": 2000, "health_images": 600, "modality": "rgb",
                "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            }
            (run / "bt_complete.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(completed_checkpoint(checkpoint)[0], record["checkpoint_sha256"])
            record["completed_epochs"] = 149
            (run / "bt_complete.json").write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                completed_checkpoint(checkpoint)

    def test_collector_receives_r1_full_channel_model(self):
        import r4b_collect_candidates as r4b
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = make_complete_checkpoint(root)
            seen = []
            def collect_channel(scope, name, dataset, output, device, stop_file, recipe):
                seen.append((name, recipe["channels"][name].model, r4b.WEIGHTS["r1_full"][0]))

            fake_torch = ModuleType("torch")
            fake_torch.cuda = type("Cuda", (), {
                "device_count": staticmethod(lambda: 1),
                "get_device_properties": staticmethod(lambda _: type("Properties", (), {
                    "name": "synthetic GPU", "total_memory": 1,
                })()),
            })()
            fake_ultralytics = ModuleType("ultralytics")
            fake_ultralytics.__file__ = str(Path(f2.__file__).resolve().parent / "ultralytics" / "__init__.py")
            cache = root / "cache"
            with patch.object(f2, "inputs", return_value=([], "list-hash")), \
                    patch.object(r4b, "collect_channel", side_effect=collect_channel), \
                    patch.dict(sys.modules, {"torch": fake_torch, "ultralytics": fake_ultralytics}):
                f2.collect("test", checkpoint, cache, dataset=root / "Test1000", device="0")
            self.assertEqual([item[0] for item in seen], [row["cache_id"] for row in new_channels(registration())])
            self.assertTrue(all(item[1] == "r1_full" for item in seen))
            self.assertTrue(all(item[2] == checkpoint for item in seen))
            self.assertNotIn("r1_full", r4b.WEIGHTS)

    def test_synthetic_test1000_pack_verify_for_both_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = make_complete_checkpoint(root)
            dataset = root / "Test1000"
            visible, infrared, depth = (dataset / name for name in ("visible", "infrared", "depth"))
            for folder in (visible, infrared, depth):
                folder.mkdir(parents=True)
            stems = [f"image{i:04d}" for i in range(1000)]
            ids = [f"visible/{stem}.png" for stem in stems]
            for stem in stems:
                for folder in (visible, infrared, depth):
                    (folder / f"{stem}.png").write_bytes(b"")
            test_zip = root / "official-test.zip"
            with ZipFile(test_zip, "w") as archive:
                for name in ids:
                    archive.writestr(name, b"")

            images, image_hash = f2.inputs("test", dataset)
            old_root = root / "old-candidates"
            plan = registration()
            old_rows = [row for row in plan["variants"]["F2-add"]["members"]
                        if row.get("source") != "r1_full"]
            for row in old_rows:
                name = row["channel"]
                meta = f2._f1_expected(name, "test", images, image_hash)
                save_synthetic_cache(old_root, name, meta, stems, tiled=bool(row["grid"]))

            new_root = root / "new-candidates"
            checkpoint_hash, _ = completed_checkpoint(checkpoint)
            runtime_hash = f2._runtime_recipe()["runtime_sha256"]
            for row in new_channels(plan):
                name = candidate_id(row)
                meta = f2._new_expected(checkpoint, checkpoint_hash, "test", row,
                                        len(images), image_hash, runtime_hash)
                save_synthetic_cache(new_root, name, meta, stems, tiled=bool(row["grid"]))

            with self.subTest("actual WBF and ZIP writer"):
                for variant in ("F2-replace", "F2-add"):
                    output = root / f"result-{variant}"
                    manifest = f2.pack_test1000(
                        checkpoint, old_root, new_root, dataset, test_zip, variant, output,
                    )
                    self.assertEqual(manifest["images"], 1000)
                    self.assertEqual(len(manifest["members"]), len(plan["variants"][variant]["members"]))
                    checked = f2.verify_test1000(output, test_zip, old_root, new_root, checkpoint, dataset)
                    self.assertEqual(checked["archive_sha256"], manifest["archive_sha256"])

                # A member sidecar mutation must stop independent verification.
                sidecar = new_root / "r1full_1280.json"
                original = sidecar.read_text(encoding="utf-8")
                changed = json.loads(original)
                changed["checkpoint_sha256"] = "tampered"
                sidecar.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(ValueError):
                    f2.verify_test1000(root / "result-F2-replace", test_zip, old_root, new_root,
                                       checkpoint, dataset)

    def test_synthetic_h600_score_entry_uses_historical_f1_and_new_cache(self):
        from e05_competition_eval import Box
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = make_complete_checkpoint(root)
            dataset = root / "Train2000"
            images = []
            for stem in ("health-a", "health-b"):
                image = dataset / "visible" / f"{stem}.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b"")
                label = dataset / "labels" / f"{stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("", encoding="utf-8")
                images.append(image)
            image_hash = "synthetic-h600-image-list"
            checkpoint_hash, _ = completed_checkpoint(checkpoint)
            runtime_hash = f2._runtime_recipe()["runtime_sha256"]
            cache_root = root / "h600-candidates"
            plan = registration()
            for row in new_channels(plan):
                name = candidate_id(row)
                meta = f2._new_expected(checkpoint, checkpoint_hash, "holdout", row,
                                        len(images), image_hash, runtime_hash)
                save_synthetic_cache(cache_root, name, meta, [p.stem for p in images],
                                     tiled=bool(row["grid"]))

            old_rows = [row for row in plan["variants"]["F2-add"]["members"]
                        if row.get("source") != "r1_full"]
            historical = {row["channel"]: {
                image.stem: [Box(0, (0.5, 0.5, 0.2, 0.2), 0.9)] for image in images
            } for row in old_rows}
            historical_module = ModuleType("r5a_f1_replacement")
            historical_module.frozen_state = lambda: (None, None, None, None)
            historical_module.historical_inputs = lambda *args: (historical, {})
            with patch.object(f2, "inputs", return_value=(images, image_hash)), \
                    patch.dict(sys.modules, {"r5a_f1_replacement": historical_module}):
                result = f2.score_h600(checkpoint, cache_root, dataset, root / "score")
            self.assertEqual(set(result), {"F1", "F2-replace", "F2-add"})
            report = json.loads((root / "score" / "h600_diagnostic_only.json").read_text())
            self.assertIn("trained_on", report)
            self.assertEqual(set(report["variants"]), {"F1", "F2-replace", "F2-add"})


if __name__ == "__main__":
    unittest.main()
