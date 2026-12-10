"""Small CPU-only storage/provenance contract checks; no detector or CUDA import."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from research.heterogeneous_kd import cache


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _dataset() -> dict:
    return {
        "split": "Train1400",
        "manifest_sha256": cache.TRAIN_MANIFEST_SHA256,
        "annotation_sha256": cache.TRAIN_MANIFEST_SHA256,
        "canonical_annotation_records_sha256": _sha("annotation-set"),
        "class_order": cache.CLASSES,
        "images": [{"index": i, "image_id": 500 + i, "file_name": f"image-{i}.png",
                    "width": 1920, "height": 1080, "image_sha256": None,
                    "annotation_sha256": _sha(f"ann-{i}"), "annotation_count": 1,
                    "view_sha256": None} for i in range(4)],
    }


def _provenance(teacher_id: str) -> dict:
    asset = cache.ASSETS[teacher_id]
    record = {
        "asset_id": asset["asset_id"], "checkpoint_sha256": asset["checkpoint_sha256"],
        "checkpoint_selection": asset["checkpoint_selection"], "weight_state": asset["weight_state"],
        "loaded_state_sha256": asset.get("loaded_ema_sha256", asset.get("ema_tensor_sha256", _sha("lt-state"))),
        "response_field": asset["response_field"], "response_semantics": asset["response_semantics"],
        "artifact_hashes_verified": True,
        "model_loader": {"C4": "research.r43_production.native_runtime.load_model",
                         "ECDet": "pinned EdgeCrafter YAMLConfig model + final.pth ema.module strict load",
                         "LT": "lightly_train.task_model_helpers.load_model"}[teacher_id],
        "model_loader_sha256": asset[{"C4": "runtime_sha256", "ECDet": "source_archive_sha256",
                                      "LT": "loader_module_sha256"}[teacher_id]],
        "resolved_config_files": [{"path": "fixture.yml", "sha256": _sha("fixture")}],
    }
    for key in ("source_archive_sha256", "config_sha256", "runtime_sha256",
                "export_runtime_sha256", "loader_module_sha256", "lightly_train_version",
                "source_commit", "raw_loss_guard_patch_id", "raw_loss_guard_criterion_sha256"):
        if key in asset:
            record[key] = asset[key]
    return record


def _rows(count: int, value: float) -> dict[str, np.ndarray]:
    return {
        "class_logits": np.full((count, 300, 12), value, dtype=np.float32),
        "boxes_cxcywh": np.broadcast_to(np.array([.5, .5, .2, .2], np.float32),
                                         (count, 300, 4)).copy(),
        "query_ids": np.broadcast_to(np.arange(300, dtype=np.int16), (count, 300)).copy(),
    }


def _processed(dataset: dict, first: int, stop: int) -> list[dict]:
    rows = []
    for base in dataset["images"][first:stop]:
        rows.append({**base, "image_sha256": _sha("raw-" + base["file_name"]),
                     "view_sha256": _sha("view-" + base["file_name"])})
    return rows


def _build(path: Path, teacher_id: str, dataset: dict, value: float) -> cache.TeacherCache:
    writer = cache.CacheWriter(path, teacher_id, dataset, shard_size=2,
                               provenance=_provenance(teacher_id))
    while writer.completed_image_count() < 4:
        first = writer.completed_image_count()
        stop = first + 2
        writer.append_shard(first, _rows(2, value), _processed(dataset, first, stop))
    writer.finalize({"status": "synthetic_cpu_contract", "device": "cpu"})
    return cache.TeacherCache(path)


class CacheTests(unittest.TestCase):
    def test_stream_resume_full_response_and_pair_identity(self):
        with patch_count(4), tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _dataset()
            c4_path, ecdet_path = tmp_path / "C4", tmp_path / "ECDet"
            c4 = _build(c4_path, "C4", dataset, 0.0)
            # A copied C4 response shard cannot be adopted under the ECDet identity.
            shutil.copy2(c4_path / "shard-0000-0001.npz", tmp_path / "bad-copy.npz")
            writer_bad = cache.CacheWriter(tmp_path / "ECDet-bad", "ECDet", dataset, shard_size=2,
                                           provenance=_provenance("ECDet"))
            shutil.copy2(tmp_path / "bad-copy.npz", writer_bad.root / "shard-0000-0001.npz")
            with self.assertRaisesRegex(ValueError, "binding"):
                writer_bad.append_shard(0, _rows(2, 1.0), _processed(dataset, 0, 2))

            ecdet = _build(ecdet_path, "ECDet", dataset, 0.1)
            pair = cache.validate_joint([c4, ecdet], required_ids={"C4", "ECDet"})
            self.assertEqual(len(pair), 2)
            sample = c4.get("image-0.png")
            self.assertEqual(sample["logits"].shape, (300, 12))
            self.assertEqual(sample["boxes"].shape, (300, 4))
            self.assertEqual(sample["query_ids"].tolist(), list(range(300)))
            self.assertEqual(sample["rgb_sha256"], ecdet.get("image-0.png")["rgb_sha256"])
            self.assertEqual(sample["response_semantics"], cache.ASSETS["C4"]["response_semantics"])
            with self.assertRaisesRegex(ValueError, "distinct"):
                cache.validate_joint([c4, c4])

    def test_native_unclamped_boxes_stored_raw_and_clipped_on_read(self):
        with patch_count(4), tempfile.TemporaryDirectory() as tmp:
            dataset = _dataset()
            writer = cache.CacheWriter(Path(tmp) / "C4", "C4", dataset, shard_size=2,
                                       provenance=_provenance("C4"))
            rows = _rows(2, 0.0)
            rows["boxes_cxcywh"][0, 0] = np.array([.5, -.094, .3, .2], np.float32)  # measured C4 overshoot
            rows["class_logits"][1] = np.arange(300, dtype=np.float32)[:, None] / 100
            rows["boxes_cxcywh"][1, 5] = np.array([.4, .4, .175, -.151], np.float32)  # measured inverted row
            writer.append_shard(0, rows, _processed(dataset, 0, 2))
            writer.append_shard(2, _rows(2, 0.0), _processed(dataset, 2, 4))
            writer.finalize({"status": "synthetic_cpu_contract", "device": "cpu"})
            reader = cache.TeacherCache(Path(tmp) / "C4")
            got = reader.get("image-0.png")["boxes"]
            self.assertAlmostEqual(float(got[0, 1]), 0.0)  # clipped at read: y1 = -.094-.1 -> 0
            self.assertTrue(np.all((got >= 0) & (got <= 1)))
            sample = reader.get("image-1.png")
            ids = np.delete(np.arange(300), 5)
            self.assertEqual(sample["boxes"].shape, (299, 4))
            np.testing.assert_array_equal(sample["query_ids"], ids)
            np.testing.assert_array_equal(sample["logits"], np.repeat((ids.astype(np.float32) / 100)[:, None], 12, axis=1))
            self.assertFalse(sample["valid_query_mask"][5])
            # The original inverted row and all 300 responses are still stored unchanged.
            with np.load(reader.root / "shard-0000-0001.npz") as raw:
                np.testing.assert_array_equal(raw["boxes_cxcywh"], rows["boxes_cxcywh"])
                np.testing.assert_array_equal(raw["class_logits"], rows["class_logits"])

    def test_orphan_shard_recovery_requires_asset_binding(self):
        with patch_count(4), tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset = _dataset()
            path = tmp_path / "partial"
            writer = cache.CacheWriter(path, "C4", dataset, shard_size=2, provenance=_provenance("C4"))
            writer.append_shard(0, _rows(2, 0.0), _processed(dataset, 0, 2))
            manifest_path = path / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["shards"] = []  # simulate atomic shard rename before ledger update
            manifest["dataset"]["images"] = dataset["images"]
            manifest_path.write_text(json.dumps(manifest))
            resumed = cache.CacheWriter(path, "C4", dataset, shard_size=2, provenance=_provenance("C4"))
            resumed.append_shard(0, _rows(2, 0.0), _processed(dataset, 0, 2))
            self.assertEqual(resumed.completed_image_count(), 2)


class patch_count:
    def __init__(self, count):
        self.count = count
    def __enter__(self):
        self.original = cache.TRAIN_IMAGE_COUNT
        cache.TRAIN_IMAGE_COUNT = self.count
    def __exit__(self, *_):
        cache.TRAIN_IMAGE_COUNT = self.original


if __name__ == "__main__":
    unittest.main()

