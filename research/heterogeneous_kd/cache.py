"""Provenance-bound, resumable cache format for full Train1400 responses.

The teacher identity is selected from a closed registry. A caller cannot turn
an arbitrary NPZ into a family by supplying a name. Cache tensors retain the
model's complete raw ``[300, 12]`` response and native query identity; the
reader converts normalized cxcywh boxes to clipped normalized xyxy only at the
training boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

import numpy as np


CLASSES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
           "ball", "light", "garbage can", "uav", "tricycle"]
TRAIN_MANIFEST_SHA256 = "c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"
TRAIN_IMAGE_COUNT = 1400
QUERY_COUNT = 300
CLASS_COUNT = 12
SCHEMA = "mmd-full-teacher-response-cache-v1"

# These identities are the only identities accepted by a production reader.
# The C4 and LT records are retained for the frozen alternate pair. ECDet-X is
# the primary pair selected on 2026-12-10. Field semantics deliberately differ.
ASSETS: dict[str, dict[str, Any]] = {
    "C4": {
        "asset_id": "C4-DEIM-D-FINE-X-Final100-EMA",
        "family": "DEIM-D-FINE-X",
        "model": "DEIM-D-FINE-X HGNetv2-B5, 12 classes",
        "checkpoint_sha256": "ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c",
        "checkpoint_selection": "fixed Final100",
        "weight_state": "ema.module",
        "ema_updates": 8786,
        "loaded_ema_sha256": "a9c0bdfaa3d76d4059d7c967170564d7d56239aa1ea55ea3a2e8be627a4964ea",
        "config_sha256": "326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d",
        "source_archive_sha256": "dd55f0a9f15cae0d72c0a65ac0a370ef652099b51fd52beba477c664c68223b5",
        "runtime_sha256": "007175240c0d2949bc8a9450002f6ced6f0a960212ead71a886bd04b06a746d7",
        "response_field": "configured pred_logits",
        "response_semantics": "raw configured sigmoid classification logits including the C4 LQE output path; not calibrated against other families",
        "box_field": "pred_boxes normalized cxcywh, raw query order",
        "normalization": "unit-range RGB",
        "precision": "FP32",
    },
    "ECDet": {
        "asset_id": "ECDet-X-Final50-EMA",
        "family": "ECDet-X",
        "model": "ECDet-X EdgeCrafter, RGB-only, 12 classes",
        "checkpoint_sha256": "3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b",
        "checkpoint_selection": "fixed continuous Final50; no Best reload",
        "weight_state": "ema.module",
        "last_epoch": 49,
        "ema_updates": 35000,
        "ema_tensor_sha256": "12c676fbce504041d27ac1698cd7c58d3fbd0c0bb1a18ce7341589dda3fdf21a",
        "source_commit": "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23",
        "source_archive_sha256": "a993e375964d476c61cddd81e5ac6cfe233b2b75b6b86a98d97ce4e50cc8606a",
        "config_sha256": "463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0",
        "raw_loss_guard_patch_id": "ecdet-fp32-criterion-and-raw-loss-fail-closed-v2",
        "raw_loss_guard_criterion_sha256": "561e20b547f88937a875cd4553e517b20fbd558a826b7c0bf0edaa42af0d3e26",
        "response_field": "pred_logits",
        "response_semantics": "raw per-class focal logits; model uses sigmoid classification; no separate objectness or quality multiplier is applied to pred_logits; not calibrated against other families",
        "box_field": "pred_boxes normalized cxcywh, raw query order",
        "normalization": "ImageNet RGB mean/std",
        "precision": "BF16 autocast forward, outputs promoted to FP32",
    },
    "LT": {
        "asset_id": "LT-DETR-Final72-EMA",
        "family": "LT-DETR",
        "model": "LT-DETR ConvNeXt Large fixed Final72",
        "checkpoint_sha256": "348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe",
        "checkpoint_selection": "fixed Final72",
        "weight_state": "native exported EMA",
        "final_step": 6300,
        "export_runtime_sha256": "2b9dff0264ad87b6ddac2d6e5fb560d0105b34346481743ff9ee5c3cb5d371b8",
        "loader_module_sha256": "af1599b946ce2e95709015c067547b2fb6240d99c2c5a928c3fec192500d1885",
        "lightly_train_version": "0.18.0",
        "response_field": "raw.logits",
        "response_semantics": "raw sigmoid classification logits; no separate quality or FDR response is retained; not calibrated against other families",
        "box_field": "raw.boxes normalized cxcywh, raw query order",
        "normalization": "model.image_normalize mean/std",
        "precision": "FP32",
    },
}

ALLOWED_PAIRS = {
    frozenset({"C4", "ECDet"}),
    frozenset({"LT", "C4"}),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256_bytes(raw)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _expected_arrays(rows: dict[str, np.ndarray], names: list[str], records: list[dict]) -> None:
    if set(rows) != {"class_logits", "boxes_cxcywh", "query_ids"}:
        raise ValueError("A shard must retain complete logits, boxes and native query IDs")
    n = len(names)
    logits = np.asarray(rows["class_logits"])
    boxes = np.asarray(rows["boxes_cxcywh"])
    query_ids = np.asarray(rows["query_ids"])
    if logits.shape != (n, QUERY_COUNT, CLASS_COUNT) or logits.dtype != np.float32:
        raise ValueError(f"Expected float32 complete [N,300,12] logits, got {logits.shape}/{logits.dtype}")
    if boxes.shape != (n, QUERY_COUNT, 4) or boxes.dtype != np.float32:
        raise ValueError(f"Expected float32 [N,300,4] boxes, got {boxes.shape}/{boxes.dtype}")
    if query_ids.shape != (n, QUERY_COUNT) or query_ids.dtype != np.int16:
        raise ValueError(f"Expected int16 [N,300] query ordinals, got {query_ids.shape}/{query_ids.dtype}")
    if not np.isfinite(logits).all() or not np.isfinite(boxes).all():
        raise ValueError("Non-finite teacher logits or boxes")
    # The cache stores the native raw response unmodified. Native DEIM/ECDet boxes are not clamped
    # or ordered (measured on tx: C4 cy=-0.094; one C4 query with h=-0.151, score 0.012, in the first
    # 16 images), so no range/sign policy is applied at write time. The reader clips to the image and
    # still rejects degenerate boxes (_cxcywh_to_clipped_xyxy); how to treat such rows is a matching
    # contract decision made after the full-cache audit, not a storage decision.
    expected_ids = np.broadcast_to(np.arange(QUERY_COUNT, dtype=np.int16), query_ids.shape)
    if not np.array_equal(query_ids, expected_ids):
        raise ValueError("Query IDs are not the raw native query ordinals 0..299")
    if n != len(records) or names != [record["file_name"] for record in records]:
        raise ValueError("Shard image order differs from the frozen Train1400 manifest")


def write_shard(path: Path, names: list[str], records: list[dict],
                rows: dict[str, np.ndarray], *, asset_binding_sha256: str,
                processed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Atomically write one contiguous image shard and return its receipt."""
    if not names or len(set(names)) != len(names):
        raise ValueError("Shard image names must be non-empty and unique")
    if not _is_sha256(asset_binding_sha256):
        raise ValueError("Shard is missing frozen teacher asset binding")
    if len(processed_records) != len(records):
        raise ValueError("Processed shard identity count mismatch")
    _expected_arrays(rows, names, records)
    if path.exists():
        raise FileExistsError(f"Refusing to replace existing shard: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream,
                                class_logits=np.asarray(rows["class_logits"], dtype=np.float32),
                                boxes_cxcywh=np.asarray(rows["boxes_cxcywh"], dtype=np.float32),
                                query_ids=np.asarray(rows["query_ids"], dtype=np.int16),
                                image_names=np.asarray(names, dtype="U256"),
                                image_ids=np.asarray([x["image_id"] for x in records], dtype=np.int64),
                                image_sha256=np.asarray([x["image_sha256"] for x in processed_records], dtype="U64"),
                                annotation_sha256=np.asarray([x["annotation_sha256"] for x in processed_records], dtype="U64"),
                                view_sha256=np.asarray([x["view_sha256"] for x in processed_records], dtype="U64"),
                                asset_binding_sha256=np.asarray(asset_binding_sha256, dtype="U64"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return {"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
            "first_index": records[0]["index"], "image_count": len(names),
            "file_names": names, "asset_binding_sha256": asset_binding_sha256}


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def _asset_binding_sha256(teacher_id: str, provenance: dict[str, Any]) -> str:
    return canonical_json_sha256({"teacher_id": teacher_id, "teacher": ASSETS[teacher_id],
                                  "provenance": provenance})


class CacheWriter:
    """Append immutable contiguous shards; safe to resume after any completed shard."""

    def __init__(self, root: Path, teacher_id: str, dataset: dict[str, Any], *,
                 shard_size: int = 16, provenance: dict[str, Any] | None = None):
        if teacher_id not in ASSETS:
            raise ValueError(f"Unsupported teacher asset ID: {teacher_id}")
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        _validate_dataset(dataset)
        _validate_provenance(teacher_id, provenance or {})
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.teacher_id = teacher_id
        self.dataset = dataset
        self.shard_size = shard_size
        self.path = self.root / "manifest.json"
        self.provenance = provenance or {}
        self.binding_sha256 = _asset_binding_sha256(teacher_id, self.provenance)
        self._expected_base = {
            "schema": SCHEMA,
            "status": "building",
            "teacher_id": teacher_id,
            "teacher": ASSETS[teacher_id],
            "dataset": dataset,
            "view_contract": _view_contract(),
            "response": _response_contract(teacher_id),
            "shard_size": shard_size,
            "provenance": provenance,
            "shards": [],
        }
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            for key, value in self._expected_base.items():
                if key in {"shards", "dataset"}:
                    continue
                if saved.get(key) != value:
                    raise ValueError(f"Existing cache cannot resume: manifest {key} differs")
            if saved.get("status") not in {"building", "complete"}:
                raise ValueError(f"Unknown existing cache state: {saved.get('status')}")
            _validate_dataset_resume(saved.get("dataset"), dataset)
            self.manifest = saved
            self.dataset = saved["dataset"]
            self._expected_base["dataset"] = self.dataset
            self._verify_manifest_shards()
        else:
            existing = [p for p in self.root.iterdir() if p.name != "manifest.json"]
            if existing:
                raise FileExistsError(f"Cache directory has untracked contents: {existing[:3]}")
            self.manifest = dict(self._expected_base)
            self.manifest["created_utc"] = _utc_now()
            _atomic_json(self.path, self.manifest)

    def _verify_manifest_shards(self) -> None:
        next_index = 0
        for shard in self.manifest.get("shards", []):
            if shard.get("first_index") != next_index:
                raise ValueError("Existing shard ledger is not a contiguous Train1400 prefix")
            rel = shard.get("file")
            if not isinstance(rel, str) or Path(rel).name != rel:
                raise ValueError("Unsafe shard filename in manifest")
            path = self.root / rel
            if not path.is_file() or sha256_file(path) != shard.get("sha256"):
                raise ValueError(f"Existing shard SHA mismatch: {rel}")
            start = shard["first_index"]
            stop = start + shard["image_count"]
            expected_records = self.dataset["images"][start:stop]
            expected_names = [row["file_name"] for row in expected_records]
            if shard.get("file_names") != expected_names:
                raise ValueError(f"Existing shard identity mismatch: {rel}")
            _load_shard(path, expected_names, expected_records, self.binding_sha256)
            next_index = stop
        if next_index > TRAIN_IMAGE_COUNT:
            raise ValueError("Existing cache has more than 1400 images")

    def completed_image_count(self) -> int:
        return sum(x["image_count"] for x in self.manifest["shards"])

    def has_shard(self, first_index: int, image_count: int) -> bool:
        return any(x["first_index"] == first_index and x["image_count"] == image_count
                   for x in self.manifest["shards"])

    def append_shard(self, first_index: int, rows: dict[str, np.ndarray],
                     processed_records: list[dict[str, Any]]) -> dict[str, Any]:
        if self.manifest["status"] != "building":
            raise RuntimeError("Cannot append to a completed cache")
        if first_index != self.completed_image_count():
            raise ValueError("Shards must be appended in frozen Train1400 order")
        stop = min(first_index + self.shard_size, TRAIN_IMAGE_COUNT)
        records = self.dataset["images"][first_index:stop]
        if len(processed_records) != len(records):
            raise ValueError("Processed shard must provide identity for every image")
        for base, processed in zip(records, processed_records):
            for field in ("index", "image_id", "file_name", "width", "height",
                          "annotation_sha256", "annotation_count"):
                if base[field] != processed[field]:
                    raise ValueError(f"Processed Train1400 record changed {field}: {base['file_name']}")
            if not _is_sha256(processed.get("image_sha256")) or not _is_sha256(processed.get("view_sha256")):
                raise ValueError(f"Processed image lacks raw/view SHA256: {base['file_name']}")
        names = [x["file_name"] for x in records]
        if len(names) != self.shard_size and stop != TRAIN_IMAGE_COUNT:
            raise ValueError("Incomplete non-final shard")
        path = self.root / f"shard-{first_index:04d}-{stop - 1:04d}.npz"
        if path.exists():
            # A crash may happen after atomic shard rename and before the
            # manifest update. Recover only the exact next contiguous shard,
            # after revalidating all image/view/annotation identity and arrays.
            recovered = _load_shard(path, names, processed_records, self.binding_sha256)
            receipt = {"file": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                       "first_index": first_index, "image_count": len(names), "file_names": names,
                       "asset_binding_sha256": self.binding_sha256,
                       "recovered_after_manifest_gap": True}
            del recovered
        else:
            receipt = write_shard(path, names, records, rows,
                                  asset_binding_sha256=self.binding_sha256,
                                  processed_records=processed_records)
        self.manifest["dataset"]["images"][first_index:stop] = processed_records
        self.dataset = self.manifest["dataset"]
        self.manifest["shards"].append(receipt)
        self.manifest["updated_utc"] = _utc_now()
        _atomic_json(self.path, self.manifest)
        return receipt

    def finalize(self, execution: dict[str, Any]) -> dict[str, Any]:
        if self.manifest["status"] == "complete":
            return self.manifest
        if self.completed_image_count() != TRAIN_IMAGE_COUNT:
            raise ValueError(f"Cannot complete cache with {self.completed_image_count()}/{TRAIN_IMAGE_COUNT} images")
        if any(not _is_sha256(row.get(field)) for row in self.dataset["images"]
               for field in ("image_sha256", "view_sha256")):
            raise ValueError("Cannot complete cache with missing raw image or canonical view hashes")
        self._verify_manifest_shards()
        self.manifest["execution"] = execution
        self.manifest["status"] = "complete"
        self.manifest["completed_utc"] = _utc_now()
        _atomic_json(self.path, self.manifest)
        return self.manifest


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _view_contract() -> dict[str, Any]:
    return {
        "id": "pil-rgb-torchvision-bilinear-square1024-v1",
        "decode": "PIL Image.open -> convert RGB",
        "resize": "torchvision.transforms.functional.resize([1024,1024], bilinear)",
        "canonical_representation": "uint8 HWC RGB; SHA256 over contiguous bytes",
        "model_input_base": "canonical uint8 converted to float32 CHW / 255",
        "geometric_augmentation": "none",
        "views_per_image": 1,
    }


def _response_contract(teacher_id: str) -> dict[str, Any]:
    return {
        "fields": ["class_logits", "boxes_cxcywh", "query_ids"],
        "response_field": ASSETS[teacher_id]["response_field"],
        "response_semantics": ASSETS[teacher_id]["response_semantics"],
        "box_field": ASSETS[teacher_id]["box_field"],
        "logit_shape_per_image": [QUERY_COUNT, CLASS_COUNT],
        "box_shape_per_image": [QUERY_COUNT, 4],
        "query_count": QUERY_COUNT,
        "query_ids": "ordinal 0..299 in raw native model output order",
        "coordinate_contract": "normalized cxcywh relative to the square 1024 view; no letterbox or crop",
        "class_order": CLASSES,
        "quality_response_present": False,
        "native_distribution_response_present": False,
        "normalization": ASSETS[teacher_id]["normalization"],
        "precision": ASSETS[teacher_id]["precision"],
    }


def _validate_provenance(teacher_id: str, provenance: dict[str, Any]) -> None:
    asset = ASSETS[teacher_id]
    required = {"asset_id", "checkpoint_sha256", "checkpoint_selection", "weight_state",
                "loaded_state_sha256", "response_field", "response_semantics",
                "artifact_hashes_verified", "model_loader", "model_loader_sha256",
                "resolved_config_files"}
    if not isinstance(provenance, dict) or not required <= provenance.keys():
        raise ValueError(f"Teacher provenance is incomplete: {required - set(provenance or {})}")
    expected = {
        "asset_id": asset["asset_id"],
        "checkpoint_sha256": asset["checkpoint_sha256"],
        "checkpoint_selection": asset["checkpoint_selection"],
        "weight_state": asset["weight_state"],
        "response_field": asset["response_field"],
        "response_semantics": asset["response_semantics"],
        "artifact_hashes_verified": True,
    }
    mismatches = {key: {"actual": provenance.get(key), "expected": value}
                  for key, value in expected.items() if provenance.get(key) != value}
    for key in ("loaded_state_sha256", "model_loader_sha256"):
        if not _is_sha256(provenance.get(key)):
            mismatches[key] = {"actual": provenance.get(key), "expected": "sha256 hex"}
    if "source_archive_sha256" in asset and provenance.get("source_archive_sha256") != asset["source_archive_sha256"]:
        mismatches["source_archive_sha256"] = {"actual": provenance.get("source_archive_sha256"),
                                               "expected": asset["source_archive_sha256"]}
    if "config_sha256" in asset and provenance.get("config_sha256") != asset["config_sha256"]:
        mismatches["config_sha256"] = {"actual": provenance.get("config_sha256"),
                                      "expected": asset["config_sha256"]}
    if teacher_id == "C4":
        if (provenance.get("runtime_sha256") != asset["runtime_sha256"]
                or provenance.get("loaded_state_sha256") != asset["loaded_ema_sha256"]):
            mismatches["C4 runtime/EMA"] = {"actual": [provenance.get("runtime_sha256"),
                                                         provenance.get("loaded_state_sha256")],
                                            "expected": [asset["runtime_sha256"], asset["loaded_ema_sha256"]]}
    elif teacher_id == "ECDet":
        for key, expected_value in (("source_commit", asset["source_commit"]),
                                    ("raw_loss_guard_patch_id", asset["raw_loss_guard_patch_id"]),
                                    ("raw_loss_guard_criterion_sha256", asset["raw_loss_guard_criterion_sha256"]),
                                    ("loaded_state_sha256", asset["ema_tensor_sha256"])):
            if provenance.get(key) != expected_value:
                mismatches[key] = {"actual": provenance.get(key), "expected": expected_value}
    elif teacher_id == "LT":
        for key, expected_value in (("export_runtime_sha256", asset["export_runtime_sha256"]),
                                    ("loader_module_sha256", asset["loader_module_sha256"]),
                                    ("lightly_train_version", asset["lightly_train_version"])):
            if provenance.get(key) != expected_value:
                mismatches[key] = {"actual": provenance.get(key), "expected": expected_value}
    files = provenance.get("resolved_config_files")
    if not isinstance(files, list) or not files:
        mismatches["resolved_config_files"] = {"actual": files, "expected": "non-empty pinned file hash list"}
    elif any(not isinstance(row, dict) or not isinstance(row.get("path"), str)
             or not _is_sha256(row.get("sha256")) for row in files):
        mismatches["resolved_config_files"] = {"actual": files, "expected": "relative path and SHA256 rows"}
    if mismatches:
        raise ValueError(f"Teacher provenance does not match registered asset {teacher_id}: {mismatches}")


def _validate_dataset(dataset: dict[str, Any]) -> None:
    required = {"split", "manifest_sha256", "annotation_sha256", "class_order", "images"}
    if not required <= dataset.keys():
        raise ValueError(f"Incomplete Train1400 dataset contract: {required - dataset.keys()}")
    if dataset["split"] != "Train1400" or dataset["manifest_sha256"] != TRAIN_MANIFEST_SHA256:
        raise ValueError("Only the pinned Train1400 manifest is accepted")
    if dataset["annotation_sha256"] != TRAIN_MANIFEST_SHA256:
        raise ValueError("Training annotation identity must equal the pinned Train1400 annotation file SHA")
    if dataset["class_order"] != CLASSES:
        raise ValueError("Train1400 class order differs from the fixed twelve-class contract")
    images = dataset["images"]
    if len(images) != TRAIN_IMAGE_COUNT:
        raise ValueError(f"Expected exactly {TRAIN_IMAGE_COUNT} Train1400 records")
    names = [row.get("file_name") for row in images]
    ids = [row.get("image_id") for row in images]
    if (any(not isinstance(x, str) or Path(x).name != x for x in names)
            or len(set(names)) != TRAIN_IMAGE_COUNT
            or any(not isinstance(x, int) for x in ids)
            or len(set(ids)) != TRAIN_IMAGE_COUNT):
        raise ValueError("Train1400 filenames and image IDs must be safe and unique")
    for index, row in enumerate(images):
        if row.get("index") != index:
            raise ValueError("Train1400 manifest order/index mismatch")
        for field in ("image_sha256", "annotation_sha256", "view_sha256"):
            value = row.get(field)
            if field == "annotation_sha256" and not _is_sha256(value):
                raise ValueError(f"Missing per-image {field}: {row.get('file_name')}")
            if field != "annotation_sha256" and value is not None and not _is_sha256(value):
                raise ValueError(f"Invalid per-image {field}: {row.get('file_name')}")
        if row.get("width", 0) < 1 or row.get("height", 0) < 1:
            raise ValueError(f"Invalid image dimensions for {row.get('file_name')}")


def _validate_dataset_resume(saved: dict[str, Any], current: dict[str, Any]) -> None:
    _validate_dataset(saved)
    _validate_dataset(current)
    for key in ("split", "manifest_sha256", "annotation_sha256", "class_order"):
        if saved.get(key) != current.get(key):
            raise ValueError(f"Cannot resume cache with different dataset {key}")
    if len(saved["images"]) != len(current["images"]):
        raise ValueError("Cannot resume cache with different Train1400 image coverage")
    mutable_hashes = {"image_sha256", "view_sha256"}
    for old, new in zip(saved["images"], current["images"]):
        for key in old:
            if key in mutable_hashes:
                if new.get(key) is not None and old.get(key) not in (None, new[key]):
                    raise ValueError(f"Cannot resume cache: changed {key} for {old['file_name']}")
            elif old.get(key) != new.get(key):
                raise ValueError(f"Cannot resume cache: changed {key} for {old['file_name']}")


def _load_shard(path: Path, names: list[str], records: list[dict],
                expected_asset_binding_sha256: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        expected_keys = {"class_logits", "boxes_cxcywh", "query_ids", "image_names",
                         "image_ids", "image_sha256", "annotation_sha256", "view_sha256",
                         "asset_binding_sha256"}
        if set(saved.files) != expected_keys:
            raise ValueError(f"Shard fields are not the complete fixed response schema: {path}")
        rows = {key: saved[key] for key in ("class_logits", "boxes_cxcywh", "query_ids")}
        if saved["image_names"].tolist() != names:
            raise ValueError(f"Shard image names differ from Train1400 manifest: {path}")
        if saved["image_ids"].tolist() != [x["image_id"] for x in records]:
            raise ValueError(f"Shard image IDs differ from Train1400 manifest: {path}")
        for key, field in (("image_sha256", "image_sha256"),
                           ("annotation_sha256", "annotation_sha256"),
                           ("view_sha256", "view_sha256")):
            if saved[key].tolist() != [x[field] for x in records]:
                raise ValueError(f"Shard {key} differs from Train1400 identity: {path}")
        binding = saved["asset_binding_sha256"].item()
        if binding != expected_asset_binding_sha256:
            raise ValueError(f"Shard teacher asset/source binding differs: {path}")
    _expected_arrays(rows, names, records)
    return rows


def _validate_complete_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cache manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "complete":
        raise ValueError("Teacher cache must have a complete recognized manifest")
    teacher_id = manifest.get("teacher_id")
    if teacher_id not in ASSETS or manifest.get("teacher") != ASSETS[teacher_id]:
        raise ValueError("Teacher asset identity is not a member of the frozen registry")
    dataset = manifest.get("dataset")
    _validate_dataset(dataset)
    if any(not _is_sha256(row.get(field)) for row in dataset["images"]
           for field in ("image_sha256", "view_sha256")):
        raise ValueError("A complete cache must bind every source image and shared input view")
    provenance = manifest.get("provenance")
    _validate_provenance(teacher_id, provenance)
    if manifest.get("view_contract") != _view_contract():
        raise ValueError("Teacher input view identity differs from the fixed shared view")
    response = manifest.get("response", {})
    if (response != _response_contract(teacher_id)):
        raise ValueError("Cache does not contain the full native response fields")
    return manifest


class TeacherCache:
    """Read one complete cache after verifying identity, coverage and every shard SHA."""

    def __init__(self, path: str | Path):
        self.root = Path(path).resolve()
        self.manifest = _validate_complete_manifest(self.root)
        self.teacher_id = self.manifest["teacher_id"]
        self.family = ASSETS[self.teacher_id]["family"]
        self.dataset = self.manifest["dataset"]
        self._records_by_name = {record["file_name"]: record for record in self.dataset["images"]}
        self._index: dict[str, tuple[Path, int]] = {}
        self._loaded_shard_path: Path | None = None
        self._loaded_shard: dict[str, np.ndarray] | None = None
        self._binding_sha256 = _asset_binding_sha256(self.teacher_id, self.manifest["provenance"])
        next_index = 0
        for shard in self.manifest["shards"]:
            if shard.get("first_index") != next_index:
                raise ValueError("Cache shards do not cover Train1400 contiguously")
            name = shard.get("file")
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError("Unsafe shard path")
            path = self.root / name
            if not path.is_file() or sha256_file(path) != shard.get("sha256"):
                raise ValueError(f"Cache shard SHA mismatch: {path}")
            start = next_index
            stop = start + shard["image_count"]
            records = self.dataset["images"][start:stop]
            names = [x["file_name"] for x in records]
            if shard.get("asset_binding_sha256") != self._binding_sha256:
                raise ValueError(f"Shard receipt does not bind the registered asset/source identity: {path}")
            _load_shard(path, names, records, self._binding_sha256)
            for row, file_name in enumerate(names):
                if file_name in self._index:
                    raise ValueError(f"Duplicate Train1400 filename in cache: {file_name}")
                self._index[file_name] = (path, row)
            next_index = stop
        if next_index != TRAIN_IMAGE_COUNT or len(self._index) != TRAIN_IMAGE_COUNT:
            raise ValueError(f"Teacher cache coverage {next_index}/{TRAIN_IMAGE_COUNT}")

    def get(self, file_name: str) -> dict[str, Any]:
        if file_name not in self._index:
            raise KeyError(f"Image is not in this Train1400 cache: {file_name}")
        path, index = self._index[file_name]
        if self._loaded_shard_path != path:
            record_start = next(x["first_index"] for x in self.manifest["shards"] if x["file"] == path.name)
            records = self.dataset["images"][record_start:record_start + next(
                x["image_count"] for x in self.manifest["shards"] if x["file"] == path.name)]
            names = [x["file_name"] for x in records]
            self._loaded_shard = _load_shard(path, names, records, self._binding_sha256)
            self._loaded_shard_path = path
        assert self._loaded_shard is not None
        record = self._records_by_name[file_name]
        boxes = _cxcywh_to_clipped_xyxy(self._loaded_shard["boxes_cxcywh"][index])
        # One read-boundary mask for audit and training. Raw 300-row shards stay intact.
        valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
        boxes = boxes[valid]
        logits = self._loaded_shard["class_logits"][index][valid].copy()
        query_ids = self._loaded_shard["query_ids"][index][valid].copy()
        sigmoid = np.empty_like(logits, dtype=np.float32)
        positive = logits >= 0
        sigmoid[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        e = np.exp(logits[~positive])
        sigmoid[~positive] = e / (1.0 + e)
        return {
            "logits": logits,
            "class_probabilities": sigmoid,
            "boxes": boxes,
            "query_ids": query_ids,
            "valid_query_mask": valid,
            "rgb_sha256": record["view_sha256"],
            "image_sha256": record["image_sha256"],
            "image_id": record["image_id"],
            "annotation_sha256": record["annotation_sha256"],
            "family": self.family,
            "teacher_id": self.teacher_id,
            "response_semantics": ASSETS[self.teacher_id]["response_semantics"],
        }


def _cxcywh_to_clipped_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32)
    cx, cy, width, height = boxes.T
    result = np.stack((cx - width / 2, cy - height / 2,
                       cx + width / 2, cy + height / 2), axis=-1)
    result[:, (0, 2)] = np.clip(result[:, (0, 2)], 0, 1)
    result[:, (1, 3)] = np.clip(result[:, (1, 3)], 0, 1)
    return result.astype(np.float32, copy=False)


def validate_joint(caches: Iterable[TeacherCache], *, required_ids: set[str] | None = None) -> list[TeacherCache]:
    caches = list(caches)
    ids = [cache.teacher_id for cache in caches]
    if len(caches) != 2 or len(set(ids)) != len(ids):
        raise ValueError("Exactly two distinct registered teacher assets are required")
    if frozenset(ids) not in ALLOWED_PAIRS:
        raise ValueError(f"Unfrozen teacher combination: {ids}")
    if required_ids is not None and set(ids) != required_ids:
        raise ValueError("Teacher cache identities differ from the frozen training pair")
    if caches[0].family == caches[1].family:
        raise ValueError("A teacher family cannot cast two votes")
    if (ASSETS[a_id := caches[0].teacher_id]["checkpoint_sha256"]
            == ASSETS[b_id := caches[1].teacher_id]["checkpoint_sha256"]):
        raise ValueError("A shared checkpoint cannot create two teacher families")
    shard_hashes = [{item["sha256"] for item in cache.manifest["shards"]} for cache in caches]
    if shard_hashes[0] & shard_hashes[1]:
        raise ValueError("Teacher caches share one or more identical response shards")
    a, b = caches
    da, db = a.dataset, b.dataset
    if (da["split"] != db["split"] or da["manifest_sha256"] != db["manifest_sha256"]
            or da["annotation_sha256"] != db["annotation_sha256"]
            or da["class_order"] != db["class_order"] or da["images"] != db["images"]
            or a.manifest["view_contract"] != b.manifest["view_contract"]):
        raise ValueError("Teacher caches do not share the same Train1400/view/annotation identity")
    for record in da["images"]:
        left, right = a.get(record["file_name"]), b.get(record["file_name"])
        if (left["rgb_sha256"] != right["rgb_sha256"]
                or left["annotation_sha256"] != right["annotation_sha256"]
                or left["image_id"] != right["image_id"]):
            raise ValueError(f"Teacher view or annotation identity differs for {record['file_name']}")
    return caches

