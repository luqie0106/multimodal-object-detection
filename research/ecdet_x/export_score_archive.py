#!/usr/bin/env python3
"""Bounded native ECDet-X H600 subset export, score, and archival handoff."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import tarfile
import time
import traceback
from typing import Any

from admission_core import (
    PROJECT_ROOT,
    VAL_ANNOTATION_SHA256,
    VAL_ANN,
    VAL_MANIFEST_SHA256,
)
from train_admission import acquire_gpu_lock, gpu_snapshot, memory_snapshot, resource_peak_snapshot
from train_admission import file_sha256 as sha256
from gpu_budget import DEFAULT_LEDGER, begin_attempt, finish_attempt


SOURCE_COMMIT = "d8752b75c9beaecfcdd0e5cd207bae3b6946ae23"
EXPECTED_WEIGHT_SHA256 = "be9c77cd4def8aadd0cc679944ba57412f363de2d44f7c6b900289e61316314c"
TOTAL_GPU_BUDGET_SECONDS = 600
MAX_EXPORT_GPU_SECONDS = 120
MAX_SUBSET_IMAGES = 8


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def verified_json(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    if expected_sha256 and sha256(path) != expected_sha256:
        raise ValueError(f"SHA mismatch for {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def check_admission_receipts(train: dict[str, Any], cpu: dict[str, Any],
                             checkpoint: Path, config: Path, source: Path,
                             source_patch: dict[str, Any]) -> dict[str, Any]:
    if train.get("status") != "passed" or cpu.get("status") != "passed":
        raise ValueError("training admission and CPU strict-load receipts must both pass")
    if train.get("weight_sha256") != EXPECTED_WEIGHT_SHA256:
        raise ValueError("training receipt does not bind the fixed official checkpoint")
    if train.get("config_sha256") != sha256(config):
        raise ValueError("training receipt config SHA differs from export config")
    replay = train.get("resume_replay", {})
    if not replay.get("paired_replay_state_and_rng_within_tolerance"):
        raise ValueError("training receipt lacks successful paired same-batch replay")
    if not replay.get("effective_optimizer_update_after_restore"):
        raise ValueError("training receipt lacks an effective restored optimizer update")
    if train.get("test1000_read") is not False:
        raise ValueError("training receipt does not affirm the Test1000 boundary")
    init = train.get("initialization", {})
    if (init.get("initialization") != "official_ecdet_x_o3652coco_nonhead"
            or init.get("strict_load") is not True
            or init.get("checkpoint_sha256") != EXPECTED_WEIGHT_SHA256):
        raise ValueError("training checkpoint was not initialized from the strict official loader")
    cpu_init = cpu.get("initialization", {})
    if (cpu.get("cuda_initialized") is not False
            or cpu_init.get("strict_load") is not True
            or cpu_init.get("checkpoint_sha256") != EXPECTED_WEIGHT_SHA256):
        raise ValueError("CPU load receipt does not prove a real strict pretrained load")
    if not checkpoint.is_file() or sha256(checkpoint) != train.get("final_checkpoint", {}).get("sha256"):
        raise ValueError("admission checkpoint SHA differs from the training receipt")
    training_patch = train.get("raw_loss_guard", {})
    criterion_path = source / "engine/edgecrafter/criterion.py"
    if (source_patch.get("status") != "passed"
            or source_patch.get("patch_id") != "ecdet-fp32-criterion-and-raw-loss-fail-closed-v2"
            or Path(source_patch.get("patched_source_root", "")).resolve() != source.resolve()
            or not criterion_path.is_file()
            or sha256(criterion_path) != source_patch.get("patched_criterion_sha256")
            or training_patch.get("patch_id") != source_patch.get("patch_id")
            or training_patch.get("criterion_sha256") != source_patch.get("patched_criterion_sha256")):
        raise ValueError("training/export source patch binding does not match the FP32 criterion source")
    contract = train.get("data_contract", {})
    if (contract.get("validation", {}).get("sha256") != VAL_ANNOTATION_SHA256
            or contract.get("h600_manifest_sha256") != VAL_MANIFEST_SHA256
            or contract.get("train_h600_overlap") != 0):
        raise ValueError("training receipt does not bind the fixed disjoint Train1400/H600 contract")
    return {
        "training_receipt_status": train["status"],
        "cpu_load_receipt_status": cpu["status"],
        "official_checkpoint_sha256": EXPECTED_WEIGHT_SHA256,
        "admission_checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(config),
        "train_annotation_sha256": contract["train"]["sha256"],
        "h600_annotation_sha256": VAL_ANNOTATION_SHA256,
        "h600_manifest_sha256": VAL_MANIFEST_SHA256,
        "train_h600_overlap": 0,
        "criterion_patch_id": source_patch["patch_id"],
        "criterion_sha256": source_patch["patched_criterion_sha256"],
        "test1000_read": False,
    }


def build_subset_annotation(annotation_path: Path, output: Path, count: int):
    if not 1 <= count <= MAX_SUBSET_IMAGES:
        raise ValueError(f"subset image count must be 1..{MAX_SUBSET_IMAGES}")
    source = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = sorted(source.get("images", []), key=lambda row: str(row["file_name"]))
    if len(images) != 600:
        raise ValueError(f"fixed H600 annotation must contain 600 images, got {len(images)}")
    selected = list(images[:count])
    nonsquare = next((row for row in images
                      if int(row["width"]) != int(row["height"])), None)
    replaced_for_projection = False
    if nonsquare is not None and not any(
            int(row["width"]) != int(row["height"]) for row in selected):
        selected[-1] = nonsquare
        selected = sorted(selected, key=lambda row: str(row["file_name"]))
        replaced_for_projection = True
    ids = {int(row["id"]) for row in selected}
    subset = {
        key: source[key]
        for key in ("info", "licenses", "categories")
        if key in source
    }
    subset["images"] = selected
    subset["annotations"] = [row for row in source.get("annotations", [])
                             if int(row["image_id"]) in ids]
    write_json(output, subset)
    return (selected, subset, {int(row["id"]): str(row["file_name"]) for row in selected},
            {"policy": "first N H600 images sorted by file_name; replace last only if needed to include one nonsquare image",
             "nonsquare_projection_image_included": nonsquare is not None,
             "replaced_final_selection_for_nonsquare": replaced_for_projection})


def make_truth(annotation: dict[str, Any], images_by_id: dict[int, dict[str, Any]],
               names_by_id: dict[int, str], Eval):
    truth: dict[str, list[Any]] = {Path(name).stem: [] for name in names_by_id.values()}
    for row in annotation["annotations"]:
        image_id = int(row["image_id"])
        image = images_by_id[image_id]
        x, y, w, h = [float(value) for value in row["bbox"]]
        iw, ih = float(image["width"]), float(image["height"])
        box = Eval.Box(int(row["category_id"]),
                       ((x + w / 2) / iw, (y + h / 2) / ih, w / iw, h / ih))
        truth[Path(names_by_id[image_id]).stem].append(box)
    return truth


def export_predictions(args, output: Path, source: Path, config: Path,
                       checkpoint: Path, train: dict[str, Any],
                       contract: dict[str, Any], subset_count: int) -> tuple[dict[str, Any], float]:
    import torch
    sys.path.insert(0, str(source))
    from engine.core import YAMLConfig

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before the shared subset export lock")
    lock_fd, lock_path = acquire_gpu_lock()
    gpu_started = time.perf_counter()
    budget_attempt = None
    budget_finished = False
    budget_after = None
    try:
        budget_before, budget_attempt = begin_attempt(
            DEFAULT_LEDGER, kind="subset_export", attempt_id=output.name)
        gpu_before = gpu_snapshot()
        memory_before = memory_snapshot()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
            raise RuntimeError("H600 subset export requires the admitted RTX 5050 SM120")
        training_gpu_seconds = float(budget_before.get("gpu_seconds_used", 0.0))
        export_cap = float(budget_attempt["allocated_seconds"])

        subset_path = output / "h600_subset_annotations.json"
        selected, subset_ann, name_by_id, selection_policy = build_subset_annotation(
            VAL_ANN, subset_path, subset_count)
        cfg = YAMLConfig(str(config), device="cuda", output_dir=str(output), resume=None, tuning=None)
        if cfg.yaml_cfg.get("num_classes") != 12 or cfg.yaml_cfg.get("eval_spatial_size") != [1024, 1024]:
            raise ValueError("export config must be the fixed RGB12 1024 model")
        cfg.yaml_cfg["val_dataloader"]["dataset"]["ann_file"] = str(subset_path)
        cfg.yaml_cfg["val_dataloader"]["num_workers"] = 0
        cfg._val_dataloader = None
        loader = cfg.val_dataloader
        if (len(loader.dataset) != subset_count or len(loader) != subset_count
                or loader.batch_size != 1):
            raise ValueError("subset validation loader does not match the deterministic H600 sample")

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        admission = payload.get("ecdet_admission", {})
        if admission.get("official_weight_sha256") != EXPECTED_WEIGHT_SHA256:
            raise ValueError("admission checkpoint metadata lost official weight identity")
        if admission.get("resume_replay", {}).get("effective_optimizer_update_after_restore") is not True:
            raise ValueError("admission checkpoint lacks a restored effective optimizer update")
        ema_state = payload.get("ema", {}).get("module")
        if not isinstance(ema_state, dict):
            raise ValueError("admission checkpoint lacks an EMA model state")
        model = cfg.model.to("cuda").eval()
        loaded = model.load_state_dict(ema_state, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise RuntimeError("strict EMA model load failed for subset export")
        postprocessor = cfg.postprocessor
        if hasattr(postprocessor, "to"):
            postprocessor = postprocessor.to("cuda")
        torch.cuda.reset_peak_memory_stats()

        predictions = []
        amp_name = train.get("amp_dtype")
        if amp_name is None:
            update_rows = train.get("updates", [])
            amp_name = (update_rows[0].get("model_output_dtypes", {}).get("pred_logits")
                        if update_rows else None)
        if amp_name in ("float16", "torch.float16"):
            amp_dtype = torch.float16
        elif amp_name in ("bfloat16", "torch.bfloat16"):
            amp_dtype = torch.bfloat16
        else:
            raise ValueError(f"training receipt does not identify supported AMP dtype: {amp_name}")
        projection_receipts = []
        nonsquare_checked = False
        start = time.perf_counter()
        with torch.inference_mode():
            for index, (samples, targets) in enumerate(loader, 1):
                if tuple(samples.shape[:2]) != (1, 3):
                    raise ValueError(f"expected one RGB image, got sample shape {tuple(samples.shape)}")
                samples = samples.to("cuda")
                orig_sizes = torch.stack([target["orig_size"] for target in targets]).to("cuda")
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    outputs = model(samples)
                logits = outputs.get("pred_logits")
                boxes = outputs.get("pred_boxes")
                if not torch.is_tensor(logits) or tuple(logits.shape) != (1, 300, 12):
                    raise ValueError(f"native pred_logits must be [1,300,12], got {getattr(logits, 'shape', None)}")
                if not torch.is_tensor(boxes) or tuple(boxes.shape) != (1, 300, 4):
                    raise ValueError(f"native pred_boxes must be [1,300,4], got {getattr(boxes, 'shape', None)}")
                if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
                    raise FloatingPointError("non-finite raw pred_logits/pred_boxes before postprocessing")
                outputs_fp32 = dict(outputs)
                outputs_fp32["pred_logits"] = logits.float()
                outputs_fp32["pred_boxes"] = boxes.float()
                results = postprocessor(outputs_fp32, orig_sizes.float())
                for target, result in zip(targets, results):
                    image_id = int(target["image_id"].item())
                    if image_id not in name_by_id:
                        raise ValueError(f"unexpected image_id in subset loader: {image_id}")
                    image = next(row for row in selected if int(row["id"]) == image_id)
                    width, height = float(image["width"]), float(image["height"])
                    if width != height and not nonsquare_checked:
                        raw_scores = logits.float().sigmoid().flatten(1)
                        top_scores, top_indices = torch.topk(raw_scores, k=300, dim=1)
                        top_labels = top_indices.remainder(12)
                        top_queries = top_indices.div(12, rounding_mode="floor")
                        selected_boxes = boxes.float()[0, top_queries[0]]
                        cx, cy, bw, bh = selected_boxes.unbind(-1)
                        independent_xyxy = torch.stack((cx - bw / 2, cy - bh / 2,
                                                        cx + bw / 2, cy + bh / 2), dim=-1)
                        # Dataset convention (coco_dataset.py): orig_size == [w, h].
                        size_wh = orig_sizes.float()[0]
                        scale = torch.stack((size_wh[0], size_wh[1], size_wh[0], size_wh[1]))
                        independent_xyxy = independent_xyxy * scale
                        if (not torch.equal(result["labels"].detach().cpu(), top_labels[0].detach().cpu())
                                or not torch.allclose(result["scores"].detach().float().cpu(),
                                                      top_scores[0].detach().cpu(), rtol=1e-5, atol=1e-6)
                                or not torch.allclose(result["boxes"].detach().float().cpu(),
                                                      independent_xyxy.detach().cpu(), rtol=1e-5, atol=1e-4)):
                            raise ValueError("native PostProcessor disagrees with independent top-300/size projection")
                        projection_receipts.append({
                            "image_id": image_id, "file_name": name_by_id[image_id],
                            "width": int(width), "height": int(height),
                            "non_square": True, "top300_labels_exact": True,
                            "top300_scores_close": True, "xyxy_projection_close": True,
                            "max_abs_xyxy_delta": float((result["boxes"].detach().float().cpu()
                                - independent_xyxy.detach().cpu()).abs().max().item()),
                        })
                        nonsquare_checked = True
                    labels = result["labels"].detach().cpu().tolist()
                    boxes = result["boxes"].detach().float().cpu().tolist()
                    scores = result["scores"].detach().float().cpu().tolist()
                    rows = []
                    for label, box, score in zip(labels, boxes, scores):
                        values = [float(value) for value in (*box, score)]
                        if not all(math.isfinite(value) for value in values):
                            raise FloatingPointError(f"non-finite postprocessor output for image_id={image_id}")
                        x1, y1, x2, y2, confidence = values
                        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
                        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
                        if not (0 <= int(label) < 12 and x2 > x1 and y2 > y1
                                and 0.0 <= confidence <= 1.0):
                            continue
                        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
                        bw, bh = (x2 - x1) / width, (y2 - y1) / height
                        rows.append([int(label), cx, cy, bw, bh, confidence])
                    predictions.append({"image_id": image_id, "file_name": name_by_id[image_id],
                                        "rows": rows})
                elapsed = time.perf_counter() - start
                if elapsed > export_cap:
                    raise TimeoutError(f"subset inference exceeded remaining GPU budget ({export_cap:.2f}s)")
                if index % 2 == 0:
                    print(f"subset export {index}/{subset_count} ({elapsed:.2f}s)", flush=True)
        elapsed = time.perf_counter() - start
        if len(predictions) != subset_count:
            raise ValueError(f"export covered {len(predictions)} images, expected {subset_count}")
        if not nonsquare_checked:
            raise ValueError("H600 subset omitted the required nonsquare projection check")
        torch.cuda.synchronize()
        if elapsed > export_cap:
            raise TimeoutError(f"subset inference exceeded remaining GPU budget ({export_cap:.2f}s)")
        budget_after = finish_attempt(
            DEFAULT_LEDGER, output.name, status="passed",
            elapsed_seconds=time.time() - float(budget_attempt["started_epoch"]))
        budget_finished = True
        if float(budget_after["gpu_seconds_used"]) > TOTAL_GPU_BUDGET_SECONDS:
            raise TimeoutError("cumulative ECDet GPU time exceeded the 600s contract")
        prediction_payload = {
            "schema_version": 1,
            "checkpoint_sha256": sha256(checkpoint),
            "ema_used": True,
            "amp_dtype": str(amp_dtype),
            "config_sha256": sha256(config),
            "h600_annotation_sha256": VAL_ANNOTATION_SHA256,
            "h600_manifest_sha256": VAL_MANIFEST_SHA256,
            "subset_selection": selection_policy,
            "subset_images": selected,
            "predictions": predictions,
            "top_queries_from_native_postprocessor": True,
        }
        prediction_path = output / "h600_subset_predictions.json"
        write_json(prediction_path, prediction_payload)
        receipt = {
            "status": "passed", "stage": "ecdet_x_native_h600_subset_export",
            "host": socket.gethostname(), "source_commit": SOURCE_COMMIT,
            "config_sha256": sha256(config), "checkpoint_sha256": sha256(checkpoint),
            "ema_used": True, "subset_images": subset_count,
            "subset_annotation_sha256": sha256(subset_path),
            "projection_receipts": projection_receipts,
            "amp_dtype": str(amp_dtype),
            "prediction_path": str(prediction_path),
            "prediction_sha256": sha256(prediction_path),
            "inference_seconds": elapsed, "training_gpu_seconds": training_gpu_seconds,
            "export_gpu_stage_seconds": float(budget_after["gpu_seconds_used"] - training_gpu_seconds),
            "total_gpu_seconds": float(budget_after["gpu_seconds_used"]),
            "gpu_budget_total_seconds": TOTAL_GPU_BUDGET_SECONDS,
            "gpu_budget_export_seconds": export_cap,
            "gpu_budget_ledger_path": str(DEFAULT_LEDGER),
            "gpu_budget_after": budget_after,
            "gpu_before": gpu_before, "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "memory_before": memory_before, "test1000_read": False,
            "resource_peak": resource_peak_snapshot(),
            "full_h600_metric": False,
        }
        write_json(output / "export_receipt.json", receipt)
        return prediction_payload, elapsed, budget_after
    finally:
        if budget_attempt is not None and not budget_finished:
            try:
                finish_attempt(
                    DEFAULT_LEDGER, output.name, status="failed",
                    elapsed_seconds=time.time() - float(budget_attempt["started_epoch"]))
            except Exception:
                pass
        os.close(lock_fd)


def score_predictions(prediction_payload: dict[str, Any], subset_ann: dict[str, Any],
                      root: Path) -> dict[str, Any]:
    sys.path.insert(0, str(root))
    import e05_competition_eval as Eval

    selected = prediction_payload["subset_images"]
    names_by_id = {int(row["id"]): str(row["file_name"]) for row in selected}
    images_by_id = {int(row["id"]): row for row in selected}
    truth = make_truth(subset_ann, images_by_id, names_by_id, Eval)
    preds = {Path(row["file_name"]).stem: [
        Eval.Box(int(box[0]), tuple(float(value) for value in box[1:5]), float(box[5]))
        for box in row["rows"]] for row in prediction_payload["predictions"]}
    if set(preds) != set(truth):
        raise ValueError("prediction and H600 subset truth IDs differ")
    metrics = Eval.score_competition(truth, preds)
    return {
        "status": "scored",
        "scorer": "e05_competition_eval.score_competition",
        "scope": "H600 subset only; engineering smoke, not model acceptance",
        "is_full_h600_metric": False,
        "images": len(truth),
        "ground_truth_boxes": sum(map(len, truth.values())),
        "prediction_rows": sum(map(len, preds.values())),
        "metrics": metrics,
    }


def create_archive(output: Path, checkpoint: Path, include: list[Path]) -> dict[str, Any]:
    manifest_rows = []
    for path in include:
        if not path.is_file():
            raise FileNotFoundError(path)
        manifest_rows.append({"path": path.name, "bytes": path.stat().st_size,
                              "sha256": sha256(path)})
    manifest = {"status": "complete", "members": manifest_rows,
                "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}
    manifest_path = output / "bundle_manifest.json"
    write_json(manifest_path, manifest)
    members = [*include, manifest_path]
    archive_path = output / "ecdet_x_admission_bundle.tar"
    if archive_path.exists():
        raise FileExistsError(archive_path)
    with tarfile.open(archive_path, mode="x") as bundle:
        for path in members:
            bundle.add(path, arcname=path.name, recursive=False)
    with tarfile.open(archive_path, mode="r") as bundle:
        archived = {member.name: member for member in bundle.getmembers() if member.isfile()}
        if set(archived) != {path.name for path in members}:
            raise ValueError("archive member list differs from the sealed bundle")
        for path in members:
            member = archived[path.name]
            extracted = bundle.extractfile(member)
            if extracted is None:
                raise ValueError(f"cannot read archived member: {path.name}")
            digest = hashlib.sha256()
            for block in iter(lambda: extracted.read(1 << 20), b""):
                digest.update(block)
            if member.size != path.stat().st_size or digest.hexdigest() != sha256(path):
                raise ValueError(f"archive verification failed for {path.name}")
    return {"status": "passed", "path": str(archive_path),
            "bytes": archive_path.stat().st_size, "sha256": sha256(archive_path),
            "verified_members": manifest_rows + [{"path": manifest_path.name,
                "bytes": manifest_path.stat().st_size, "sha256": sha256(manifest_path)}]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-patch-receipt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-receipt", type=Path, required=True)
    parser.add_argument("--cpu-load-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subset-images", type=int, default=8)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite export output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "complete.json"
    report: dict[str, Any] = {"status": "failed", "errors": [], "test1000_read": False}
    try:
        if socket.gethostname() != "luqie-TX-linux":
            raise RuntimeError("subset export is restricted to Tianxuan Linux")
        source = args.source_root.resolve(strict=True)
        config = args.config.resolve(strict=True)
        checkpoint = args.checkpoint.resolve(strict=True)
        if not (source / "engine/core/yaml_config.py").is_file():
            raise FileNotFoundError(f"invalid pinned source root: {source}")
        train = verified_json(args.training_receipt)
        cpu = verified_json(args.cpu_load_receipt)
        source_patch = verified_json(args.source_patch_receipt)
        bindings = check_admission_receipts(train, cpu, checkpoint, config,
                                            source, source_patch)
        prediction_payload, gpu_elapsed, budget_after = export_predictions(
            args, output, source, config, checkpoint, train, bindings, args.subset_images)
        subset_ann = json.loads((output / "h600_subset_annotations.json").read_text(encoding="utf-8"))
        score = score_predictions(prediction_payload, subset_ann, PROJECT_ROOT)
        write_json(output / "subset_score.json", score)
        training_copy = output / "admission_receipt.json"
        cpu_copy = output / "cpu_load_receipt.json"
        source_patch_copy = output / "source_patch_receipt.json"
        training_copy.write_bytes(args.training_receipt.read_bytes())
        cpu_copy.write_bytes(args.cpu_load_receipt.read_bytes())
        source_patch_copy.write_bytes(args.source_patch_receipt.read_bytes())
        prediction_path = output / "h600_subset_predictions.json"
        export_receipt_path = output / "export_receipt.json"
        handoff = {
            "status": "ready_for_user_decision",
            "formal_training_started": False,
            "formal_epochs_candidate": 50,
            "next_step": "After user approval, start the explicit pretrained formal launcher in a fresh run directory; do not resume the admission checkpoint.",
            "admission_checkpoint_is_parent": False,
            "test1000_read": False,
        }
        write_json(output / "next_stage_handoff.json", handoff)
        archive = create_archive(output, checkpoint, [
            checkpoint, training_copy, cpu_copy, source_patch_copy, prediction_path,
            output / "subset_score.json",
            export_receipt_path, output / "next_stage_handoff.json",
        ])
        report.update({"status": "passed", "stage": "ecdet_x_export_score_archive_handoff",
                       "bindings": bindings, "prediction_sha256": sha256(prediction_path),
                       "subset_score": score, "archive": archive,
                       "gpu_export_seconds": gpu_elapsed,
                       "total_gpu_seconds": float(budget_after["gpu_seconds_used"]),
                       "test1000_read": False, "formal_training_started": False})
    except Exception as exc:
        report["errors"].append({"type": type(exc).__name__, "message": str(exc),
                                 "traceback": traceback.format_exc()})
    write_json(report_path, report)
    print(json.dumps({"status": report["status"], "receipt": str(report_path),
                      "errors": report["errors"]}, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
