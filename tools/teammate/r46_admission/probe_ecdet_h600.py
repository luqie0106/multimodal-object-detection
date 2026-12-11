"""Export and score an ECDet-X EMA checkpoint on fixed H600."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import traceback


MMD = Path("/root/autodl-tmp/mmd")
DATASET = MMD / "datasets/Train2000"
HOLDOUT = MMD / ".e02-split/multimodal_val_30.txt"
HOLDOUT_SHA256 = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
COCO = Path("/root/autodl-tmp/dfine_work/coco/val.json")
INPUT_SIZE = 1024

sys.path.insert(0, str(MMD))
from e05_competition_eval import Box, CLASSES, read_labels, score_competition, valid_box, validation_images
from r4b_collect_candidates import save_candidates


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fixed_holdout():
    if digest(HOLDOUT) != HOLDOUT_SHA256:
        raise ValueError("H600 manifest has changed")
    frozen = validation_images(HOLDOUT, DATASET)
    coco = json.loads(COCO.read_text(encoding="utf-8"))
    by_id = {image["id"]: image for image in coco["images"]}
    categories = sorted((item["id"], item["name"]) for item in coco["categories"])
    if len(by_id) != 600 or {image["file_name"] for image in by_id.values()} != {p.name for p in frozen}:
        raise ValueError("Validation annotations differ from fixed H600")
    if categories != list(enumerate(CLASSES)):
        raise ValueError("Validation category ordering differs from MMD")
    return frozen, by_id


def check_projection(torch, outputs, result, width, height):
    """Check upstream focal query selection and original width-height projection."""
    logits = outputs["pred_logits"][0]
    boxes = outputs["pred_boxes"][0]
    scores, flat = logits.sigmoid().flatten().topk(300)
    cx, cy, w, h = boxes[flat // len(CLASSES)].unbind(-1)
    independent = torch.stack(((cx - w / 2) * width, (cy - h / 2) * height,
                               (cx + w / 2) * width, (cy + h / 2) * height), dim=-1)
    torch.testing.assert_close(result["labels"], flat % len(CLASSES))
    torch.testing.assert_close(result["scores"], scores)
    torch.testing.assert_close(result["boxes"], independent, atol=1e-4, rtol=1e-6)
    return float((result["boxes"] - independent).abs().max().item())


def prediction_rows(result, width, height):
    rows = []
    for label, score, xyxy in zip(result["labels"].tolist(), result["scores"].tolist(),
                                  result["boxes"].tolist(), strict=True):
        if not 0 <= label < len(CLASSES) or not 0 <= score <= 1 or not all(map(math.isfinite, xyxy)):
            raise ValueError("Invalid model output")
        x1, y1, x2, y2 = (min(1.0, max(0.0, value / dim))
                          for value, dim in zip(xyxy, (width, height, width, height), strict=True))
        if x2 > x1 and y2 > y1:
            rows.append(Box(label, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), score))
    return rows


def export(args):
    import torch

    sys.path.insert(0, str(args.source_root))
    from engine.core import YAMLConfig

    # Admission and the frozen final checkpoint share this exporter. Validate
    # the checkpoint epoch before constructing the model or starting inference.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_epoch = checkpoint.get("last_epoch") if isinstance(checkpoint, dict) else None
    if checkpoint_epoch != args.expected_last_epoch:
        raise ValueError(
            f"Checkpoint last_epoch mismatch: expected {args.expected_last_epoch}, got {checkpoint_epoch!r}"
        )
    if not isinstance(checkpoint.get("ema"), dict) or "module" not in checkpoint["ema"]:
        raise ValueError("Checkpoint does not contain the expected EMA module state")
    if args.expected_last_epoch and checkpoint.get("r46_run", {}).get("mode") != "formal":
        raise ValueError("Fixed endpoint evaluation requires a formal checkpoint")

    frozen, by_id = fixed_holdout()
    config = YAMLConfig(str(args.config))
    settings = config.yaml_cfg
    val = settings["val_dataloader"]
    dataset = val["dataset"]
    if (settings["num_classes"] != len(CLASSES) or settings["remap_mscoco_category"]
            or settings["eval_spatial_size"] != [INPUT_SIZE, INPUT_SIZE]
            or val["total_batch_size"] != 1 or Path(dataset["ann_file"]) != COCO
            or Path(dataset["img_folder"]) != DATASET / "visible"):
        raise ValueError("Effective evaluation config differs from fixed H600 admission config")
    if not settings["ViTAdapter"]["skip_load_backbone"] or settings["ViTAdapter"]["weights_path"] is not None:
        raise ValueError("Admission disables external backbone loading")
    model = config.model
    model.load_state_dict(checkpoint["ema"]["module"], strict=True)
    del checkpoint
    device = torch.device("cuda:0")
    model = model.eval().to(device)
    postprocessor = config.postprocessor.eval().to(device)
    if len(config.val_dataloader.dataset) != 600:
        raise ValueError("Expected exactly 600 evaluation images")
    strides = settings["ECTransformer"]["feat_strides"]
    expected_tokens = sum((INPUT_SIZE // stride) ** 2 for stride in strides)
    anchors, valid_mask = model.decoder.anchors, model.decoder.valid_mask
    if tuple(anchors.shape) != (1, expected_tokens, 4) or tuple(valid_mask.shape) != (1, expected_tokens, 1):
        raise ValueError("1024 decoder anchor or valid-mask grid differs from the configured strides")

    predictions, projection = {}, None
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.inference_mode():
        for images, targets in config.val_dataloader:
            if tuple(images.shape) != (1, 3, INPUT_SIZE, INPUT_SIZE) or len(targets) != 1:
                raise ValueError(f"Expected real RGB1024 batch 1, got {tuple(images.shape)}")
            target = targets[0]
            image = by_id[int(target["image_id"].item())]
            width, height = image["width"], image["height"]
            if target["orig_size"].tolist() != [width, height]:
                raise ValueError(f"Invalid original width-height ordering for {image['file_name']}")
            with torch.autocast("cuda", dtype=torch.float16):
                raw = model(images.to(device))
            outputs = {name: raw[name].float() for name in ("pred_logits", "pred_boxes")}
            if (tuple(outputs["pred_logits"].shape) != (1, 300, len(CLASSES))
                    or tuple(outputs["pred_boxes"].shape) != (1, 300, 4)
                    or not all(torch.isfinite(tensor).all().item() for tensor in outputs.values())):
                raise ValueError("Invalid ECDet-X evaluation output shape or values")
            result, = postprocessor(outputs, target["orig_size"].to(device).unsqueeze(0))
            if projection is None and width != height:
                projection = {"original_wh": [width, height],
                              "max_abs_error_px": check_projection(torch, outputs, result, width, height)}
            stem = Path(image["file_name"]).stem
            if stem in predictions:
                raise ValueError(f"Duplicate H600 prediction: {stem}")
            predictions[stem] = prediction_rows(result, width, height)
            if len(predictions) % 100 == 0:
                print(f"H600 {len(predictions)} / 600", flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    if set(predictions) != {image.stem for image in frozen} or projection is None:
        raise ValueError("H600 export or non-square coordinate check incomplete")

    output = args.output_dir / "h600.candidates.json.gz"
    temporary = output.with_suffix(".tmp")
    save_candidates(temporary, predictions)
    temporary.replace(output)
    admission = args.expected_last_epoch == 0
    checkpoint_role = "admission" if admission else "frozen_final"
    return {"status": "complete", "images": len(predictions), "candidates": sum(map(len, predictions.values())),
            "candidate_sha256": digest(output), "holdout_sha256": HOLDOUT_SHA256, "coco_sha256": digest(COCO),
            "config_sha256": digest(args.config), "checkpoint_sha256": digest(args.checkpoint),
            "checkpoint_last_epoch": checkpoint_epoch, "expected_last_epoch": args.expected_last_epoch,
            "checkpoint_role": checkpoint_role,
            "checkpoint_selection": ("EMA from one-epoch random-init admission checkpoint" if admission
                                     else f"EMA from frozen final checkpoint at last_epoch={checkpoint_epoch}"),
            "training_scope": ("one-epoch random-init admission" if admission
                               else "frozen final random-init training run"),
            "evaluation_scope": "fixed H600 internal evaluation",
            "initialization": "random", "amp_dtype": "float16", "input_hw": [INPUT_SIZE, INPUT_SIZE],
            "query_count": 300, "anchors_shape": list(anchors.shape), "valid_mask_shape": list(valid_mask.shape),
            "projection_check": projection, "inference_seconds": seconds, "images_per_second": 600 / seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def score(args):
    frozen, _ = fixed_holdout()
    exported = json.loads((args.export_dir / "export.json").read_text(encoding="utf-8"))
    candidates = args.export_dir / "h600.candidates.json.gz"
    if (exported["status"] != "complete" or exported["holdout_sha256"] != HOLDOUT_SHA256
            or digest(candidates) != exported["candidate_sha256"]):
        raise ValueError("H600 export receipt or candidate hash mismatch")
    with gzip.open(candidates, "rt", encoding="utf-8") as stream:
        serialized = json.load(stream)
    if set(serialized) != {image.stem for image in frozen}:
        raise ValueError("H600 score requires candidates for all 600 distinct images")
    predictions = {stem: [Box(row[0], tuple(row[1:5]), row[5]) for row in rows]
                   for stem, rows in serialized.items()}
    if any(len(rows) > 300 or not all(map(valid_box, rows)) for rows in predictions.values()):
        raise ValueError("Invalid H600 candidate rows")
    truth = {image.stem: read_labels(DATASET / "labels" / (image.stem + ".txt"))[0] for image in frozen}
    started = perf_counter()
    metrics = score_competition(truth, predictions)
    role = exported.get("checkpoint_role", "admission")
    return {"status": "complete", "images": len(truth), "ground_truth": sum(map(len, truth.values())),
            "candidate_sha256": exported["candidate_sha256"], "holdout_sha256": HOLDOUT_SHA256,
            "checkpoint_sha256": exported["checkpoint_sha256"],
            "expected_last_epoch": exported.get("expected_last_epoch", exported["checkpoint_last_epoch"]),
            "checkpoint_role": role,
            "scope": ("H600 internal admission only; one-epoch random initialization"
                      if role == "admission"
                      else f"H600 internal frozen-final evaluation only; random-init run at last_epoch={exported['checkpoint_last_epoch']}"),
            "score_seconds": perf_counter() - started, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    exporter = modes.add_parser("export")
    exporter.add_argument("--source-root", required=True, type=Path)
    exporter.add_argument("--config", required=True, type=Path)
    exporter.add_argument("--checkpoint", required=True, type=Path)
    exporter.add_argument("--expected-last-epoch", type=int, default=0,
                          help="Required checkpoint last_epoch (default: 0 for admission; use 49 for epoch-50 final)")
    scorer = modes.add_parser("score")
    scorer.add_argument("--export-dir", required=True, type=Path)
    for mode in (exporter, scorer):
        mode.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = args.output_dir / f"{args.mode}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    try:
        record = export(args) if args.mode == "export" else score(args)
    except Exception as error:
        traceback.print_exc()
        write_json(receipt, {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise SystemExit(1) from error
    write_json(receipt, record)
    print(json.dumps(record, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
