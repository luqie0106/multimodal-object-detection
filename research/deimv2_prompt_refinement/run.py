"""Refine the frozen V36 H600 box bank with RGB Final60, or score the paired banks."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import monotonic

from e05_competition_eval import CLASSES, MAX_BOXES, Box, iou, valid_box, validation_images
import r15_score as storage
import r38_r39_evaluate as evaluation


FINAL60 = Path("runs/ops/rpsb-train-20261208/rgb-60/final-ema.pth")
CONFIG = Path("runs/ops/r38-c3/train/effective_config.yml")
SOURCE = Path(
    "runs/ops/rpsb-train-20261208/post-rgb/current/export/source/"
    "DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035"
)
FROZEN = Path(
    "runs/ops/ecdet-closeout-fusion-20261210/results/"
    "V36-dual22-addRGB2-ECDet2/predictions.json.gz"
)
BASELINE_MAP = 0.6053990743599432
REFINED = "predictions.json.gz"
SPEC = Path(__file__).resolve().parents[2] / "mmd_r38_r39_v16.json"
INPUT_SIZE = (1024, 1024)
SCENE_METRICS = ("mAP50-95", "AP90")
SCENE_DRAWS = 600


def read_bank(path, stems):
    raw = storage.read(path)
    if set(raw) != set(stems):
        raise ValueError(f"Candidate coverage differs from H600: {path}")
    bank = evaluation.unpack({stem: raw[stem] for stem in stems})
    for stem, rows in bank.items():
        if len(rows) > MAX_BOXES or any(not valid_box(row) for row in rows):
            raise ValueError(f"Invalid final candidates for {stem}: {path}")
    return bank


def require_same_rows(reference, variant):
    for stem, rows in reference.items():
        before = [(row.category, row.confidence) for row in rows]
        after = [(row.category, row.confidence) for row in variant[stem]]
        if before != after:
            raise ValueError(f"Candidate count, class, score or order differs for {stem}")


def inference_images(images, control, limit):
    if not limit:
        return images, None
    # Query pressure is known from frozen predictions, so admission needs no GT.
    dense = max(images, key=lambda image: (
        len(control[image.stem]), sum(row.confidence for row in control[image.stem]),
    ))
    selected = list(images[:limit])
    if dense not in selected:
        selected[-1] = dense
    return selected, dense.stem


def load_detector(root, source, device, out):
    import torch
    from research.rpsb.preflight import install_unused_evaluator_alias

    sys.path.insert(0, str(source.resolve(strict=True)))
    install_unused_evaluator_alias(out)
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(root / CONFIG), DINOv3STAs={"weights_path": None})
    state = torch.load(root / FINAL60, map_location="cpu", weights_only=True)
    if state["arm"] != "rgb" or state["last_epoch"] != 59 or state["ema"]["updates"] != 42000:
        raise ValueError("Expected the completed RGB Final60 EMA checkpoint")
    detector = cfg.model
    detector.load_state_dict({
        key.removeprefix("detector."): tensor for key, tensor in state["ema"]["module"].items()
    }, strict=True)
    if (detector.decoder.num_classes != len(CLASSES)
            or tuple(detector.decoder.eval_spatial_size) != INPUT_SIZE):
        raise ValueError("Expected the Final60 RGB1024 decoder and MMD class count")
    return detector.eval().requires_grad_(False).to(device)


def decode_prompts(detector, rgb, boxes, labels):
    import torch
    from engine.deim.box_ops import box_cxcywh_to_xyxy
    from engine.deim.utils import inverse_sigmoid

    decoder = detector.decoder
    memory, shapes = decoder._get_encoder_input(detector.encoder(detector.backbone(rgb)))
    count = boxes.shape[1]
    # One group with one query per prediction. The training helper generates
    # noisy positive/negative copies from GT, so construct its eval inputs directly.
    content, references, _, _ = decoder._get_decoder_input(
        memory, shapes, decoder.denoising_class_embed(labels), inverse_sigmoid(boxes),
    )
    # Prompts share one group. Normal matching queries cannot see them.
    size = content.shape[1]
    mask = torch.zeros((size, size), dtype=torch.bool, device=content.device)
    mask[count:, :count] = True
    decoded, *_ = decoder.decoder(
        content, references, memory, shapes, decoder.dec_bbox_head, decoder.dec_score_head,
        decoder.query_pos_head, decoder.pre_bbox_head, decoder.integral, decoder.up,
        decoder.reg_scale, attn_mask=mask,
    )
    return box_cxcywh_to_xyxy(decoded[-1, 0, :count].float())


def replace_coordinates(rows, corners):
    refined = []
    collapsed = 0
    for row, (x1, y1, x2, y2) in zip(rows, corners, strict=True):
        x1, y1, x2, y2 = (min(1.0, max(0.0, value)) for value in (x1, y1, x2, y2))
        if x2 <= x1 or y2 <= y1:
            # A finite box can fall wholly outside the image. Preserve that row.
            refined.append(row)
            collapsed += 1
        else:
            refined.append(Box(row.category, ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1),
                               row.confidence))
    return refined, collapsed


def refine(args, images, control, spec):
    import torch
    from PIL import Image
    from torchvision import transforms

    started = monotonic()
    device = torch.device(args.device)
    if args.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 autocast requires a compatible CUDA device")
    torch.set_num_threads(2)
    # Match the historical FP32 Final60 export when autocast is disabled.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dimensions = storage.read(args.root / spec["dimensions"]["path"])
    preprocess = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    args.out.mkdir(parents=True, exist_ok=False)
    detector = load_detector(args.root, args.source or args.root / SOURCE, device, args.out)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    selected, dense_stem = inference_images(images, control, args.limit)
    predictions = {}
    collapsed = 0
    with torch.inference_mode():
        for image_path in selected:
            stem = image_path.stem
            rows = control[stem]
            if not rows:
                predictions[stem] = []
                continue
            with Image.open(image_path) as image:
                if tuple(dimensions[stem]) != image.size:
                    raise ValueError(f"Frozen H600 dimensions differ for {stem}")
                rgb = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
            boxes = torch.tensor([[row.xywh for row in rows]], dtype=torch.float32, device=device)
            labels = torch.tensor([[row.category for row in rows]], dtype=torch.long, device=device)
            precision = (torch.autocast("cuda", dtype=torch.bfloat16)
                         if args.precision == "bf16" else nullcontext())
            with precision:
                corners = decode_prompts(detector, rgb, boxes, labels)
            if not bool(corners.isfinite().all()):
                raise RuntimeError(f"Non-finite decoded coordinates for {stem}")
            predictions[stem], count = replace_coordinates(rows, corners.tolist())
            collapsed += count
    evaluation.save_bank(args.out / REFINED, predictions)
    result = {
        "precision": args.precision,
        "device": str(device),
        "images": len(predictions),
        "image_stems": list(predictions),
        "dense_stem": dense_stem,
        "boxes": sum(map(len, predictions.values())),
        "changed_coordinates": sum(
            a.xywh != b.xywh for stem, rows in predictions.items()
            for a, b in zip(rows, control[stem], strict=True)
        ),
        "kept_original_after_clipping": collapsed,
        "seconds": round(monotonic() - started, 2),
    }
    if device.type == "cuda":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        result["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    storage.write(args.out / "refinement.json", result)
    print(json.dumps(result), flush=True)


def compare_precision(args, images, control, spec):
    import numpy as np

    fp32 = storage.read(args.fp32 / "refinement.json")
    bf16 = storage.read(args.bf16 / "refinement.json")
    selected, dense = inference_images(images, control, fp32["images"])
    stems = [image.stem for image in selected]
    if (fp32["precision"] != "fp32" or bf16["precision"] != "bf16"
            or fp32["device"] != bf16["device"] or not fp32["device"].startswith("cuda")
            or not 0 < len(stems) < len(images)
            or any(report["image_stems"] != stems or report["dense_stem"] != dense
                   for report in (fp32, bf16))):
        raise ValueError("Expected the same bounded admission set for FP32 and BF16")
    reference = {stem: control[stem] for stem in stems}
    first = read_bank(args.fp32 / REFINED, stems)
    second = read_bank(args.bf16 / REFINED, stems)
    require_same_rows(reference, first)
    require_same_rows(reference, second)
    dimensions = storage.read(args.root / spec["dimensions"]["path"])

    def summarize(drifts, overlaps):
        return {
            "boxes": len(drifts),
            "p95_max_edge_delta_px": float(np.percentile(drifts, 95)),
            "max_edge_delta_px": max(drifts),
            "p05_iou_fp32_vs_bf16": float(np.percentile(overlaps, 5)),
        }

    per_image, all_drifts, all_overlaps = {}, [], []
    for stem in stems:
        scales = dimensions[stem] * 2
        drifts, overlaps = [], []
        for a, b in zip(first[stem], second[stem], strict=True):
            drifts.append(max(abs(x - y) * scale for x, y, scale in zip(a.xyxy, b.xyxy, scales)))
            overlaps.append(iou(a.xyxy, b.xyxy))
        if drifts:
            per_image[stem] = summarize(drifts, overlaps)
        all_drifts.extend(drifts)
        all_overlaps.extend(overlaps)

    resource_keys = ("seconds", "cuda_peak_allocated_mib", "cuda_peak_reserved_mib",
                     "kept_original_after_clipping")
    result = {
        "dense_stem": dense,
        "coordinates": summarize(all_drifts, all_overlaps),
        "per_image": per_image,
        "fp32": {key: fp32[key] for key in resource_keys},
        "bf16": {key: bf16[key] for key in resource_keys},
    }
    storage.write(args.out, result)
    print(json.dumps(result, indent=2), flush=True)


def paired_scenes(stems, folds, truth, dimensions, control, refined, scores):
    import numpy as np
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics

    entries = [entry for fold in folds for entry in fold]
    scene_by_stem = {entry["stem"]: entry["scene"] for entry in entries}
    if len(entries) != len(stems) or set(scene_by_stem) != set(stems):
        raise ValueError("Frozen scene folds do not cover H600 exactly")
    blocks = {}
    for index, stem in enumerate(stems):
        blocks.setdefault(scene_by_stem[stem], []).append(index)
    if sum(len({entry["scene"] for entry in fold}) for fold in folds) != len(blocks):
        raise ValueError("Frozen scene folds split a scene")
    scenes = sorted(blocks)
    indices = {stem: index for index, stem in enumerate(stems)}
    weights = np.ones(len(stems), dtype=int)
    draws = scene_resamples([blocks[scene] for scene in scenes], len(stems), SCENE_DRAWS)
    omit = np.ones((len(scenes), len(stems)), dtype=int)
    for row, scene in zip(omit, scenes, strict=True):
        row[blocks[scene]] = 0
    slices = np.zeros((len(folds), len(stems)), dtype=int)
    for row, fold in zip(slices, folds, strict=True):
        row[[indices[entry["stem"]] for entry in fold]] = 1

    values = {}
    for name, bank in (("control", control), ("refined", refined)):
        rank, counts, _ = rank_diagnostics(truth, bank, dimensions)
        values[name] = weighted_metrics(rank, counts, [weights, *draws, *omit, *slices])
        expected = [scores[metric][name] for metric in storage.KEYS]
        if not np.allclose(values[name][0], expected, atol=1e-10, rtol=0):
            raise ValueError(f"Scene scorer does not reproduce unified point scores for {name}")

    delta = (values["refined"] - values["control"]) * 100
    results = {}
    for metric in SCENE_METRICS:
        index = storage.KEYS.index(metric)
        samples = delta[1:1 + SCENE_DRAWS, index]
        omissions = delta[1 + SCENE_DRAWS:1 + SCENE_DRAWS + len(scenes), index]
        results[metric] = {
            "point_delta_pp": scores[metric]["delta_pp"],
            "ci95_pp": np.percentile(samples, (2.5, 97.5)).tolist(),
            "positive_draw_fraction": float(np.mean(samples > 0)),
            "zero_draw_fraction": float(np.mean(samples == 0)),
            "fold_delta_pp": delta[-len(folds):, index].tolist(),
            "leave_one_scene_out_min_delta_pp": float(omissions.min()),
            "scenes_whose_omission_removes_gain": [
                scene for scene, change in zip(scenes, omissions, strict=True) if change <= 0
            ],
        }
    return {"status": "completed", "scenes": len(scenes), "draws": SCENE_DRAWS,
            "bootstrap_seed": 20261124, "metrics": results}


def score(args, stems, control, spec):
    refined = read_bank(args.out / REFINED, stems)
    require_same_rows(control, refined)
    truth, dimensions = evaluation.truth_inputs(args.root, spec, stems)
    control_metrics = evaluation.metrics(truth, control)
    if abs(control_metrics["mAP50-95"] - BASELINE_MAP) > 1e-6:
        raise ValueError(f"Unexpected fixed-pool baseline mAP: {control_metrics['mAP50-95']:.8f}")
    refined_metrics = evaluation.metrics(truth, refined)
    result = {name: {
        "control": control_metrics[name],
        "refined": refined_metrics[name],
        "delta_pp": 100 * (refined_metrics[name] - control_metrics[name]),
    } for name in storage.KEYS}
    storage.write(args.out / "scores.json", result)
    print(json.dumps(result, indent=2), flush=True)
    nonpositive = [metric for metric in SCENE_METRICS if result[metric]["delta_pp"] <= 0]
    if nonpositive:
        scene_result = {"status": "stopped", "nonpositive_global_metrics": nonpositive}
    else:
        folds = storage.read(evaluation.checked(args.root, spec["folds"]))["folds"]
        scene_result = paired_scenes(stems, folds, truth, dimensions, control, refined, result)
    storage.write(args.out / "scene_stability.json", scene_result)
    print(json.dumps(scene_result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="MMD asset root on TX")
    action = parser.add_subparsers(dest="action", required=True)
    infer = action.add_parser("refine", help="export coordinates without opening GT")
    infer.add_argument("--out", type=Path, required=True, help="new output directory")
    infer.add_argument("--source", type=Path, help="existing staged Final60 DEIMv2 source tree")
    infer.add_argument("--device", default="cuda", help="CUDA or CPU")
    infer.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    infer.add_argument("--limit", type=int, default=0, help="admission sample size, including the densest candidate image")
    compare = action.add_parser("compare-precision", help="compare two saved admission runs on CPU")
    compare.add_argument("--fp32", type=Path, required=True, help="FP32 admission output directory")
    compare.add_argument("--bf16", type=Path, required=True, help="BF16 admission output directory")
    compare.add_argument("--out", type=Path, required=True, help="precision comparison JSON")
    evaluate = action.add_parser("score", help="score both full H600 banks")
    evaluate.add_argument("--out", type=Path, required=True, help="full refinement output directory")
    args = parser.parse_args()

    spec = storage.read(SPEC)
    images = validation_images(args.root / spec["manifest"]["path"], args.root / "datasets/Train2000")
    stems = [image.stem for image in images]
    control = read_bank(args.root / FROZEN, stems)
    if args.action == "refine":
        if not 0 <= args.limit <= len(images):
            parser.error(f"--limit must be between 0 and {len(images)}")
        refine(args, images, control, spec)
    elif args.action == "compare-precision":
        compare_precision(args, images, control, spec)
    else:
        score(args, stems, control, spec)


if __name__ == "__main__":
    main()
