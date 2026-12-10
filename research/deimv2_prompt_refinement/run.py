"""Refine the frozen V36 H600 box bank with RGB Final60, or score the paired banks."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from time import monotonic

from e05_competition_eval import CLASSES, MAX_BOXES, Box, valid_box, validation_images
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


def read_bank(path, stems):
    raw = storage.read(path)
    if set(raw) != set(stems):
        raise ValueError(f"Candidate coverage differs from H600: {path}")
    bank = evaluation.unpack({stem: raw[stem] for stem in stems})
    for stem, rows in bank.items():
        if len(rows) > MAX_BOXES or any(not valid_box(row) for row in rows):
            raise ValueError(f"Invalid final candidates for {stem}: {path}")
    return bank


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
    # Match native DN attention: normal matching queries cannot see prompts.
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
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required for the frozen GPU recipe")
    torch.set_num_threads(2)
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
    predictions = {}
    collapsed = 0
    with torch.inference_mode():
        for image_path in images[:args.limit or None]:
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
                         if device.type == "cuda" else nullcontext())
            with precision:
                corners = decode_prompts(detector, rgb, boxes, labels)
            if not bool(corners.isfinite().all()):
                raise RuntimeError(f"Non-finite decoded coordinates for {stem}")
            predictions[stem], count = replace_coordinates(rows, corners.tolist())
            collapsed += count
    evaluation.save_bank(args.out / REFINED, predictions)
    result = {
        "images": len(predictions),
        "boxes": sum(map(len, predictions.values())),
        "changed_coordinates": sum(
            a.xywh != b.xywh for stem, rows in predictions.items()
            for a, b in zip(rows, control[stem], strict=True)
        ),
        "kept_original_after_clipping": collapsed,
        "seconds": round(monotonic() - started, 2),
    }
    storage.write(args.out / "refinement.json", result)
    print(json.dumps(result), flush=True)


def score(args, stems, control, spec):
    refined = read_bank(args.out / REFINED, stems)
    for stem in stems:
        before = [(row.category, row.confidence) for row in control[stem]]
        after = [(row.category, row.confidence) for row in refined[stem]]
        if before != after:
            raise ValueError(f"Refinement changed candidate count, class, score or order for {stem}")
    truth, _ = evaluation.truth_inputs(args.root, spec, stems)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="MMD asset root on TX")
    action = parser.add_subparsers(dest="action", required=True)
    infer = action.add_parser("refine", help="export coordinates without opening GT")
    infer.add_argument("--out", type=Path, required=True, help="new output directory")
    infer.add_argument("--source", type=Path, help="existing staged Final60 DEIMv2 source tree")
    infer.add_argument("--device", default="cuda", help="CUDA BF16 or CPU FP32")
    infer.add_argument("--limit", type=int, default=0, help="first N manifest images for admission only")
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
    else:
        score(args, stems, control, spec)


if __name__ == "__main__":
    main()
