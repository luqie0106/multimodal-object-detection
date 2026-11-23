"""Train small ROI box regressors and evaluate against the frozen six-member BT1 baseline."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from math import ceil, floor, isclose
from pathlib import Path, PureWindowsPath
from time import perf_counter
from zipfile import Path as ZipPath, ZipFile

import cv2
import numpy as np
import torch
from torch import nn

from bt1ab_candidate_eval import B, WBF_IOU, decode_members, delta_pp, load_cache
from bt1ab_followup_eval import FIVE, measure_case
from e05_competition_eval import Box, CLASSES, iou, read_labels, validation_images, write_json
from e06_inference_eval import INFERENCE
from postproc_eval import fuse, submit
from train_bt import SPLIT_HASHES


SEED = 1729
ROI_SIZE = 64
CONTEXT = 1.6
MIN_CONF = 0.05
MIN_PIXELS = 4
MIN_MATCH_IOU = 0.5
MAX_DELTA = 0.20
MAX_TRAIN_ROIS_PER_IMAGE = 16
BATCH_SIZE = 128


class ROIHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.regressor = nn.Sequential(nn.Linear(32 * 4 * 4 + 4, 64), nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.regressor[-1].weight)
        nn.init.zeros_(self.regressor[-1].bias)

    def forward(self, patches, anchors):
        features = self.encoder(patches).flatten(1)
        return self.regressor(torch.cat((features, anchors), dim=1))


def train_names(manifest, holdout_stems, limit):
    names = [PureWindowsPath(row.strip()).name for row in manifest.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
    stems = {Path(name).stem.casefold() for name in names}
    if len(stems) != len(names) or stems.intersection(stem.casefold() for stem in holdout_stems):
        raise ValueError("Training manifest has duplicate stems or overlaps with the holdout.")
    if limit > len(names):
        raise ValueError(f"Requested {limit} training images from a split with {len(names)}.")
    return [names[i] for i in sorted(np.random.default_rng(SEED).choice(len(names), limit, replace=False))]


def decode_image(dataset, modality, name):
    path = dataset / modality / name
    flag = cv2.IMREAD_GRAYSCALE if modality == "infrared" else cv2.IMREAD_COLOR
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flag)
    if data is None:
        raise ValueError(f"Cannot decode {path}")
    return data


def proposal_pixels(box, width, height):
    x1, y1, x2, y2 = box.xyxy
    return np.array([x1 * width, y1 * height, x2 * width, y2 * height], dtype=np.float32)


def eligible(box, width, height):
    return box.confidence >= MIN_CONF and box.xywh[2] * width >= MIN_PIXELS and box.xywh[3] * height >= MIN_PIXELS


def make_patch(rgb, infrared, pixels):
    x1, y1, x2, y2 = pixels
    height, width = rgb.shape[:2]
    pad_x, pad_y = (x2 - x1) * (CONTEXT - 1) / 2, (y2 - y1) * (CONTEXT - 1) / 2
    left, top = max(0, floor(x1 - pad_x)), max(0, floor(y1 - pad_y))
    right, bottom = min(width, ceil(x2 + pad_x)), min(height, ceil(y2 + pad_y))
    crop = np.s_[top:bottom, left:right]
    patch = cv2.resize(rgb[crop], (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_LINEAR)
    if infrared is not None:
        ir_patch = cv2.resize(infrared[crop], (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_LINEAR)
        patch = np.concatenate((patch, ir_patch[..., None]), axis=2)
    anchor = (pixels - np.array([left, top, left, top], dtype=np.float32)) / np.array(
        [right - left, bottom - top, right - left, bottom - top], dtype=np.float32
    )
    return patch, anchor


def clipped_target(box):
    return np.clip(box.xyxy, 0, 1)


def normalized_deltas(proposal, target):
    w, h = proposal[2] - proposal[0], proposal[3] - proposal[1]
    return (target - proposal) / np.array([w, h, w, h], dtype=np.float32)


def refine_box(box, deltas):
    _, _, w, h = box.xywh
    x1, y1, x2, y2 = np.clip(np.array(box.xyxy) + np.clip(deltas, -MAX_DELTA, MAX_DELTA) * [w, h, w, h], 0, 1)
    return replace(box, xywh=(float((x1 + x2) / 2), float((y1 + y2) / 2), float(x2 - x1), float(y2 - y1)))


def get_pair(dataset, name, use_ir):
    bgr = decode_image(dataset, "visible", name)
    ir = decode_image(dataset, "infrared", name) if use_ir else None
    if ir is not None and bgr.shape[:2] != ir.shape:
        raise ValueError(f"Unaligned RGB and IR for {name}: {bgr.shape[:2]} vs {ir.shape}")
    return bgr, ir


def make_training_data(dataset, names, detector_device, path, use_ir):
    from ultralytics import YOLO

    detector = YOLO(str(B.resolve(strict=True)))
    if detector.names != dict(enumerate(CLASSES)):
        raise ValueError("BT1-B class mapping differs from the competition.")
    rng = np.random.default_rng(SEED)
    patches, anchors, deltas = [], [], []
    positive_images = 0
    with gzip.open(path, "wt", encoding="utf-8") as cache:
        for index, name in enumerate(names, start=1):
            bgr, ir = get_pair(dataset, name, use_ir)
            height, width = bgr.shape[:2]
            stem = Path(name).stem
            result = detector.predict(bgr, device=detector_device, verbose=False, save=False, **INFERENCE)[0]
            detections = result.boxes
            boxes = submit([
                Box(int(c), tuple(xywh), confidence)
                for c, xywh, confidence in zip(detections.cls.tolist(), detections.xywhn.tolist(), detections.conf.tolist())
            ], 0)
            cache.write(json.dumps({"stem": stem, "boxes": [[b.category, *b.xywh, b.confidence] for b in boxes]}) + "\n")
            truth = read_labels(dataset / "labels" / f"{stem}.txt")[0]
            targets = {}
            for box in truth:
                coords = clipped_target(box)
                targets.setdefault(box.category, []).append(coords)
            pairs = []
            for box in boxes:
                if not eligible(box, width, height) or box.category not in targets:
                    continue
                gt = max(targets[box.category], key=lambda coords: iou(box.xyxy, coords))
                if iou(box.xyxy, gt) >= MIN_MATCH_IOU:
                    pairs.append((box, gt))
            if len(pairs) > MAX_TRAIN_ROIS_PER_IMAGE:
                picks = sorted(rng.choice(len(pairs), MAX_TRAIN_ROIS_PER_IMAGE, replace=False))
                pairs = [pairs[i] for i in picks]
            if pairs:
                positive_images += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for box, gt in pairs:
                    patch, anchor = make_patch(rgb, ir, proposal_pixels(box, width, height))
                    patches.append(patch)
                    anchors.append(anchor)
                    deltas.append(np.clip(normalized_deltas(box.xyxy, gt), -MAX_DELTA, MAX_DELTA))
            if index % 50 == 0 or index == len(names):
                print(f"Train proposals {index}/{len(names)}. Matched ROIs {len(patches)}", flush=True)
    return (
        torch.from_numpy(np.stack(patches)), torch.from_numpy(np.stack(anchors)),
        torch.tensor(np.stack(deltas), dtype=torch.float32), positive_images,
    )


def to_input(data, channels):
    return data[..., :channels].permute(0, 3, 1, 2).contiguous().float().div_(255)


def fit(patches, anchors, targets, channels, epochs):
    torch.manual_seed(SEED)
    model = ROIHead(channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    order_rng = torch.Generator().manual_seed(SEED)
    losses = []
    for epoch in range(epochs):
        loss_sum = 0.0
        for batch in torch.randperm(len(patches), generator=order_rng).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(model(to_input(patches[batch], channels), anchors[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        losses.append(loss_sum / len(patches))
        print(f"{channels} channels epoch {epoch + 1}/{epochs}: {losses[-1]:.5f}", flush=True)
    return model.eval(), losses


def rebuild_baseline(cache_path, flip_path, manifest_sha, stems):
    members = decode_members(load_cache(cache_path, manifest_sha, stems), FIVE)
    with gzip.open(flip_path, "rt", encoding="utf-8") as stream:
        flip = json.load(stream)
    if flip["holdout_sha256"] != manifest_sha or flip["predictions"].keys() != stems:
        raise ValueError("Added A flip cache does not match the holdout.")
    return {
        stem: submit(fuse([
            *[members[member][stem] for member in FIVE],
            [Box(row[0], tuple(row[1:5]), row[5]) for row in flip["predictions"][stem]],
        ], WBF_IOU), 0)
        for stem in stems
    }


@torch.inference_mode()
def evaluate_refinement(dataset, images, baseline, models):
    predictions = {name: {} for name in models}
    use_ir = "rgb_ir" in models
    for image in images:
        stem = image.stem
        bgr, ir = get_pair(dataset, image.name, use_ir)
        height, width = bgr.shape[:2]
        indices = [i for i, box in enumerate(baseline[stem]) if eligible(box, width, height)]
        for name in models:
            predictions[name][stem] = list(baseline[stem])
        if not indices:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        patches, anchors = zip(*[
            make_patch(rgb, ir, proposal_pixels(baseline[stem][i], width, height)) for i in indices
        ])
        patches = torch.from_numpy(np.stack(patches))
        anchors = torch.from_numpy(np.stack(anchors))
        for name, (model, channels) in models.items():
            deltas = model(to_input(patches, channels), anchors).numpy()
            for index, delta in zip(indices, deltas):
                predictions[name][stem][index] = refine_box(baseline[stem][index], delta)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Extracted Train2000 directory")
    source.add_argument("--dataset-zip", type=Path, help="Train2000 ZIP with visible/, infrared/, and labels/ at its root")
    parser.add_argument("--train-list", type=Path, default=Path(".e02-split/multimodal_train_70.txt"))
    parser.add_argument("--val-list", type=Path, default=Path(".e02-split/multimodal_val_30.txt"))
    parser.add_argument("--cache", type=Path, default=Path("runs/val/bt1ab-candidate-eval/candidates.json.gz"))
    parser.add_argument("--tta-dir", type=Path, default=Path("runs/val/bt1-followups/tta"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--detector-device", default="cpu")
    parser.add_argument("--rgb-only", action="store_true")
    args = parser.parse_args()
    if min(args.train_images, args.epochs) <= 0:
        parser.error("Train image and epoch counts must be positive.")

    started = perf_counter()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    images = validation_images(args.val_list, Path("."))
    stems = dict.fromkeys(p.stem for p in images).keys()
    names = train_names(args.train_list, stems, args.train_images)
    manifest_sha = sha256(args.val_list.read_bytes()).hexdigest()
    train_sha = sha256(args.train_list.read_bytes()).hexdigest()
    if train_sha != SPLIT_HASHES["multimodal_train_70.txt"] or manifest_sha != SPLIT_HASHES["multimodal_val_30.txt"]:
        raise ValueError("Train or validation manifest differs from the fixed 1400/600 split.")
    reference = json.loads((args.tta_dir / "comparison.json").read_text(encoding="utf-8"))
    if reference["holdout_sha256"] != manifest_sha:
        raise ValueError("Reference comparison uses a different holdout.")
    expected = reference["cases"]["six_plus_a_flip"]["metrics"]
    args.output.mkdir()
    config = {
        "dataset": str(args.dataset or args.dataset_zip), "holdout_sha256": manifest_sha,
        "train_manifest_sha256": train_sha, "holdout_images": len(images), "train_images": len(names),
        "train_detector": str(B), "train_detector_options": INFERENCE, "detector_device": args.detector_device,
        "head_device": "cpu", "epochs": args.epochs, "seed": SEED, "rgb_only": args.rgb_only,
        "roi_size": ROI_SIZE, "roi_context": CONTEXT, "min_match_iou": MIN_MATCH_IOU,
        "min_pixels": MIN_PIXELS, "min_conf": MIN_CONF, "max_delta": MAX_DELTA,
        "max_train_rois_per_image": MAX_TRAIN_ROIS_PER_IMAGE, "batch_size": BATCH_SIZE,
        "baseline_cache": str(args.cache), "baseline_tta_dir": str(args.tta_dir), "baseline_wbf_iou": WBF_IOU,
    }
    write_json(args.output / "config.json", config)
    source = nullcontext(args.dataset) if args.dataset is not None else ZipFile(args.dataset_zip)
    with source as root:
        dataset = root if isinstance(root, Path) else ZipPath(root)
        truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
        baseline = rebuild_baseline(args.cache, args.tta_dir / "a1024_flip.json.gz", manifest_sha, stems)
        control = measure_case(args.output, "six_baseline", baseline, stems, truth, expected)
        if any(not isclose(control["metrics"][key], value, abs_tol=1e-10) for key, value in expected.items()):
            raise ValueError(f"Rebuilt six-member baseline differs from the recorded run: {control['metrics']} vs {expected}")
        del truth  # fit receives only training labels and features.
        patches, anchors, targets, positive_images = make_training_data(
            dataset, names, args.detector_device, args.output / "training_candidates.jsonl.gz", not args.rgb_only,
        )
        models, training = {}, {}
        pairs = (("rgb", 3),) if args.rgb_only else (("rgb", 3), ("rgb_ir", 4))
        for name, channels in pairs:
            model, losses = fit(patches, anchors, targets, channels, args.epochs)
            models[name] = (model, channels)
            training[name] = {"channels": channels, "loss_by_epoch": losses}
            torch.save(model.state_dict(), args.output / f"{name}.pt")
        refined = evaluate_refinement(dataset, images, baseline, models)
        truth = {stem: read_labels(dataset / "labels" / f"{stem}.txt")[0] for stem in stems}
        cases = {"six_baseline": control}
        for name, predictions in refined.items():
            cases[name] = measure_case(args.output, name, predictions, stems, truth, expected)
            cases[name]["updated_boxes"] = sum(
                old.xywh != new.xywh for stem in stems for old, new in zip(baseline[stem], predictions[stem])
            )
    if "rgb_ir" in cases:
        cases["rgb_ir"]["delta_vs_rgb_pp"] = delta_pp(cases["rgb_ir"]["metrics"], cases["rgb"]["metrics"])
    for case in cases.values():
        case["delta_vs_six_pp"] = case.pop("delta_vs_verified_four_pp")
    write_json(args.output / "comparison.json", {
        **config, "train_images_with_matches": positive_images, "train_rois": len(patches),
        "training": training, "cases": cases,
        "total_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
