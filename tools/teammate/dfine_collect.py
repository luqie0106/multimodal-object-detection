"""Collect holdout candidates from a trained original D-FINE checkpoint, in the same cache format as route2_f1_collect.py.

Run with the D-FINE venv and PYTHONPATH containing both the D-FINE repo (for `src`) and this repo (for the scorer helpers).
Follows D-FINE's own torch_inf.py: RGB visible image, direct resize to size x size (no letterbox), EMA weights, deploy mode,
top-300 queries by sigmoid score. Boxes are clipped to the image and written as normalized cx, cy, w, h plus score, class id
0..11 in CLASSES order. Nothing is cut to Top-100 and no score threshold is applied beyond the model's 300 queries.
"""

import argparse
import sys
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import torch
import torchvision.transforms as T
from PIL import Image

from e05_competition_eval import Box, write_json
from r4b_collect_candidates import HOLDOUT_HASH, digest, inputs, save_candidates

DFINE_ROOT = Path("/root/autodl-tmp/dfine_work/D-FINE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="last.pth or best_stg*.pth (EMA weights are used)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/Train2000"))
    parser.add_argument("--rgbir", action="store_true", help="6-channel RGB+IR model (DFINERGBIR); the IR image is read from <dataset>/infrared with the same file name")
    parser.add_argument("--ir-override", choices=("none", "zero", "prev"), default="none", help="--rgbir diagnostics: zero IR, or the previous image's IR")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="Debug only: first N images; refused for a real cache")
    args = parser.parse_args()
    candidate, sidecar = args.output / f"{args.name}.json.gz", args.output / f"{args.name}.json"
    if candidate.exists() or sidecar.exists():
        raise FileExistsError(candidate)
    sys.path.insert(0, str(DFINE_ROOT))
    if args.rgbir:  # 6-channel model: register the RGB+IR classes before the config is built
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import dfine_rgbir_model  # noqa: E402
    from src.core import YAMLConfig  # noqa: E402

    cfg = YAMLConfig(str(args.config), resume=str(args.checkpoint), eval_spatial_size=[args.size, args.size])
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    # decoder.anchors / decoder.valid_mask are buffers generated from eval_spatial_size at construction, not learned weights;
    # when the export size differs from 640 keep the regenerated ones and demand an exact match for everything else.
    derived = {"decoder.anchors", "decoder.valid_mask"}
    current = cfg.model.state_dict()
    mismatched = {k for k, v in state.items() if k in current and current[k].shape != v.shape}
    if mismatched - derived:
        raise ValueError(f"Checkpoint shapes differ beyond the size-derived buffers: {sorted(mismatched - derived)[:5]}")
    missing, unexpected = cfg.model.load_state_dict({k: v for k, v in state.items() if k not in mismatched}, strict=False)
    if unexpected or set(missing) - derived:
        raise ValueError(f"State dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    class Deploy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, sizes):
            return self.postprocessor(self.model(images), sizes)

    model = Deploy().to(args.device).eval()
    images, image_hash = inputs("holdout", args.dataset.resolve(strict=True))
    if args.limit:
        images = images[:args.limit]
    transform = T.Compose([T.Resize((args.size, args.size)), T.ToTensor()])  # same direct resize for RGB and IR
    predictions, started = {}, perf_counter()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    prev_ir = None
    with torch.no_grad():
        for index, image in enumerate(images, 1):
            frame = Image.open(image).convert("RGB")
            w, h = frame.size
            if args.rgbir:
                ir = Image.open(image.parent.parent / "infrared" / image.name).convert("RGB")
                if ir.size != frame.size:
                    raise ValueError(f"RGB/IR size differ: {image}")
                ir_t = transform(ir)
                if args.ir_override == "zero":
                    ir_t = torch.zeros_like(ir_t)
                elif args.ir_override == "prev":
                    ir_t, prev_ir = (prev_ir if prev_ir is not None else ir_t), ir_t
                x = torch.cat([transform(frame), ir_t], 0).unsqueeze(0).to(args.device)
            else:
                x = transform(frame).unsqueeze(0).to(args.device)
            labels, boxes, scores = model(x, torch.tensor([[w, h]], device=args.device))
            rows = []
            for label, box, score in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist()):
                x1, y1, x2, y2 = min(1.0, max(0.0, box[0] / w)), min(1.0, max(0.0, box[1] / h)), \
                    min(1.0, max(0.0, box[2] / w)), min(1.0, max(0.0, box[3] / h))
                if x2 > x1 and y2 > y1 and 0 <= int(label) < 12:
                    rows.append(Box(int(label), ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), float(score)))
            predictions[image.stem] = rows
            if index % 100 == 0:
                print(f"{args.name}: {index}/{len(images)}", flush=True)
    seconds = perf_counter() - started
    if args.limit:
        print(f"debug run: {len(predictions)} images, {sum(map(len, predictions.values()))} boxes, {seconds:.1f}s; no cache written")
        return
    if len(predictions) != 600:
        raise ValueError("Prediction IDs differ from the 600 holdout images")
    args.output.mkdir(parents=True, exist_ok=True)
    staged = candidate.with_suffix(".gz.tmp")
    save_candidates(staged, predictions)
    staged.replace(candidate)
    counts = [len(rows) for rows in predictions.values()]
    write_json(sidecar, {
        "status": "complete", "run": args.name, "model": "D-FINE RGB+IR (DFINERGBIR, 6-channel)" if args.rgbir else "D-FINE (original, COCO-pretrained fine-tune)",
        "checkpoint": args.checkpoint.as_posix(), "checkpoint_sha256": digest(args.checkpoint),
        "config": args.config.as_posix(), "config_sha256": digest(args.config), "ir_override": args.ir_override, "imgsz": args.size, "preprocess": "direct resize",
        "image_count": len(images), "image_list_sha256": image_hash, "holdout_sha256": HOLDOUT_HASH,
        "candidate_sha256": digest(candidate), "candidate_bytes": candidate.stat().st_size,
        "candidates_total": sum(counts), "candidates_mean_per_image": sum(counts) / len(counts),
        "candidates_max_per_image": max(counts), "inference_seconds": seconds,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if args.device.startswith("cuda") else None,
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(), "num_top_queries": 300, "train_holdout_disjoint": {"train_images": 1400, "holdout_images": 600, "overlap": 0,
                                                           "source": "COCO JSON from the fixed .e02-split lists"},
    })
    print(f"{args.name}: {len(images)} images, {sum(counts)} candidates, {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
