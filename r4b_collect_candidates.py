"""Collect R4-B holdout or frozen Test1000 candidates one channel at a time."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
from platform import python_version
from time import perf_counter

from e05_competition_eval import Box, CLASSES, MAX_BOXES, valid_box, validation_images, write_json
from e06_inference_eval import INFERENCE
from make_results_zip import IMAGE_SUFFIXES, check_archive, horizontal_flip_predictor, write_archive
from postproc_eval import fuse, submit


@dataclass(frozen=True)
class Channel:
    model: str
    imgsz: int
    flip: bool = False
    grid: int = 0


HOLDOUT_HASH = "eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa"
VAL = Path(".e02-split/multimodal_val_30.txt")
WBF_IOU = 0.75
PROTOCOL = "r4b-p0-v1"
FROZEN_CONFIG = Path(__file__).resolve().with_name("mmd_r4b_frozen.json")
FROZEN_RECIPES = ("baseline", "best", "lowcost")
RUNTIME_FILES = ("r4b_collect_candidates.py", "e05_competition_eval.py", "e06_inference_eval.py",
                 "make_results_zip.py", "postproc_eval.py")
SOUP_INITIALIZATION_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
MODEL_ROOT = Path("runs/rgbdt")
WEIGHTS = {
    "a": (MODEL_ROOT / "bt1-rgbdt-yolo11s-1024-b4-60ep/weights/best.pt",
          "d83f2c95df6ef35e4a40a8a73cc33e13e23651ed7d8818f0e6e11b47162de2bf"),
    "b": (MODEL_ROOT / "bt1-rgb-yolo11s-1024-b4-60ep/weights/best.pt",
          "537cb7cd3f2e786ef1eceaa06fe2a1076c13911f0f428c9db006a72f5e50369d"),
    "r0": (MODEL_ROOT / "mmd-r3-r0-rgb-1024-b4-150ep-seed0/weights/best.pt",
           "3200a1eb127fbd79e072ae93ddc14bbe7a70ae5d73b2211acda73732927a969d"),
    "r1": (MODEL_ROOT / "mmd-r3-r1-rgb-1280-b4-150ep-seed0/weights/best.pt",
           "b10daf8eac0c70b1f7302497a810041e5a9487a43fee9c4538958942de1a972b"),
    "b2long": (MODEL_ROOT / "mmd-r3-b2-rgb-1024-b4-150ep-seed1/weights/best.pt",
               "5145b081a3f35bfa455a27c655c0f0b933caa99a2ddf84428a5c4a1ebb55f195"),
}
SOUP_PARENTS = {
    "soup_r0_r1": ("r0", "r1"),
    "soup_r0_b2long": ("r0", "b2long"),
}
HOLDOUT_CHANNELS = {
    "r0_1280": Channel("r0", 1280),
    "r1_1024": Channel("r1", 1024),
    "r1_1280_flip": Channel("r1", 1280, flip=True),
    "r1_1408": Channel("r1", 1408),
    "r1_1536": Channel("r1", 1536),
    "r1_tiles_2x2": Channel("r1", 704, grid=2),
    "r1_tiles_3x3": Channel("r1", 512, grid=3),
    "soup_r0_r1_1024": Channel("soup_r0_r1", 1024),
    "soup_r0_r1_1280": Channel("soup_r0_r1", 1280),
    "b2long_1280": Channel("b2long", 1280),
    "soup_r0_b2long_1024": Channel("soup_r0_b2long", 1024),
    "soup_r0_b2long_1280": Channel("soup_r0_b2long", 1280),
}
TEST_CHANNELS = {
    "a1024": Channel("a", 1024),
    "b2long_1024": Channel("b2long", 1024),
    "a1152": Channel("a", 1152),
    "b1152": Channel("b", 1152),
    "b1024_flip": Channel("b", 1024, flip=True),
    "a1024_flip": Channel("a", 1024, flip=True),
    "r0_1024": Channel("r0", 1024),
    "r1_1280": Channel("r1", 1280),
}
CHANNELS = {"holdout": HOLDOUT_CHANNELS, "test": TEST_CHANNELS}
DATASETS = {"holdout": Path("datasets/Train2000"), "test": Path("datasets/Test1000")}
OUTPUTS = {"holdout": Path("runs/val/mmd-r4b-p0"), "test": Path("runs/val/mmd-test1000-baseline")}
TILE_OVERLAP = 0.20
TILE_EDGE_PIXELS = 1.0
TILE_NMS_IOU = INFERENCE["iou"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_candidates(path, predictions):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({stem: [[box.category, *box.xywh, box.confidence] for box in rows]
                   for stem, rows in predictions.items()}, stream, separators=(",", ":"), allow_nan=False)


def runtime_files(root):
    vendor = root / "ultralytics"
    files = sorted((p.relative_to(root) for p in vendor.rglob("*")
                    if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".html", ".typed"}
                    and "splits" not in p.relative_to(vendor).parts), key=Path.as_posix)
    return [*map(Path, RUNTIME_FILES), *files]


def runtime_sha256(root):
    fingerprint = sha256()
    for path in runtime_files(root):
        fingerprint.update(f"{path.as_posix()} {digest(root / path)}\n".encode("utf-8"))
    return fingerprint.hexdigest()


def test_recipe(name, config_path=FROZEN_CONFIG):
    config = json.loads(config_path.read_bytes())
    recipe = config["versions"][name]
    known_channels = TEST_CHANNELS | HOLDOUT_CHANNELS
    settings = {
        "classes": list(CLASSES), "image_count": 1000, "inference": {k: v for k, v in INFERENCE.items() if k != "imgsz"},
        "tile": {"overlap": TILE_OVERLAP, "edge_pixels": TILE_EDGE_PIXELS, "nms_iou": TILE_NMS_IOU},
        "wbf": {"iou": WBF_IOU, "conf_type": "avg", "allows_overflow": False, "top": MAX_BOXES},
    }
    if config["settings"] != settings:
        raise ValueError("Frozen inference settings differ from the tested runtime")
    channels = {}
    weights = []
    for member in recipe["members"]:
        channel_name = member["channel"]
        channel = Channel(member["model"], member["imgsz"], member["flip"], member["grid"])
        weight = member["wbf_weight"]
        if channel_name in channels or known_channels[channel_name] != channel or not isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid frozen member {channel_name}")
        checkpoint, expected = WEIGHTS[channel.model]
        spec = config["models"][channel.model]
        if spec["checkpoint"] != checkpoint.as_posix() or spec["sha256"] != expected:
            raise ValueError(f"Frozen checkpoint differs: {channel.model}")
        channels[channel_name] = channel
        weights.append(weight)
    return {**recipe, "channels": channels, "weights": weights, "configuration_sha256": digest(config_path),
            "source_base_commit": config["source_base_commit"], "runtime_sha256": config["runtime_sha256"]}


def candidate_root(output, recipe):
    return (output.parent / "mmd-test1000-candidates-v1" if recipe else output) / "candidates"


def inputs(scope, dataset):
    if scope == "holdout":
        if digest(VAL) != HOLDOUT_HASH:
            raise ValueError("The historical holdout manifest has changed")
        images = validation_images(VAL, dataset)
    else:
        images = sorted(
            path for path in (dataset / "visible").rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if len(images) != 1000 or len({p.stem.casefold() for p in images}) != 1000:
            raise ValueError("Expected 1,000 distinct visible image stems in Test1000")
    for image in images:
        if not image.is_file():
            raise FileNotFoundError(image)
    if scope == "test":
        for image in images:
            relative = image.relative_to(dataset / "visible")
            for modality in ("infrared", "depth"):
                paired = dataset / modality / relative
                if not paired.is_file():
                    raise FileNotFoundError(paired)
    fingerprint = sha256()
    for image in images:
        fingerprint.update(f"{image.relative_to(dataset).as_posix()}\n".encode("utf-8"))
    return images, fingerprint.hexdigest()


def weight_record(channel, output):
    name = channel.model
    if name in WEIGHTS:
        return WEIGHTS[name]
    manifest = output / "soups" / f"{name}.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if (record["soup"] != name or record["weights"] != [0.5, 0.5]
            or record["initialization_sha256"] != SOUP_INITIALIZATION_SHA256
            or record["parents"] != {parent: WEIGHTS[parent][1] for parent in SOUP_PARENTS[name]}):
        raise ValueError(f"Soup manifest differs from the registered recipe: {manifest}")
    return manifest.with_suffix(".pt"), record["checkpoint_sha256"]


def checked_weight(channel, output=OUTPUTS["holdout"]):
    path, expected = weight_record(channel, output)
    if digest(path) != expected:
        raise ValueError(f"Checkpoint SHA-256 differs from the frozen record: {path}")
    return path


def axis_tiles(length, count):
    # Solve length = tile + (count-1)*tile*(1-overlap), then snap the last tile to the border.
    extent = round(length / (1 + (count - 1) * (1 - TILE_OVERLAP)))
    starts = [round(index * (length - extent) / (count - 1)) for index in range(count)]
    centers = [start + extent / 2 for start in starts]
    cuts = [0, *((a + b) / 2 for a, b in zip(centers, centers[1:])), length]
    return [(start, start + extent, cuts[i], cuts[i + 1]) for i, start in enumerate(starts)]


def tiles(width, height, count):
    return [
        ((x1, y1, x2, y2), (core_x1, core_y1, core_x2, core_y2))
        for y1, y2, core_y1, core_y2 in axis_tiles(height, count)
        for x1, x2, core_x1, core_x2 in axis_tiles(width, count)
    ]


def map_tile_box(box, rect, core, width, height):
    """Map a crop box to the original frame and reject off-core seam clipping."""
    x0, y0, right, bottom = rect
    tw, th = right - x0, bottom - y0
    x1, y1, x2, y2 = (
        min(max(value * size, 0.0), size)
        for value, size in zip(box.xyxy, (tw, th, tw, th))
    )
    distances = (x1, y1, tw - x2, th - y2)
    center_x, center_y = x0 + (x1 + x2) / 2, y0 + (y1 + y2) / 2
    l, t, r, b = core
    inside = l <= center_x < r and t <= center_y < b
    interior = (x0 > 0, y0 > 0, right < width, bottom < height)
    near_seam = any(edge and dist <= TILE_EDGE_PIXELS for edge, dist in zip(interior, distances))
    mapped = Box(box.category, (center_x / width, center_y / height, (x2 - x1) / width, (y2 - y1) / height),
                 box.confidence)
    if not valid_box(mapped):
        return None, "invalid"
    if near_seam and not inside:
        return None, "seam"
    return mapped, [round(distance, 4) for distance in distances]


def tile_nms(boxes):
    import torch
    from ultralytics.utils.nms import TorchNMS

    if not boxes:
        return []
    return TorchNMS.batched_nms(
        torch.tensor([box.xyxy for box in boxes]), torch.tensor([box.confidence for box in boxes]),
        torch.tensor([box.category for box in boxes]), TILE_NMS_IOU,
    ).tolist()


def read_predictions(result):
    return [
        Box(int(category), tuple(xywh), conf)
        for category, xywh, conf in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist(),
                                        result.boxes.conf.tolist())
    ]


def metadata(scope, name, images, images_hash, *, output=OUTPUTS["holdout"], recipe=None):
    channel = (recipe["channels"] if recipe else CHANNELS[scope])[name]
    checkpoint, weight_sha = weight_record(channel, output)
    if channel.model in SOUP_PARENTS:
        checkpoint = OUTPUTS["holdout"] / "soups" / checkpoint.name
    record = {
        "protocol": PROTOCOL, "scope": scope, "channel": name, "image_count": len(images),
        "image_list_sha256": images_hash, "holdout_sha256": HOLDOUT_HASH if scope == "holdout" else None,
        "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": weight_sha,
        "imgsz": channel.imgsz, "flip": channel.flip, "grid": channel.grid,
        "inference_options": {**INFERENCE, "imgsz": channel.imgsz},
    }
    if recipe:
        record["runtime_sha256"] = recipe["runtime_sha256"]
    return record


def load_cached(root, expected, *, load_rows=False):
    name = expected["channel"]
    path = root / f"{name}.json.gz"
    sidecar = root / f"{name}.json"
    if not sidecar.is_file():
        return None
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if (record.get("status") != "complete" or any(record.get(key) != value for key, value in expected.items())
            or digest(path) != record["candidate_sha256"]):
        raise ValueError(f"Recorded candidate does not match this frozen run: {sidecar}")
    if expected["grid"] and digest(root / f"{name}.tiles.json.gz") != record["tile_provenance_sha256"]:
        raise ValueError(f"Recorded tile provenance differs: {sidecar}")
    if not load_rows:
        return record
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    return record, {stem: [Box(row[0], tuple(row[1:5]), row[5]) for row in boxes] for stem, boxes in rows.items()}


def preflight(scope, dataset, device, recipe=None):
    import torch
    import ultralytics
    from ensemble_boxes import weighted_boxes_fusion
    from ultralytics.utils.nms import TorchNMS

    images, fingerprint = inputs(scope, dataset)
    expected = Path(__file__).resolve().parent / "ultralytics" / "__init__.py"
    if Path(ultralytics.__file__).resolve() != expected:
        raise ValueError(f"Wrong Ultralytics: {ultralytics.__file__}")
    if not device.isdecimal() or int(device) >= torch.cuda.device_count():
        raise ValueError(f"Expected an existing CUDA device index, got {device}")
    channels = recipe["channels"] if recipe else CHANNELS[scope]
    mandatory = ("r0", "r1") if scope == "holdout" else dict.fromkeys(item.model for item in channels.values())
    for name in mandatory:
        path = checked_weight(Channel(name, 1024))
        print(f"{path.as_posix()} SHA-256 verified")
    properties = torch.cuda.get_device_properties(int(device))
    print(f"{scope}: {len(images)} inputs, list_sha256={fingerprint}; {properties.name}, VRAM={properties.total_memory}")
    print(f"FP32 batch 1; candidate imgsz={sorted({item.imgsz for item in channels.values()})}")
    if recipe:
        print(f"version={recipe['version']} config={recipe['configuration_sha256']} code={recipe['runtime_sha256']}")


def collect_channel(scope, name, dataset, output, device, stop_file, recipe=None):
    channel = (recipe["channels"] if recipe else CHANNELS[scope])[name]
    images, images_hash = inputs(scope, dataset)
    root = candidate_root(output, recipe)
    record = metadata(scope, name, images, images_hash, output=output, recipe=recipe)
    if load_cached(root, record) is not None:
        print(f"{name}: completed candidate cache verified and reused", flush=True)
        return
    checkpoint = checked_weight(channel, output)

    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils.patches import imread

    if not device.isdecimal():
        raise ValueError(f"Expected a CUDA device index, got {device}")
    cuda = int(device)
    started = perf_counter()
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info(cuda)
    print(f"{name}: CUDA free/total bytes {free}/{total} before model load", flush=True)
    torch.cuda.reset_peak_memory_stats(cuda)
    model = YOLO(str(checkpoint))
    if (model.task != "detect" or model.names != dict(enumerate(CLASSES))
            or (model.model.yaml.get("channels") == 7) != (channel.model == "a")):
        raise ValueError(f"Unexpected detector task, modality or official class order: {checkpoint}")
    stride = int(model.model.stride.max())
    if channel.imgsz % stride:
        raise ValueError(f"imgsz {channel.imgsz} must match checkpoint stride {stride}")
    parent = horizontal_flip_predictor() if channel.flip else DetectionPredictor
    shapes = Counter()

    class MeasuredPredictor(parent):
        def preprocess(self, images):
            tensor = super().preprocess(images)
            batch, _, height, width = tensor.shape
            if batch != 1 or max(height, width) > channel.imgsz or height % stride or width % stride:
                raise ValueError(f"Unexpected preprocessed input shape: {tuple(tensor.shape)}")
            shapes[(height, width)] += 1
            return tensor

    inference_wall = gpu_inference = 0.0

    def predict(source):
        nonlocal inference_wall, gpu_inference
        start = perf_counter()
        result = model.predict(source, predictor=MeasuredPredictor, device=device, save=False, verbose=False,
                               **record["inference_options"])[0]
        inference_wall += perf_counter() - start
        gpu_inference += result.speed["inference"] / 1000
        return result

    predictions, tile_details = {}, {}
    try:
        for index, image in enumerate(images, 1):
            if stop_file is not None and stop_file.is_file():
                print(f"{name}: stopped at image boundary {index}/{len(images)}", flush=True)
                raise SystemExit(75)
            if not channel.grid:
                result = predict([str(image)] if channel.model == "a" else str(image))
                if Path(result.path).stem != image.stem:
                    raise ValueError(f"Prediction path {result.path} does not match {image}")
                predictions[image.stem] = read_predictions(result)
            else:
                original = imread(str(image))
                if original is None:
                    raise ValueError(f"Unable to decode {image}")
                height, width = original.shape[:2]
                grid = tiles(width, height, channel.grid)
                rows, origins, drops = [], [], Counter()
                for tile_id, (rect, core) in enumerate(grid):
                    x1, y1, x2, y2 = rect
                    for box in read_predictions(predict(original[y1:y2, x1:x2].copy())):
                        mapped, edges = map_tile_box(box, rect, core, width, height)
                        if mapped is None:
                            drops[edges] += 1
                        else:
                            rows.append(mapped)
                            origins.append([tile_id, edges])
                kept = tile_nms(rows)
                drops["overlap_nms"] = len(rows) - len(kept)
                predictions[image.stem] = [rows[i] for i in kept]
                tile_details[image.stem] = {
                    "original_wh": [width, height], "tiles_xyxy": [rect for rect, _ in grid],
                    "ownership_xyxy": [core for _, core in grid], "discarded": dict(drops),
                    "source_tile_and_ltrb_edge_px": [origins[i] for i in kept],
                }
            if index % 100 == 0:
                print(f"{name}: {index}/{len(images)}", flush=True)
    finally:
        allocated = torch.cuda.max_memory_allocated(cuda)
        reserved = torch.cuda.max_memory_reserved(cuda)
        print(f"{name}: {sum(shapes.values())} forwards, wall={inference_wall:.2f}s, "
              f"forward={gpu_inference:.2f}s, peak allocated={allocated}, reserved={reserved}", flush=True)

    seconds = perf_counter() - started
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / f"{name}.json.gz"
    staged = candidate.with_suffix(".gz.tmp")
    save_candidates(staged, predictions)
    staged.replace(candidate)
    if channel.grid:
        details = root / f"{name}.tiles.json.gz"
        staged = details.with_suffix(".gz.tmp")
        with gzip.open(staged, "wt", encoding="utf-8") as stream:
            json.dump(tile_details, stream, separators=(",", ":"))
        staged.replace(details)
        record["tile_provenance_sha256"] = digest(details)
        record["tile_options"] = {"overlap": TILE_OVERLAP, "edge_pixels": TILE_EDGE_PIXELS, "nms_iou": TILE_NMS_IOU}
    record.update({
        "candidate_sha256": digest(candidate), "status": "complete", "seconds": seconds,
        "metrics": {
            "inference_wall_seconds": inference_wall, "gpu_inference_seconds": gpu_inference,
            "input_pixels": sum(height * width * count for (height, width), count in shapes.items()),
            "device_free_bytes_before_model": free, "device_total_bytes": total,
            "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
            "actual_input_shapes": {f"{h}x{w}": n for (h, w), n in sorted(shapes.items())},
        },
    })
    sidecar = root / f"{name}.json"
    staged = sidecar.with_suffix(".json.tmp")
    write_json(staged, record)
    staged.replace(sidecar)


def package_test(dataset, output, recipe=None):
    images, images_hash = inputs("test", dataset)
    stems = [image.stem for image in images]
    channels = recipe["channels"] if recipe else TEST_CHANNELS
    weights = recipe["weights"] if recipe else None
    root = candidate_root(output, recipe)
    inputs_by_channel = {}
    records = {}
    for name in channels:
        expected = metadata("test", name, images, images_hash, recipe=recipe)
        cached = load_cached(root, expected, load_rows=True)
        if cached is None:
            raise FileNotFoundError(root / f"{name}.json")
        records[name], inputs_by_channel[name] = cached
        if inputs_by_channel[name].keys() != set(stems):
            raise ValueError(f"{name}: Test1000 candidate image IDs differ")

    archive = output / "results.zip"
    report = output / "submission_manifest.json"
    provenance = {key: recipe[key] for key in ("version", "configuration_sha256", "runtime_sha256", "source_base_commit")} if recipe else {}
    if report.is_file():
        recorded = json.loads(report.read_text(encoding="utf-8"))
        if (digest(archive) != recorded["archive_sha256"]
                or recorded["members"] != list(records.values())
                or any(recorded[key] != value for key, value in provenance.items())
                or (recipe and digest(output / "test_ids.json") != recorded["test_ids_sha256"])):
            raise ValueError(f"Existing Test1000 package does not match the frozen candidates: {archive}")
        print(f"Verified existing {archive}", flush=True)
        return
    final = {
        stem: submit(fuse([predictions[stem] for predictions in inputs_by_channel.values()], WBF_IOU, weights), 0)
        for stem in stems
    }
    output.mkdir(parents=True, exist_ok=True)
    if recipe:
        import cv2
        import torch
        import ultralytics

        ids = output / "test_ids.json"
        staged_ids = ids.with_suffix(".json.tmp")
        write_json(staged_ids, sorted(image.relative_to(dataset).as_posix() for image in images))
        staged_ids.replace(ids)
        provenance["test_ids_sha256"] = digest(ids)
        provenance["environment"] = {
            "python": python_version(), "torch": torch.__version__, "opencv": cv2.__version__,
            "ultralytics_fork": ultralytics.__version__,
            **{name: version(name) for name in ("numpy", "torchvision", "ensemble-boxes")},
        }
    staged = archive.with_suffix(".zip.tmp")
    write_archive(final, staged)
    parsed = check_archive(staged, stems)
    staged.replace(archive)
    report_staged = report.with_suffix(".json.tmp")
    write_json(report_staged, {
        "scope": "Test1000", "protocol": PROTOCOL, "images": len(parsed), "image_list_sha256": images_hash,
        "boxes": sum(map(len, parsed.values())), "wbf_iou": WBF_IOU, "weights": weights or [1] * len(records),
        "max_submission_boxes": 100, "members": list(records.values()), "archive_sha256": digest(archive),
        **provenance,
    })
    report_staged.replace(report)
    print(f"{archive}: {len(parsed)} TXT files, {sum(map(len, parsed.values()))} boxes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "collect", "package", "predict"))
    parser.add_argument("--scope", choices=CHANNELS, required=True)
    parser.add_argument("--channel")
    parser.add_argument("--device", default="0")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recipe", choices=FROZEN_RECIPES)
    args = parser.parse_args()
    dataset = args.dataset or DATASETS[args.scope]
    if args.recipe and args.scope != "test":
        parser.error("--recipe only applies to Test1000")
    recipe = test_recipe(args.recipe) if args.recipe else None
    if recipe and recipe["runtime_sha256"] != runtime_sha256(Path(__file__).resolve().parent):
        raise ValueError("Runtime SHA-256 differs from the frozen configuration; sync the inference source")
    output = args.output or (OUTPUTS["test"].parent / f"mmd-test1000-{recipe['version']}" if recipe
                             else OUTPUTS[args.scope])
    if args.mode == "predict":
        if not recipe:
            parser.error("predict requires --scope test and a frozen --recipe")
        preflight("test", dataset, args.device, recipe)
        for name in recipe["channels"]:
            collect_channel("test", name, dataset, output, args.device, args.stop_file, recipe)
        package_test(dataset, output, recipe)
    elif args.mode == "preflight":
        preflight(args.scope, dataset, args.device, recipe)
    elif args.mode == "collect":
        channels = recipe["channels"] if recipe else CHANNELS[args.scope]
        if args.channel not in channels:
            parser.error(f"--channel must be one of {', '.join(channels)}")
        collect_channel(args.scope, args.channel, dataset, output, args.device, args.stop_file, recipe)
    elif args.scope == "test":
        package_test(dataset, output, recipe)
    else:
        parser.error("package requires --scope test")


if __name__ == "__main__":
    main()
