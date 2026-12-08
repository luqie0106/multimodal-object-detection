"""H600-only RT-DETR view diagnostics around frozen F1 + RT1400.

Only collect performs CUDA inference for additional raw views. Existing RT1024
candidates and F1 caches are provenance-checked and reused byte-for-byte.
"""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "mmd_r11_rt_views.json"
DEFAULT_VAL = ROOT / ".e02-split/multimodal_val_30.txt"
DEFAULT_DATASET = ROOT / "datasets/Train2000"
DEFAULT_RUN = "mmd-r7-rtdetr-20261126-101940-night"
DEFAULT_RT_CACHE = ROOT / "runs/val/mmd-r7-rtdetr-jobs/job-20261126-101940/candidate-export"
FROZEN_ENHANCED_MAP = 0.5298393701059879
PROTOCOL = "mmd-r11-rt-views-h600-v1"
PREDICTION_OPTIONS = {"conf": .001, "max_det": 300, "batch": 1, "half": False,
                      "rect": False, "device": "0", "save": False, "verbose": False}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def config_record(path=CONFIG):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get("schema") != PROTOCOL or data.get("view_sizes") != {"original": 1024, "flip": 1024, "highres": 1280}:
        raise ValueError("R11 route config differs from the frozen view protocol")
    if data.get("fixed_rt_weight") != 4 or data.get("wbf_iou") != .75 or data.get("rt_nms_iou") != .70:
        raise ValueError("R11 fixed fusion policy differs")
    if data.get("baseline_parity") != {"case": "frozen_f1_rt1024_w4",
            "expected_AP50-95": FROZEN_ENHANCED_MAP, "tolerance": 1e-7}:
        raise ValueError("R11 frozen F1+RT baseline parity registration differs")
    expected_cases = {name: dict(zip(views, weights)) for name, (views, weights) in fixed_cases().items()}
    if data.get("cases") != expected_cases:
        raise ValueError("R11 case weights differ from the registered fixed comparisons")
    return data, sha256(raw).hexdigest()


def inspect_rt(a):
    from r7_rtdetr_configured import configure
    recipe, _ = configure(a.r7_config)
    if recipe != {"batch": 2, "imgsz": 1024, "workers": 2, "epochs": 100, "nbs": 16, "amp": True}:
        raise ValueError("R11 requires the completed RT1400 1024/batch2/AMP/100 recipe")
    import r7_rtdetr as rt
    run = (ROOT / "runs/rgbdt" / a.rt_run).resolve()
    args = SimpleNamespace(name=a.rt_run, dataset=a.dataset, weights=a.initial_weights)
    checked = rt.inspect_checkpoint(args, run, complete=True)
    if json.loads((run / "r7_rtdetr_complete.json").read_bytes()) != checked:
        raise ValueError("RT completion marker differs from the inspected last.pt")
    if checked.get("train_images") != 1400 or checked.get("validation_images") != 600:
        raise ValueError("R11 only accepts the registered RT1400 train / H600 split")
    return checked


def scope(a):
    import r7_11m_complement as f1
    stems, channels, weights, members = f1.f1_holdout(a.dataset, a.val_list)
    images = __import__("e05_competition_eval").validation_images(a.val_list, a.dataset)
    from r4b_collect_candidates import inputs
    checked_images, image_hash = inputs("holdout", a.dataset)
    if [p.stem for p in images] != stems or images != checked_images or len(stems) != 600:
        raise ValueError("H600 identity differs from frozen F1")
    return images, stems, channels, weights, members, digest(a.val_list), image_hash


def original_rt(a, checked, stems, image_hash):
    report_file = a.rt_cache / "report.json"
    report = json.loads(report_file.read_bytes())
    from e05_competition_eval import CLASSES
    from r4b_collect_candidates import digest as r4_digest
    expected = {"protocol": "r7-rtdetr-candidates-v1", "scope": "holdout", "preview": False,
                "images": 600, "image_stems": stems, "image_list_sha256": image_hash,
                "checkpoint_sha256": checked["checkpoint_sha256"],
                "classes": list(CLASSES), "nms": False,
                "prediction_options": {"imgsz": 1024, "conf": .001, "max_det": 300,
                    "batch": 1, "half": False, "rect": False}}
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Original RT1024 H600 candidate sidecar differs from frozen RT protocol")
    cache, archive = a.rt_cache / "candidates.json.gz", a.rt_cache / "results.zip"
    if (r4_digest(cache) != report.get("candidate_sha256")
            or r4_digest(archive) != report.get("archive_sha256")):
        raise ValueError("Original RT1024 cache/archive bytes differ from sidecar")
    from r7_11m_complement import load_rows
    rows = load_rows(cache, stems)
    return report, rows


def verify_extra_cache(path, view, checked, stems, image_hash):
    report_path = path / "report.json"
    report = json.loads(report_path.read_bytes())
    from e05_competition_eval import CLASSES
    from r4b_collect_candidates import digest as r4_digest
    expected = {"protocol": PROTOCOL, "scope": "H600", "view": view,
                "images": len(stems), "image_stems": stems, "image_list_sha256": image_hash,
                "checkpoint_sha256": checked["checkpoint_sha256"], "classes": list(CLASSES),
                "prediction_options": {**PREDICTION_OPTIONS, "imgsz": 1024 if view == "flip1024" else 1280,
                    **({"horizontal_flip_unwarp": "x1,x2 -> W-x2,W-x1"} if view == "flip1024" else {})}}
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{view} sidecar provenance differs")
    cache = path / "candidates.json.gz"
    if r4_digest(cache) != report.get("candidate_sha256"):
        raise ValueError(f"{view} candidate cache bytes differ from sidecar")
    from r7_11m_complement import load_rows
    return report, load_rows(cache, stems)


def preflight(a):
    config, config_hash = config_record(a.config)
    checked = inspect_rt(a)
    images, stems, _, _, _, val_hash, image_hash = scope(a)
    if checked["checkpoint_sha256"] != config["rt_checkpoint_sha256"]:
        raise ValueError("RT checkpoint hash differs from the frozen R11 config")
    report, _ = original_rt(a, checked, stems, image_hash)
    return {"checked": checked, "config": config, "config_sha256": config_hash,
            "original_rt": report, "images": images, "stems": stems, "val_hash": val_hash, "image_hash": image_hash}


def check_stop(path):
    if path is not None and Path(path).is_file():
        raise SystemExit(75)


def _predict_one(model, image, kwargs):
    # Ultralytics retains the predictor instance between calls. Reset it so the
    # horizontal-flip transform cannot leak into the subsequent high-resolution view.
    model.predictor = None
    return model.predict(str(image), **kwargs)[0]


def _flip_predictor():
    from ultralytics.models.rtdetr import RTDETRPredictor
    class HorizontalFlipRTDETRPredictor(RTDETRPredictor):
        def pre_transform(self, images):
            return super().pre_transform([image[:, ::-1].copy() for image in images])
        def postprocess(self, preds, img, orig_imgs):
            results = super().postprocess(preds, img, orig_imgs)
            for result in results:
                coords = result.boxes.xyxy
                width = result.orig_shape[1]
                coords[:, [0, 2]] = width - coords[:, [2, 0]]
            return results
    return HorizontalFlipRTDETRPredictor


def collect(a):
    state = preflight(a)
    checked, stems, images = state["checked"], state["stems"], state["images"]
    from ultralytics import RTDETR
    from r7_rtdetr import candidate_box
    model = RTDETR(checked["path"])
    from e05_competition_eval import CLASSES
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError("RT-DETR class order differs from the official 12 classes")
    image_hash = state["image_hash"]
    a.output.mkdir(parents=True, exist_ok=True)
    for view, size, flip in (("flip1024", 1024, True), ("highres1280", 1280, False)):
        out = a.output / view
        if out.exists():
            verify_extra_cache(out, view, checked, stems, image_hash)
            print(f"Verified existing {view} cache; no inference", flush=True)
            continue
        kwargs = {**PREDICTION_OPTIONS, "imgsz": size}
        if flip:
            kwargs["predictor"] = _flip_predictor()
        rows = {}
        for index, image in enumerate(images, 1):
            check_stop(a.stop_file)
            result = _predict_one(model, image, kwargs) if index == 1 else model.predict(str(image), **kwargs)[0]
            if Path(result.path).stem != image.stem:
                raise ValueError(f"RT-DETR result path mismatch: {image}")
            rows[image.stem] = [box for category, coords, conf in zip(
                result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())
                if (box := candidate_box(int(category), coords, conf)) is not None]
            if index % 100 == 0:
                print(f"R11 {view}: {index}/600", flush=True)
        from r4b_collect_candidates import save_candidates
        out.mkdir(parents=True, exist_ok=False)
        cache = out / "candidates.json.gz"
        save_candidates(cache, rows)
        report = {"protocol": PROTOCOL, "scope": "H600", "view": view, "images": len(stems),
                  "image_stems": stems, "image_list_sha256": image_hash,
                  "checkpoint_sha256": checked["checkpoint_sha256"], "classes": list(CLASSES),
                  "prediction_options": kwargs | {"predictor": "horizontal-flip-unwarp-v1"} if flip else kwargs,
                  "candidate_sha256": digest(cache)}
        # Keep prediction options canonical (without predictor's Python type).
        report["prediction_options"] = {**PREDICTION_OPTIONS, "imgsz": size,
            **({"horizontal_flip_unwarp": "x1,x2 -> W-x2,W-x1"} if flip else {})}
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return state


def load_f1(a, state):
    # Re-read via frozen F1 API; preserves historical cache bytes and their provenance.
    import r7_11m_complement as f1
    stems, channels, weights, members = f1.f1_holdout(a.dataset, a.val_list)
    if stems != state["stems"]:
        raise ValueError("F1 H600 cache changed during scoring")
    return channels, weights, members


def unwarp_flip_xyxy(x1, y1, x2, y2, width):
    """Map flipped-input pixel corners back to the original image."""
    return width - x2, y1, width - x1, y2


def fixed_cases():
    return {
        "frozen_f1_rt1024_w4": (("original1024",), (4.,)),
        "frozen_f1_rtflip_only_w4": (("flip1024",), (4.,)),
        "frozen_f1_rthighres_only_w4": (("highres1280",), (4.,)),
        "rt1024_2_flip1024_2": (("original1024", "flip1024"), (2., 2.)),
        "rt1024_2_highres1280_2": (("original1024", "highres1280"), (2., 2.)),
        "rt1024_flip_highres_each4_3": (("original1024", "flip1024", "highres1280"), (4/3, 4/3, 4/3)),
    }


def _rt_fused(f1_members, channels, weights, stem, rt_banks, rt_weights):
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import fuse, submit
    inputs = [f1_members[name][stem] for name in channels]
    cleaned = [nms(bank[stem], .70) for bank in rt_banks]
    return submit(fuse([*inputs, *cleaned], .75, [*weights, *rt_weights]), 0)


def _hit_correlation(truth, reference, source, thresholds=(.75, .90)):
    from e05_competition_eval import iou
    out = {}
    for threshold in thresholds:
        both = ref_only = src_only = neither = 0
        for stem, labels in truth.items():
            for gt in labels:
                ref = any(b.category == gt.category and iou(gt.xyxy, b.xyxy) >= threshold
                          for b in reference[stem])
                src = any(b.category == gt.category and iou(gt.xyxy, b.xyxy) >= threshold
                          for b in source[stem])
                if ref and src: both += 1
                elif ref: ref_only += 1
                elif src: src_only += 1
                else: neither += 1
        denom = ((both + ref_only) * (src_only + neither) *
                 (both + src_only) * (ref_only + neither)) ** .5
        out[f"{threshold:.2f}"] = {"both": both, "reference_only": ref_only,
            "view_only": src_only, "neither": neither,
            "phi_correlation": (both * neither - ref_only * src_only) / denom if denom else None}
    return out


def score(a):
    if (a.output / "predictions").exists() or (a.output / "score.json").exists():
        raise FileExistsError(f"Preserve previous scoring output; use a fresh --output: {a.output}")
    state = preflight(a)
    image_hash = state["image_hash"]
    _, base = original_rt(a, state["checked"], state["stems"], image_hash)
    flip_report, flip = verify_extra_cache(a.output / "flip1024", "flip1024", state["checked"], state["stems"], image_hash)
    high_report, high = verify_extra_cache(a.output / "highres1280", "highres1280", state["checked"], state["stems"], image_hash)
    channels, weights, members = load_f1(a, state)
    from e05_competition_eval import read_labels, score_competition
    truth = {s: read_labels(a.dataset / "labels" / f"{s}.txt")[0] for s in state["stems"]}
    view_banks = {"original1024": base, "flip1024": flip, "highres1280": high}
    predictions, metrics = {}, {}
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import submit
    single_view_predictions = {}
    for view, bank in view_banks.items():
        check_stop(a.stop_file)
        single_view_predictions[view] = {}
        for stem in state["stems"]:
            check_stop(a.stop_file)
            single_view_predictions[view][stem] = submit(nms(bank[stem], .70), 0)
    for name, pred in single_view_predictions.items():
        check_stop(a.stop_file)
        full = score_competition(truth, pred)
        metrics[f"single_view:{name}"] = {"AP50-95": full["mAP50-95"], "AP75": full["AP75"],
            "AP90": full["by_iou"]["0.90"], "AP95": full["by_iou"]["0.95"], "mAP50": full["mAP50"]}
    for name, (views, rtws) in fixed_cases().items():
        check_stop(a.stop_file)
        predictions[name] = {}
        for stem in state["stems"]:
            check_stop(a.stop_file)
            predictions[name][stem] = _rt_fused(members, channels, weights, stem,
                [view_banks[view] for view in views], rtws)
        full = score_competition(truth, predictions[name])
        metrics[name] = {"AP50-95": full["mAP50-95"], "AP75": full["AP75"],
                         "AP90": full["by_iou"]["0.90"], "AP95": full["by_iou"]["0.95"],
                         "mAP50": full["mAP50"]}
    baseline_actual = metrics["frozen_f1_rt1024_w4"]["AP50-95"]
    baseline_parity = {"actual": baseline_actual, "expected": FROZEN_ENHANCED_MAP,
                       "tolerance": 1e-7,
                       "passed": abs(baseline_actual - FROZEN_ENHANCED_MAP) <= 1e-7}
    if not baseline_parity["passed"]:
        raise ValueError("Frozen F1 + RT1400 baseline failed parity: " + json.dumps(baseline_parity))
    from r11_candidate_eval import _unique_gt_hits
    high_iou_complement = {view: {
        "unique_gt_hits": _unique_gt_hits(truth, single_view_predictions["original1024"],
            single_view_predictions[view], thresholds=(.75, .90)),
        "hit_correlation": _hit_correlation(truth, single_view_predictions["original1024"],
            single_view_predictions[view], thresholds=(.75, .90))}
        for view in ("flip1024", "highres1280")}
    from r7_11m_complement import save_candidates
    pred_dir = a.output / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in predictions.items():
        save_candidates(pred_dir / f"{name}.json.gz", rows)
    manifest = {"protocol": PROTOCOL,
        "scope": "Historical H600 validation from the RT1400 1400/600 split; held out from RT1400 training; exploratory only",
        "images": len(state["stems"]), "image_stems_sha256": image_hash,
        "val_list_sha256": state["val_hash"], "frozen_f1_channels": channels,
        "frozen_f1_weights": weights, "rt_checkpoint": state["checked"],
        "original_rt1024_report": state["original_rt"],
        "extra_views": {"flip1024": flip_report, "highres1280": high_report},
        "fusion": {"rt_nms_iou": .70, "rt_total_weight": 4, "wbf_iou": .75, "top": 100},
        "cases": metrics, "baseline_parity": baseline_parity,
        "high_iou_gt_complement_vs_rt1024": high_iou_complement,
        "config_sha256": state["config_sha256"],
        "source_sha256": {name: digest(ROOT / name) for name in
            ("r11_rt_views.py", "mmd_r11_rt_views.json", "r7_rtdetr.py", "r7_rtdetr_configured.py",
             "r7_11m_complement.py", "r7_f2_runtime.py", "r4b_collect_candidates.py",
             "e05_competition_eval.py", "postproc_eval.py", "r11_candidate_eval.py",
             "r9_cpu/d2_rt_duplicates_lib.py", "r9_cpu/util.py")},
        "prediction_sha256": {p.name: digest(p) for p in sorted(pred_dir.glob("*.json.gz"))}}
    (a.output / "score.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(a.output / "score.json"), "cases": metrics}, indent=2), flush=True)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "collect", "score"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--val-list", type=Path, default=DEFAULT_VAL)
    p.add_argument("--rt-run", default=DEFAULT_RUN)
    p.add_argument("--r7-config", type=Path, default=ROOT / "mmd_r7_rtdetr_b2_1024_amp.json")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--initial-weights", type=Path, default=ROOT / "weights/pretrained/rtdetr-l.pt")
    p.add_argument("--rt-cache", type=Path, default=DEFAULT_RT_CACHE)
    p.add_argument("--stop-file", type=Path)
    a = p.parse_args(argv)
    if a.mode == "preflight":
        state = preflight(a)
        print(json.dumps({"checkpoint_sha256": state["checked"]["checkpoint_sha256"],
                          "image_list_sha256": state["image_hash"],
                          "original_candidate_sha256": state["original_rt"]["candidate_sha256"],
                          "output": str(a.output)}, indent=2), flush=True)
    elif a.mode == "collect":
        collect(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
