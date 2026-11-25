"""CPU checks for R5-A candidate provenance, size coverage and paired scene bootstrap."""

import gzip
import json
from pathlib import Path
import tempfile
import unittest

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None

from e05_competition_eval import Box
from r3_long_eval import digest
from r5a_collect_candidates import EXPERIMENTS, INFERENCE_OPTIONS
from r5a_evaluate import coverage, load_cache, run


class R5AEvaluationTests(unittest.TestCase):
    def test_candidate_cache_requires_frozen_protocol_and_image_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "A0.json.gz"
            metadata = {
                "protocol": "r5a-candidates-v1", "experiment": "A0", "split_sha256": "split",
                "inference_options": INFERENCE_OPTIONS, "config_sha256": digest(EXPERIMENTS),
                "pre_nms_saved_cap_per_image": 1000,
                "image_count": 1,
            }
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump({"metadata": metadata, "candidates": {"one": {
                    "pre_nms_count": 1, "post_nms_count": 1,
                    "pre_nms": [[0, .5, .5, .2, .2, .8]],
                    "post_nms": [[0, .5, .5, .2, .2, .8]],
                }}}, stream)
            found_meta, candidates, counts = load_cache(path, "A0", "split", ["one"])
            self.assertEqual(found_meta["experiment"], "A0")
            self.assertEqual(candidates["pre_nms"]["one"], [Box(0, (.5, .5, .2, .2), .8)])
            self.assertEqual(counts["one"]["pre_nms_thresholded"], 1)
            with self.assertRaisesRegex(ValueError, "image IDs"):
                load_cache(path, "A0", "split", ["other"])

    def test_p2_small_object_pre_nms_coverage(self):
        truth = {"one": [Box(0, (.5, .5, .04, .04)), Box(1, (.25, .25, .2, .2))]}
        dimensions = {"one": (640, 480)}
        pre = {"one": [Box(0, (.5, .5, .04, .04), .6)]}
        result = coverage(truth, pre, dimensions)
        self.assertEqual(result["0.75"]["small"], {
            "matched": 1, "ground_truth": 1, "recall": 1.0,
            "overlapping_candidates": 1, "unmatched_overlapping_candidates": 0,
        })
        self.assertEqual(result["0.75"]["medium"]["matched"], 0)

    @unittest.skipUnless(Image, "Pillow is required to read evaluation image dimensions")
    def test_full_cpu_evaluation_reports_factorial_contrasts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "Train2000"
            (dataset / "visible").mkdir(parents=True)
            (dataset / "labels").mkdir()
            paths, groups = [], {}
            for stem in ("first", "second"):
                path = dataset / "visible" / f"{stem}.png"
                Image.new("RGB", (64, 64)).save(path)
                (dataset / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
                paths.append(f"C:/repo/datasets/Train2000/visible/{stem}.png")
                groups[stem] = f"scene-{stem}"
            split_path = root / "split.json"
            split_path.write_text(json.dumps({"status": "healthy", "splits": {
                "fit": ["fit.png"], "select": ["select.png"], "evaluate": paths,
            }, "groups": groups}))
            cache_root = root / "candidates"
            cache_root.mkdir()
            for experiment in ("A0", "A1", "A2", "A3", "A4", "A5"):
                rows = {stem: {"pre_nms": [], "post_nms": [[0, .5, .5, .2, .2, .9]]}
                        for stem in ("first", "second")}
                spec = json.loads(EXPERIMENTS.read_text())["experiments"][experiment]
                metadata = {"protocol": "r5a-candidates-v1", "experiment": experiment,
                            "split_sha256": digest(split_path), "inference_options": INFERENCE_OPTIONS,
                            "config_sha256": digest(EXPERIMENTS), "modality": spec["modality"],
                            "p2": spec["p2"], "seed": spec["seed"], "completed_epochs": 60,
                            "checkpoint_sha256": "0" * 64, "pre_nms_saved_cap_per_image": 1000,
                            "image_count": 2}
                with gzip.open(cache_root / f"{experiment}.json.gz", "wt", encoding="utf-8") as stream:
                    for value in rows.values():
                        value.update(pre_nms_count=len(value["pre_nms"]), post_nms_count=len(value["post_nms"]))
                    json.dump({"metadata": metadata, "candidates": rows}, stream)
            output = root / "results"
            run(split_path, dataset, cache_root, output, repetitions=4,
                selected_experiments=("A0", "A2", "A3", "A4"))
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(report["scene_groups"], 2)
            self.assertEqual(report["experiments"]["A0"]["coverage"]["pre_nms"]["0.75"]["all"]["matched"], 0)
            self.assertIn("interaction_A4_minus_A2_minus_A3_plus_A0", report["factorial_contrasts"])
            self.assertEqual(report["factorial_contrasts"]["P2_structure_A1_minus_A0"]["status"], "unavailable")
            self.assertIn("AP95", report["deltas_vs_A0_pp"]["A0"])
            self.assertEqual(report["experiments"]["A0"]["stage_candidate_counts"]["official_top100"]["total"], 2)

    @unittest.skipUnless(Image, "Pillow is required to create a synthetic prediction input")
    def test_candidate_collector_uses_reinitialized_detector_on_cpu(self):
        import gzip
        from unittest.mock import patch

        from e05_competition_eval import CLASSES
        from r5a_collect_candidates import collect
        try:
            from ultralytics import YOLO
            from r5a_train import initialize
        except ModuleNotFoundError as error:
            self.skipTest(f"The project inference dependencies are unavailable: {error.name}")

        pretrained = Path("weights/pretrained/yolo11s.pt")
        if not pretrained.is_file():
            self.skipTest("The checked-in YOLO11s pretrained fixture is unavailable")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "Train2000"
            (dataset / "visible").mkdir(parents=True)
            Image.new("RGB", (64, 64), (80, 120, 160)).save(dataset / "visible" / "sample.png")
            split_path = root / "split.json"
            split_path.write_text(json.dumps({"status": "healthy", "splits": {
                "evaluate": ["C:/repo/datasets/Train2000/visible/sample.png"]}}))
            run = root / "run"
            (run / "weights").mkdir(parents=True)
            checkpoint = run / "weights" / "best.pt"
            checkpoint.write_bytes(b"checkpoint provenance fixture")
            marker = {"experiment": "A0", "manifest_sha256": digest(split_path),
                      "config_sha256": digest(EXPERIMENTS), "completed_epochs": 60,
                      "checkpoint_sha256": digest(checkpoint)}
            (run / "r5a_complete.json").write_text(json.dumps(marker))

            source = YOLO(str(pretrained))
            model, _ = initialize(source.model, json.loads(EXPERIMENTS.read_text())["experiments"]["A0"])
            model.names = dict(enumerate(CLASSES))
            wrapper = YOLO(str(pretrained))
            wrapper.model = model
            output = root / "candidates" / "A0.json.gz"
            with patch("ultralytics.YOLO", return_value=wrapper) as yolo_constructor:
                collect("A0", run, split_path, dataset, output, "cpu")
                collect("A0", run, split_path, dataset, output, "cpu")
            self.assertEqual(yolo_constructor.call_count, 1)

            with gzip.open(output, "rt", encoding="utf-8") as stream:
                bundle = json.load(stream)
            rows = bundle["candidates"]["sample"]
            self.assertEqual(bundle["metadata"]["checkpoint_sha256"], marker["checkpoint_sha256"])
            self.assertEqual(bundle["metadata"]["completed_epochs"], 60)
            self.assertEqual(len(rows["pre_nms"]), 1000)
            self.assertGreaterEqual(rows["pre_nms_count"], len(rows["pre_nms"]))
            self.assertEqual(rows["post_nms_count"], len(rows["post_nms"]))
            self.assertLessEqual(rows["post_nms_count"], 1000)


if __name__ == "__main__":
    unittest.main()
