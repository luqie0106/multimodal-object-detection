import copy
from importlib.util import find_spec
import json
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from e05_competition_eval import Box, CLASSES, score_competition
from e06_inference_eval import (
    COLLECTION_CAP, INFERENCE, MultiLabelUnsupported, check_monotonicity, compare,
    main, multi_label_nms, multi_label_predictor, paired_bootstrap, scan_thresholds, score_resample,
)

TARGET = (0.5, 0.5, 0.5, 0.5)
MISS = (0.125, 0.125, 0.125, 0.125)


def write_candidates(path, boxes):
    path.write_text("".join(
        " ".join(map(str, (box.category, *box.xywh, box.confidence))) + "\n" for box in boxes
    ), encoding="utf-8")


class ThresholdScanTests(unittest.TestCase):
    def test_fixed_candidates_filter_invalid_boxes_and_apply_submission_cap(self):
        cutoff_010 = unpack("f", pack("f", 0.10))[0]
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_candidates(folder / "a.txt", [
                Box(0, (1.01, 0.5, 0.5, 0.5), 0.99),
                *[Box(0, MISS, 0.3)] * 99,
                Box(0, TARGET, 0.3),  # Stable tie keeps this TP in slot 100.
                Box(0, MISS, 0.3),
                *[Box(0, MISS, 0.005)] * (COLLECTION_CAP - 102),
            ])
            write_candidates(folder / "b.txt", [Box(0, TARGET, 0.05)])
            write_candidates(folder / "c.txt", [Box(0, TARGET, cutoff_010)])
            write_candidates(folder / "empty.txt", [])
            gt = {"a": [Box(0, TARGET)], "b": [Box(0, TARGET)], "c": [Box(0, TARGET)], "empty": []}
            result, primary = scan_thresholds(gt, folder)

        scans = result["thresholds"]
        self.assertEqual(result["candidate_counts"]["at_collection_cap"], 1)
        self.assertEqual(result["candidate_counts"]["invalid"], 1)
        self.assertEqual(scans["0.001"]["box_counts"], {
            "total": 102, "empty": 1, "at_cap": 1, "truncated": 1,
            "per_image": {"a": 100, "b": 1, "c": 1, "empty": 0},
        })
        self.assertEqual(primary["a"][-1], Box(0, TARGET, 0.3))
        self.assertEqual(scans["0.10"]["box_counts"]["per_image"]["c"], 0)
        self.assertGreater(scans["0.001"]["competition"]["mAP50-95"], scans["0.25"]["competition"]["mAP50-95"])
        self.assertEqual(scans["0.001"]["competition"], score_competition(gt, primary))
        self.assertEqual(scans["0.001"]["competition"], scans["0.01"]["competition"])

        broken = copy.deepcopy(scans)
        broken["0.001"]["competition"]["per_class"]["person"]["by_iou"]["0.50"] = -0.01
        with self.assertRaisesRegex(RuntimeError, "Fixed-candidate AP decreased"):
            check_monotonicity(broken)

    def test_same_configuration_is_used_for_model_choice(self):
        thresholds = ("0.001", "0.01", "0.05", "0.10", "0.25")
        def metrics(value):
            return dict.fromkeys(("mAP50-95", "mAP50", "AP75"), value)
        def mode(value):
            return {"thresholds": {key: {"competition": metrics(value)} for key in thresholds}}
        results = {"e03": {"single": mode(0.3), "multi": mode(0.25)},
                   "e04": {"single": mode(0.29), "multi": mode(0.4)}}
        report = compare(results, {"e03": metrics(0.2), "e04": metrics(0.2)})
        self.assertEqual(report["validation_choice"]["mode"], "multi")
        self.assertEqual(report["validation_choice"]["model"], "e04")
        self.assertEqual(report["best_thresholds"]["e03"]["single"], list(thresholds))
        self.assertAlmostEqual(report["gains"]["e04"]["single_low_minus_e05"]["mAP50-95"], 0.09)


class BootstrapTests(unittest.TestCase):
    def test_duplicate_image_copies_match_independently_and_keep_absent_classes(self):
        gt = {"a": [Box(0, TARGET)], "b": [Box(1, TARGET)]}
        predictions = {"a": [Box(0, TARGET, 0.9)], "b": []}
        self.assertAlmostEqual(score_resample(["a", "a"], gt, predictions), 100 / 101 / len(CLASSES))
        self.assertAlmostEqual(score_resample(["a", "b"], gt, predictions), 100 / 101 / len(CLASSES))

    def test_two_models_get_identical_draws_and_fixed_seed(self):
        gt = {"a": [Box(0, TARGET)], "b": [Box(1, TARGET)]}
        e03 = {"a": [], "b": []}
        e04 = {"a": [Box(0, TARGET, 0.9)], "b": [Box(1, TARGET, 0.9)]}
        with patch("e06_inference_eval.score_resample", wraps=score_resample) as scorer:
            result = paired_bootstrap(gt, e03, e04, 20)
        for e04_call, e03_call in zip(scorer.call_args_list[::2], scorer.call_args_list[1::2]):
            self.assertEqual(e04_call.args[0], e03_call.args[0])
            self.assertIs(e04_call.args[2], e04)
            self.assertIs(e03_call.args[2], e03)
        self.assertEqual(result["positive_fraction"], 1)
        self.assertEqual(result, paired_bootstrap(gt, e03, e04, 20))
        self.assertEqual(len(result["deltas"]), 20)


class MultiLabelTests(unittest.TestCase):
    def test_only_standard_detection_shape_calls_repository_nms(self):
        raw = SimpleNamespace(ndim=3, shape=(1, 16, 100))
        options = SimpleNamespace(conf=INFERENCE["conf"], iou=INFERENCE["iou"], classes=None,
                                  agnostic_nms=False, max_det=COLLECTION_CAP)
        backend = SimpleNamespace(end2end=False)
        suppress = Mock()
        self.assertIs(multi_label_nms((raw, {}), backend, options, suppress), suppress.return_value)
        suppress.assert_called_once_with((raw, {}), 0.001, 0.7, None, False, multi_label=True,
                                         max_det=COLLECTION_CAP, nc=12)
        with self.assertRaises(MultiLabelUnsupported):
            multi_label_nms(SimpleNamespace(ndim=3, shape=(1, 300, 6)), backend, options, suppress)
        with self.assertRaises(MultiLabelUnsupported):
            multi_label_nms(raw, SimpleNamespace(end2end=True), options, suppress)
        self.assertEqual(suppress.call_count, 1)

    @unittest.skipUnless(find_spec("torch"), "PyTorch is not installed")
    def test_actual_predictor_keeps_same_box_for_two_classes(self):
        import torch

        from ultralytics.utils.nms import non_max_suppression

        raw = torch.zeros(1, 4 + len(CLASSES), 7)
        raw[0, :4, 0] = torch.tensor([10, 10, 4, 4])
        raw[0, 4:6, 0] = torch.tensor([0.8, 0.7])
        raw[0, :4, 1] = raw[0, :4, 0]
        raw[0, 5, 1] = 0.6  # Multi-label expansion creates a stronger class-1 box.
        single = non_max_suppression(raw.clone(), 0.001, 0.7)[0]
        predictor = SimpleNamespace(
            model=SimpleNamespace(end2end=False),
            args=SimpleNamespace(conf=0.001, iou=0.7, classes=None, agnostic_nms=False, max_det=COLLECTION_CAP),
            construct_results=Mock(side_effect=lambda boxes, *_: boxes),
        )
        multi = multi_label_predictor().postprocess(predictor, (raw, None), None, [None])[0]
        self.assertEqual(single[:, 5].tolist(), [0, 1])
        self.assertEqual(multi[:, 5].tolist(), [0, 1])
        torch.testing.assert_close(multi[:, 4], torch.tensor([0.8, 0.7]))
        torch.testing.assert_close(single[:, 4], torch.tensor([0.8, 0.6]))
        torch.testing.assert_close(multi[0, :4], multi[1, :4])


class RunTests(unittest.TestCase):
    def test_cli_scores_saved_candidates_without_inference(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            dataset = root / "datasets" / "Train2000"
            dataset.mkdir(parents=True)
            manifest = root / "val.txt"
            manifest.write_text("datasets/Train2000/visible/a.png\n", encoding="utf-8")
            label = dataset / "a.txt"
            label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            weights = {model: root / model / "weights" / "best.pt" for model in ("e03", "e04")}
            for checkpoint in weights.values():
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(b"synthetic checkpoint")
            reference = root / "e05.json"
            reference.write_text(json.dumps({
                "validation_images": 1, "gt_ingestion": {"retained_above_one": 0},
                "inference": {**INFERENCE, "conf": 0.25, "max_det": 100},
                "results": {model: {
                    "checkpoint": str(checkpoint), "box_counts": {"per_image": {"a": 0}},
                    "competition": dict.fromkeys(("mAP50-95", "mAP50", "AP75"), 0),
                } for model, checkpoint in weights.items()},
            }), encoding="utf-8")
            cli = [
                "e06_inference_eval.py", "--e03", str(weights["e03"]), "--e04", str(weights["e04"]),
                "--val-list", str(manifest), "--dataset", str(dataset), "--e05-comparison", str(reference),
                "--bootstrap-repeats", "2",
            ]
            utils = ModuleType("ultralytics.data.utils")
            utils.img2label_paths = lambda _: [str(label)]

            def collect(checkpoint, images, device, mode, output):
                if mode == "multi":
                    raise MultiLabelUnsupported("synthetic end-to-end head")
                output.mkdir(parents=True)
                confidence = 0.005 if checkpoint == weights["e04"] else 0.9
                write_candidates(output / "a.txt", [Box(0, TARGET, confidence)])
                return 0

            first, second = root / "first", root / "second"
            with (
                patch.dict("sys.modules", {utils.__name__: utils}),
                patch.dict("os.environ"),
                patch("e05_competition_eval.HOLDOUT_SIZE", 1),
                patch("builtins.print"),
                patch("e06_inference_eval.collect_candidates", side_effect=collect) as inference,
            ):
                with patch("sys.argv", cli + ["--output", str(first)]):
                    main()
                self.assertEqual(inference.call_count, 4)
                with patch("sys.argv", cli + ["--output", str(second), "--reuse-candidates", str(first)]):
                    main()
                self.assertEqual(inference.call_count, 4)

            report = json.loads((second / "comparison.json").read_text(encoding="utf-8"))
            self.assertTrue(report["reused_candidates"])
            self.assertFalse(report["modes"]["e04"]["multi"]["executed"])
            self.assertEqual(report["best_thresholds"]["e04"]["single"], ["0.001"])
            self.assertEqual(report["bootstrap"]["deltas"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
