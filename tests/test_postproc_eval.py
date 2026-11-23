from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from e05_competition_eval import Box, CLASSES, score_competition, write_json
from make_results_zip import check_archive, main, write_archive
from postproc_eval import above_cutoff, class_aware_top, fuse

MISS = (0.1, 0.1, 0.1, 0.1)
TARGET = (0.5, 0.5, 0.4, 0.4)


class ClassAwareTopTests(unittest.TestCase):
    def test_k_zero_is_plain_top_100(self):
        boxes = [Box(0, MISS, 0.9 - i / 1000) for i in range(150)] + [Box(7, MISS, 0.0011)]
        kept = class_aware_top(boxes, 0)
        self.assertEqual(len(kept), 100)
        self.assertNotIn(7, {box.category for box in kept})

    def test_guaranteed_boxes_displace_the_lowest_scores(self):
        boxes = [Box(0, MISS, 0.9 - i / 1000) for i in range(150)] + [Box(7, MISS, 0.0011), Box(7, MISS, 0.0012)]
        kept = class_aware_top(boxes, 1)
        self.assertEqual(len(kept), 100)
        self.assertEqual(sum(box.category == 7 for box in kept), 1)
        self.assertEqual(kept[-1].confidence, 0.0012)  # best class-7 box kept, sorted by score
        self.assertEqual([box.confidence for box in kept], sorted((box.confidence for box in kept), reverse=True))

    def test_small_input_is_returned_whole_and_invalid_boxes_dropped(self):
        boxes = [Box(0, MISS, 0.5), Box(1, (1.2, 0.5, 0.2, 0.2), 0.9)]
        self.assertEqual(class_aware_top(boxes, 3), [Box(0, MISS, 0.5)])

    def test_cap_that_cannot_fit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "guarantees more than"):
            class_aware_top([], 9)

    def test_cutoff_is_strictly_above_the_float32_threshold(self):
        self.assertEqual(above_cutoff([Box(0, MISS, 0.001), Box(0, MISS, 0.0011)]), [Box(0, MISS, 0.0011)])


@unittest.skipUnless(find_spec("ensemble_boxes"), "ensemble-boxes is not installed on this machine")
class FuseTests(unittest.TestCase):
    def test_two_models_agreeing_on_a_box_keep_one_box_with_the_mean_score(self):
        fused = fuse([[Box(3, TARGET, 0.8)], [Box(3, TARGET, 0.6)]], 0.55)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].category, 3)
        self.assertAlmostEqual(fused[0].confidence, 0.7, places=6)
        for got, want in zip(fused[0].xywh, TARGET):
            self.assertAlmostEqual(got, want, places=6)

    def test_a_box_seen_by_one_model_is_halved_and_empty_input_is_empty(self):
        self.assertAlmostEqual(fuse([[Box(3, TARGET, 0.8)], []], 0.55)[0].confidence, 0.4, places=6)
        self.assertEqual(fuse([[], []], 0.55), [])

    def test_submission_cli_only_flips_the_marked_member(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "a.png").touch()
            checkpoint = root / "model.pt"
            checkpoint.touch()
            args = ["make_results_zip.py", "--test-dir", str(root), "--output", str(root / "out"),
                    "--model", f"{checkpoint}:1152", "--model", f"{checkpoint}:1024:hflip"]
            with patch.object(sys, "argv", args), patch(
                "make_results_zip.horizontal_flip_predictor"
            ) as flip, patch(
                "make_results_zip.collect", return_value={"a": [Box(0, TARGET, 0.8)]}
            ) as collect:
                main()
                self.assertEqual([call.args[2] for call in collect.call_args_list], [1152, 1024])
                self.assertEqual([call.kwargs["predictor"] for call in collect.call_args_list],
                                 [None, flip.return_value])
                flip.assert_called_once_with()
            self.assertEqual(len(check_archive(root / "out/results.zip", ["a"])["a"]), 1)

    def test_multiscale_cli_compares_archives_on_the_same_ground_truth(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            labels = root / "labels"
            labels.mkdir()
            (labels / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            manifest = root / "val.txt"
            manifest.write_text("datasets/Train2000/visible/a.png\n", encoding="utf-8")
            baseline = root / "baseline"
            baseline.mkdir()
            archived = {"a": [Box(0, MISS, 0.9)]}
            write_archive(archived, baseline / "results.zip")
            score_file = baseline / "score.json"
            write_json(score_file, score_competition({"a": [Box(0, TARGET)]}, archived))
            a, b = root / "a.pt", root / "b.pt"
            a.touch()
            b.touch()
            specs = [(a, 1024), (b, 1024), (a, 1152), (b, 1152)]
            args = ["make_results_zip.py", "--val-list", str(manifest), "--dataset", str(root),
                    "--baseline-results", str(baseline), "--wbf-iou", "0.75", "--output", str(root / "out")]
            for model, imgsz in specs:
                args.extend(["--model", f"{model}:{imgsz}"])
            with patch.object(sys, "argv", args), patch("e05_competition_eval.HOLDOUT_SIZE", 1), patch(
                "make_results_zip.collect", return_value={"a": [Box(0, TARGET, 0.8)]}
            ) as collect:
                main()
                self.assertEqual([(call.args[0], call.args[2]) for call in collect.call_args_list], specs)
                collect.reset_mock()
                score_file.write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "does not reproduce"):
                    main()
                collect.assert_not_called()

            comparison = json.loads((root / "out/comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(comparison["wbf"]["weights"], [1, 1, 1, 1])
            self.assertAlmostEqual(comparison["delta_percentage_points"]["AP95"], 100 * 100 / (101 * len(CLASSES)))
            self.assertEqual(len(check_archive(root / "out/results.zip", ["a"])["a"]), 1)


class ArchiveTests(unittest.TestCase):
    def test_roundtrip_with_an_empty_file_for_an_image_without_detections(self):
        predictions = {"a": [Box(0, TARGET, 0.9), Box(11, MISS, 0.2)], "b": []}
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "results.zip"
            write_archive(predictions, archive)
            with ZipFile(archive) as zf:
                self.assertEqual(sorted(zf.namelist()), ["a.txt", "b.txt"])
                self.assertEqual(zf.read("b.txt"), b"")
            parsed = check_archive(archive, ["a", "b"])
        self.assertEqual(len(parsed["a"]), 2)
        self.assertEqual(parsed["b"], [])
        self.assertEqual(parsed["a"][0].category, 0)
        self.assertAlmostEqual(parsed["a"][0].confidence, 0.9)

    def test_check_rejects_missing_files_and_extra_files(self):
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "results.zip"
            write_archive({"a": []}, archive)
            with self.assertRaisesRegex(ValueError, "expected image set"):
                check_archive(archive, ["a", "b"])
            with self.assertRaisesRegex(ValueError, "expected image set"):
                check_archive(archive, [])

    def test_check_rejects_bad_rows_and_more_than_100_boxes(self):
        with TemporaryDirectory() as temp:
            for name, rows, message in (
                ("short", "0 0.5 0.5 0.4 0.4\n", "expected 6 fields"),
                ("class", f"{len(CLASSES)} 0.5 0.5 0.4 0.4 0.5\n", "invalid prediction"),
                ("coords", "0 1.5 0.5 0.4 0.4 0.5\n", "invalid prediction"),
                ("conf", "0 0.5 0.5 0.4 0.4 1.5\n", "invalid prediction"),
                ("many", "0 0.5 0.5 0.4 0.4 0.5\n" * 101, "limit is 100"),
            ):
                archive = Path(temp) / f"{name}.zip"
                with ZipFile(archive, "w") as zf:
                    zf.writestr("a.txt", rows)
                with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                    check_archive(archive, ["a"])

    def test_nested_names_are_rejected(self):
        with TemporaryDirectory() as temp:
            archive = Path(temp) / "nested.zip"
            with ZipFile(archive, "w") as zf:
                zf.writestr("results/a.txt", "")
            with self.assertRaisesRegex(ValueError, "expected image set"):
                check_archive(archive, ["a"])


if __name__ == "__main__":
    unittest.main()
