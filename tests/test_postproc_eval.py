from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from e05_competition_eval import Box, CLASSES
from make_results_zip import check_archive, write_archive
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
