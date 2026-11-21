import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from e05_competition_eval import Box, ap101, read_labels, score_competition, top_predictions


TARGET = (0.5, 0.5, 0.5, 0.5)
MISS = (0.125, 0.125, 0.125, 0.125)


class CompetitionScoreTests(unittest.TestCase):
    def test_gt_height_from_003817_is_retained_unchanged_and_counted(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "003817.txt"
            path.write_text(
                "2 0.548958 0.677315 0.175 0.20463\n"
                "2 0.201562 0.593518 0.0270833 0.062963\n"
                "0 0.0565104 0.500926 0.113021 1.00185\n",
                encoding="utf-8",
            )
            boxes, count = read_labels(path)
        self.assertEqual(len(boxes), 3)
        self.assertEqual(count, 1)
        self.assertEqual(boxes[2].xywh, (0.0565104, 0.500926, 0.113021, 1.00185))
        self.assertGreater(boxes[2].xyxy[3], 1)
        self.assertEqual(top_predictions([boxes[2]]), [])

    def test_gt_tolerance_rejects_height_above_one_percent(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("0 0.5 0.5 0.2 1.01\n", encoding="utf-8")
            self.assertEqual(read_labels(path)[1], 1)
            path.write_text("0 0.5 0.5 0.2 1.0101\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "labels.txt:1"):
                read_labels(path)

    def test_perfect_detection_across_all_classes_and_thresholds(self):
        boxes = [Box(category, TARGET) for category in range(12)]
        result = score_competition({"a": boxes}, {"a": boxes})
        self.assertAlmostEqual(result["mAP50-95"], 100 / 101)
        self.assertAlmostEqual(result["AP75"], 100 / 101)
        self.assertEqual(len(result["per_class"]), 12)

    def test_missed_ground_truth_and_strict_recall_boundary(self):
        result = score_competition({"a": [Box(0, TARGET)], "b": [Box(0, TARGET)]},
                                   {"a": [Box(0, TARGET)]})
        self.assertAlmostEqual(result["per_class"]["person"]["AP50"], 50 / 101)
        self.assertAlmostEqual(ap101([True, False, True], 2), (50 + 50 * (2 / 3)) / 101)

    def test_duplicate_detection_counts_as_fp(self):
        gt = {"a": [Box(0, TARGET)], "b": [Box(0, TARGET)]}
        pred = {"a": [Box(0, TARGET, 0.9), Box(0, TARGET, 0.8)], "b": [Box(0, TARGET, 0.7)]}
        result = score_competition(gt, pred)
        self.assertAlmostEqual(result["per_class"]["person"]["AP50"], (50 + 50 * (2 / 3)) / 101)

    def test_confidence_precedes_iou_and_uses_highest_unmatched_gt(self):
        left = (0.375, 0.5, 0.5, 0.5)
        right = (0.625, 0.5, 0.5, 0.5)
        bridge = (0.5, 0.5, 0.5, 0.5)
        gt = {"a": [Box(0, left), Box(0, right)]}
        bridge_first = score_competition(gt, {"a": [Box(0, left, 0.8), Box(0, bridge, 0.9)]})
        left_first = score_competition(gt, {"a": [Box(0, left, 0.9), Box(0, bridge, 0.8)]})
        self.assertAlmostEqual(bridge_first["per_class"]["person"]["AP50"], 50 / 101)
        self.assertAlmostEqual(left_first["per_class"]["person"]["AP50"], 100 / 101)

    def test_classes_are_independent_and_zero_gt_classes_count_in_mean(self):
        gt = {"a": [Box(0, TARGET), Box(1, TARGET)]}
        result = score_competition(gt, {"a": [Box(1, TARGET), Box(2, TARGET)]})
        self.assertEqual(result["per_class"]["person"]["AP50"], 0)
        self.assertEqual(result["per_class"]["animal"]["AP50"], 0)
        self.assertAlmostEqual(result["mAP50"], (100 / 101) / 12)

    def test_no_predictions_or_wrong_image(self):
        gt = {"a": [Box(0, TARGET)], "b": []}
        self.assertEqual(score_competition(gt, {})["mAP50-95"], 0)
        self.assertEqual(score_competition(gt, {"b": [Box(0, TARGET)]})["mAP50-95"], 0)

    def test_cap_applies_across_classes_and_invalid_rows_are_discarded(self):
        invalid = [Box(12, TARGET, 1), Box(0, TARGET, float("nan")), Box(0, (1.01, 0.5, 0.5, 0.5), 1)]
        crowded = invalid + [Box(1, MISS, 0.8)] * 100 + [Box(0, TARGET, 0.7)]
        self.assertEqual(len(top_predictions(crowded)), 100)
        self.assertEqual(score_competition({"a": [Box(0, TARGET)]}, {"a": crowded})["mAP50"], 0)
        self.assertEqual(top_predictions(invalid + [Box(0, TARGET, 0.7)]), [Box(0, TARGET, 0.7)])

    def test_iou_threshold_includes_exact_equality(self):
        half = (0.375, 0.5, 0.25, 0.5)  # Exactly half of the target area, all inside it.
        result = score_competition({"a": [Box(0, TARGET)]}, {"a": [Box(0, half)]})
        self.assertAlmostEqual(result["per_class"]["person"]["AP50"], 100 / 101)
        self.assertEqual(result["per_class"]["person"]["by_iou"]["0.55"], 0)

    def test_false_positive_before_true_positive_reduces_precision(self):
        self.assertAlmostEqual(ap101([False, True], 1), 50 / 101)
        self.assertAlmostEqual(ap101([True, False], 1), 100 / 101)


if __name__ == "__main__":
    unittest.main()
