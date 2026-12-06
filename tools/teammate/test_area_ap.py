"""python -m unittest test_area_ap (from this directory). Uses a minimal Box stand-in so it runs without the competition code."""

import unittest
from collections import namedtuple

import area_ap

Box = namedtuple("Box", "category xywh confidence")
W = H = 1000
SIZE = {"a": (W, H)}


def box(c, x1, y1, x2, y2, s):  # pixels -> normalized cx,cy,w,h
    return Box(c, ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H), s)


class AreaAP(unittest.TestCase):
    def test_perfect_all(self):
        gt = {"a": [box(0, 0, 0, 100, 100, 1)]}
        r = area_ap.evaluate({"a": [box(0, 0, 0, 100, 100, .9)]}, gt, SIZE, "all", classes=[0])
        self.assertAlmostEqual(r["mAP50-95"], 1.0)

    def test_cross_bucket_match_is_ignored_not_fp(self):
        # GT is small (20x20=400 < 1024); prediction is slightly larger (40x40=1600, medium-sized) but IoU 0.25 only -> no match.
        # A prediction of 32.5 px side (area 1056, medium) matching a 31x31 small GT with IoU .91 must still match in the SMALL bucket
        # because matching ignores the prediction's own size; own-size filtering (old code) would drop it and give AP 0.
        gt = {"a": [box(0, 0, 0, 31, 31, 1)]}
        pred = {"a": [box(0, 0, 0, 32.5, 32.5, .9)]}
        small = area_ap.evaluate(pred, gt, SIZE, "small", classes=[0])
        self.assertGreater(small["by_iou"]["0.50"], 0.99)
        self.assertGreater(small["by_iou"]["0.75"], 0.99)

    def test_unmatched_out_of_range_det_is_not_a_false_positive(self):
        gt = {"a": [box(0, 0, 0, 20, 20, 1)]}  # small GT
        pred = {"a": [box(0, 500, 500, 800, 800, .99),  # large, unmatched, higher score: ignored in 'small', would be FP otherwise
                      box(0, 0, 0, 20, 20, .5)]}
        self.assertAlmostEqual(area_ap.evaluate(pred, gt, SIZE, "small", classes=[0])["mAP50-95"], 1.0)
        self.assertLess(area_ap.evaluate(pred, gt, SIZE, "all", classes=[0])["mAP50-95"], 1.0)

    def test_det_matched_to_ignored_gt_is_ignored(self):
        gt = {"a": [box(0, 0, 0, 20, 20, 1), box(0, 500, 500, 800, 800, 1)]}  # small + large
        pred = {"a": [box(0, 500, 500, 800, 800, .99), box(0, 0, 0, 20, 20, .5)]}
        self.assertAlmostEqual(area_ap.evaluate(pred, gt, SIZE, "small", classes=[0])["mAP50-95"], 1.0)
        self.assertAlmostEqual(area_ap.evaluate(pred, gt, SIZE, "large", classes=[0])["mAP50-95"], 1.0)

    def test_empty_bucket_class_skipped(self):
        gt = {"a": [box(0, 0, 0, 20, 20, 1)]}
        self.assertEqual(area_ap.evaluate({"a": []}, gt, SIZE, "large", classes=[0])["per_class"], {})


if __name__ == "__main__":
    unittest.main()
