"""Synthetic CPU-only tests. No competition files, torch or devices."""
import unittest
import hashlib
from pathlib import Path
from unittest.mock import patch
import crop_study
import numpy as np

from clean_inputs import iou, norm_gt, query, select
from crop_study import adjust, crop_rect, fit, penalties, placebo


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.p = [4, .5, .5, .2, .2, .8]

    def test_crop(self):
        self.assertEqual(crop_rect(self.p, (800, 400)), (300, 150, 500, 250))
        self.assertEqual(crop_rect([4, 0, 0, .2, .2], (800, 400)), (0, 0, 100, 50))
        g, = norm_gt(dict(width=800, height=400, boxes=[dict(class_id=4, xyxy=[320,160,480,240])]))
        self.assertAlmostEqual(iou(self.p, g), 1)

    def test_selection(self):
        q = [4, .1, .1, .1, .1, .7]
        other = [6, .5, .5, .2, .2, .9]
        rows = [self.p, q, self.p[:5]+[.91], other, q[:5]+[.6],
                [4, .6, .5, .2, .2, .86], [8, .1, .1, .1, .1, .049]]
        self.assertEqual([(i, y) for i, _, y in select(rows, [self.p])], [(2, 1), (1, -1)])

    def test_penalty(self):
        x = [[1, 0], [0, 1], [1, 0]]
        head = fit(x, [1, -1, 1])
        items = query({"a": [self.p]*3})
        v = penalties({4: head}, items, x)
        self.assertEqual(v[0], 0.)
        self.assertGreater(v[1], .1)
        self.assertEqual(v[0], v[2])
        with self.assertRaises(ValueError):
            fit(x, [1, 1, 1])

    def test_identity(self):
        rows = {"a": [self.p, self.p, [0, .5, .5, .2, .2, .9],
                      self.p[:5]+[.04], self.p[:5]+[.05]], "b": []}
        items = query(rows)
        updated = adjust(rows, items, np.array([1., 0., 1.]))
        self.assertEqual(updated["a"][1:], rows["a"][1:])
        self.assertEqual(updated["a"][0][:5], self.p[:5])
        self.assertAlmostEqual(updated["a"][0][5], .425)
        self.assertEqual(self.p[5], .8)
        self.assertEqual(updated["b"], [])
        self.assertEqual(adjust(rows, items, np.zeros(3)), rows)

    def test_e05(self):
        root = Path(__file__).resolve().parents[2]
        raw = (root / "e05_competition_eval.py").read_bytes()
        self.assertEqual(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), crop_study.E05)
        pred = {"a": [self.p], "b": [[4, .1, .1, .1, .1, .9]]}
        improved = adjust(pred, query(pred), np.array([0., 1.]))
        # Windows CRLF is allowed only for this synthetic test, after LF hash verification.
        with patch.object(crop_study, "E05", hashlib.sha256(raw).hexdigest()), \
             patch.object(crop_study, "truth", return_value={"a": [self.p], "b": []}):
            result = crop_study.score_arms(root, {"base": pred, "crop": improved})
        self.assertAlmostEqual(result["base"]["mAP50-95"], 50/101/12)
        self.assertAlmostEqual(result["crop"]["mAP50-95"], 100/101/12)

    def test_shuffle(self):
        items = query({"a": [self.p]*10 + [self.p[:5]+[.6], [8]+self.p[1:]]})
        v = np.arange(12)/12
        u = placebo(items, v)
        self.assertCountEqual(u[:10], v[:10])
        self.assertFalse(np.array_equal(u, v))
        np.testing.assert_array_equal(u[-2:], v[-2:])
        np.testing.assert_array_equal(u, placebo(items, v))


if __name__ == "__main__":
    unittest.main()
