import unittest
from unittest.mock import patch

from e05_competition_eval import Box
import r9_heterogeneous as r


class R9Tests(unittest.TestCase):
    def test_geometry_keeps_score_class_and_does_not_reuse_source(self):
        a = Box(0, (.5, .5, .2, .2), .8)
        b = Box(0, (.51, .5, .2, .2), .1)
        result = r.geometry_swap([a, a], [b])
        self.assertEqual(result[0].xywh, b.xywh)
        self.assertEqual(result[1], a)
        self.assertEqual([x.confidence for x in result], [.8, .8])
        self.assertEqual(r.geometry_swap([a], [Box(1, b.xywh, .9)]), [a])

    def test_nms_retains_other_classes_and_honors_top100(self):
        a = Box(0, (.5, .5, .2, .2), .8)
        b = Box(1, a.xywh, .7)
        self.assertEqual(r.late_nms([a, a, b]), [a, b])
        rows = [Box(0, (.001 + j * .009, .5, .001, .001), .9) for j in range(110)]
        self.assertEqual(len(r.late_nms(rows)), 100)

    def test_geometry_bins_are_not_claimed_as_calibration(self):
        a = Box(0, (.5, .5, .2, .2), .1)
        result = r.quality_diagnostics({'s': [a]}, {'s': [a, a]})
        self.assertEqual(result['low_score_good_geometry'], 2)
        self.assertIn('not detection ECE', result['label'])

    def test_size_is_based_on_original_pixels(self):
        a = Box(0, (.5, .5, .02, .02), .9)
        result = r.size_coverage({'s': [a]}, {'s': [a]}, {'s': (1000, 1000)})
        self.assertEqual(result['small']['gt_count'], 1)
        self.assertEqual(result['small']['coverage']['0.95'], 1)

    def test_bootstrap_repeated_blocks_have_distinct_image_ids(self):
        a = Box(0, (.5, .5, .2, .2), .8)
        truth = {'a': [a], 'b': [a]}
        cases = {n: truth for n in ('F1', *r.EXPERIMENTS)}
        def score(gt, pred):
            self.assertEqual(len(gt), 2)
            self.assertEqual(set(gt), {0, 1})
            return {'mAP50-95': .1, 'mAP50': .2, 'by_iou': {k: .1 for k in ('0.75', '0.90', '0.95')}}
        with patch.object(r, 'score_competition', side_effect=score):
            result = r.bootstrap(truth, cases, {'a': 'A', 'b': 'B'}, 200)
        for v in result['variants'].values():
            self.assertEqual(v['mAP50-95']['ci95_pp'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
