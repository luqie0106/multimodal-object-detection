import copy
import unittest

from e05_competition_eval import CLASSES
from r9c_weight_boundary import WEIGHTS, selection


def score(value, ap90=.2, common=.5, rare=.5):
    return {'mAP50-95': value, 'by_iou': {'0.90': ap90},
            'per_class': {c: {'AP50-95': rare if c in ('boat', 'ball', 'tricycle') else common} for c in CLASSES}}


class R9CBoundaryTests(unittest.TestCase):
    def test_three_fixed_weights_and_no_other_auto_expansion(self):
        self.assertEqual(WEIGHTS, (6, 8, 11))
        scores = {'flat-w4': score(.53), 'flat-w6': score(.54),
                  'flat-w8': score(.55), 'flat-w11': score(.56), 'flat-w100': score(.9)}
        original = copy.deepcopy(scores)
        self.assertEqual(selection(scores), ['flat-w11', 'flat-w8'])
        self.assertEqual(scores, original)

    def test_no_bootstrap_for_tiny_gain_or_high_iou_or_common_class_regression(self):
        scores = {'flat-w4': score(.53), 'flat-w6': score(.531),
                  'flat-w8': score(.54, ap90=.19), 'flat-w11': score(.55, common=.49, rare=.9)}
        self.assertEqual(selection(scores), [])

    def test_selection_compares_new_gain_to_w4_not_to_f1(self):
        scores = {'F1': score(.49), 'flat-w4': score(.53), 'flat-w6': score(.52),
                  'flat-w8': score(.53), 'flat-w11': score(.54)}
        self.assertEqual(selection(scores), ['flat-w11'])


if __name__ == '__main__':
    unittest.main()
