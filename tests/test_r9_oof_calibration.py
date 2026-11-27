import unittest

import numpy as np

from e05_competition_eval import Box
from r9_oof_calibration_cpu import fit_mapping, quality_targets
from r9_validate_cpu import weighted_metrics
from r4b_evaluate import rank_diagnostics
from r9_heterogeneous import metrics
from e05_competition_eval import score_competition


class R9OOFTests(unittest.TestCase):
    def test_heldout_labels_cannot_change_fitted_mapping(self):
        folds = {'fit': 0, 'heldout': 1}
        a = {'fit': [(.9, 1.), (.1, 0.)], 'heldout': [(.9, 0.)]}
        b = {'fit': a['fit'], 'heldout': [(.9, 1.)] * 100}
        self.assertEqual(fit_mapping(a, folds, 1), fit_mapping(b, folds, 1))

    def test_calibrator_is_monotone_and_bounded(self):
        table = fit_mapping({'fit': [(.1, 1.), (.9, 0.)]}, {'fit': 0}, 1)
        self.assertTrue(all(a <= b for a, b in zip(table['levels'], table['levels'][1:])))
        self.assertTrue(all(0 <= q <= 1 for q in table['levels']))

    def test_duplicate_queries_do_not_receive_duplicate_quality_targets(self):
        a = Box(0, (.5, .5, .2, .2), .9)
        b = Box(0, a.xywh, .8)
        wrong_class = Box(1, a.xywh, .7)
        self.assertEqual(quality_targets([a], [a, b, wrong_class]), [(.9, 1.), (.8, 0.), (.7, 0.)])

    def test_repeated_scene_ap_equals_real_scorer_with_tied_boxes(self):
        a = Box(0, (.5, .5, .2, .2), .8)
        fp = Box(0, (.1, .1, .1, .1), .8)
        truth = {'a': [a], 'b': [a]}
        pred = {'a': [fp, a], 'b': [a]}
        rank, counts, _ = rank_diagnostics(truth, pred, {'a': (100, 100), 'b': (100, 100)})
        actual = weighted_metrics(rank, counts, [np.array([2, 0])])[0]
        expected = metrics(score_competition({0: [a], 1: [a]}, {0: [fp, a], 1: [fp, a]}))
        self.assertTrue(np.allclose(actual, list(expected.values()), atol=1e-12))


if __name__ == '__main__':
    unittest.main()
