"""Regression checks for evaluation contamination and duplicate diagnostics."""
import unittest
from unittest.mock import patch
from pathlib import Path
from e05_competition_eval import Box
from r6_score import scopes, diagnostics


class R6ScoreTests(unittest.TestCase):
    def test_scene_overlap_removes_image_disjoint_neighbor(self):
        split = {'splits': {'evaluate': ['old.jpg', 'neighbor.jpg', 'clean.jpg']},
                 'groups': {'old': 'shared', 'neighbor': 'shared', 'clean': 'isolated'}}
        with patch.object(Path, 'read_text', return_value='old.jpg\n'):
            selected, audit = scopes(split, {'neighbor', 'clean'})
        self.assertEqual(selected['E84_image_holdout'], ['clean', 'neighbor'])
        self.assertEqual(selected['scene_isolated_subset'], ['clean'])
        self.assertEqual(audit['E300_old_train_overlap'], 1)

    def test_duplicate_same_class_is_counted(self):
        box = Box(0, (.5, .5, .2, .2), .9)
        result = diagnostics({'x': [box]}, {'x': [box, box]})
        self.assertEqual(result['duplicate_FP_IoU50'], 1)
        self.assertEqual(result['recall']['0.90']['matched'], 1)

    def test_wrong_class_is_background_for_duplicate_metric(self):
        truth = Box(0, (.5, .5, .2, .2))
        wrong = Box(1, truth.xywh, .9)
        result = diagnostics({'x': [truth]}, {'x': [wrong, wrong]})
        self.assertEqual(result['duplicate_FP_IoU50'], 0)
        self.assertEqual(result['mean_best_same_class_IoU'], 0)


if __name__ == '__main__':
    unittest.main()
