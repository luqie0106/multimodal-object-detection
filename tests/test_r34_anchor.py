"""Contract checks for preserving Full coordinates and complementary class identity."""
import unittest

from e05_competition_eval import Box
from r34_anchor import anchor_union


class AnchorContract(unittest.TestCase):
    def test_coordinates_scores_and_complementary_classes(self):
        full = Box(0, (.3, .3, .2, .2), .8)
        near = Box(0, (.31, .3, .2, .2), .95)
        disjoint = Box(0, (.8, .8, .1, .1), .9)
        different_class = Box(1, full.xywh, .7)
        rows, info = anchor_union([full], [near, disjoint, different_class], details=True)
        self.assertEqual(rows, [full, Box(0, disjoint.xywh, .45), Box(1, full.xywh, .35)])
        self.assertEqual(info['final_full'], 1)
        self.assertEqual(info['final_complementary'], 2)

    def test_empty_full_retains_legal_fallback(self):
        box = Box(2, (.5, .5, .2, .2), .8)
        self.assertEqual(anchor_union([], [box]), [Box(2, box.xywh, .4)])

    def test_full_nms_and_final_shared_budget(self):
        full = [Box(0, (.2, .2, .1, .1), .9), Box(0, (.201, .2, .1, .1), .8)]
        rows = anchor_union(full, [])
        self.assertEqual(rows, full[:1])
        fallback = [Box(i % 12, (.8, .8, .1, .1), .5 - i * .001) for i in range(110)]
        rows = anchor_union(full, fallback)
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[0], full[0])


if __name__ == '__main__':
    unittest.main()
