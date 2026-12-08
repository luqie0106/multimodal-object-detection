"""Small contract tests for the R10 research-only WBF replay."""
import unittest

from e05_competition_eval import Box
from r10_yolo26_cpu import GROUPS, comparison_plan, normalized_weights, trace_fuse


class R10Yolo26CpuTest(unittest.TestCase):
    def setUp(self):
        self.channels = ('a1024', 'b2long_1024', 'a1152', 'b1152', 'b1024_flip',
                         'a1024_flip', 'r0_1024', 'r1_1280', 'r1_1280_flip',
                         'r1_1536', 'r1_tiles_2x2', 'b2long_1280')
        self.weights = (.5, 1, .5, 1, 1, .5, 1, 2, 1, 1, .5, 1)

    def test_comparison_groups_preserve_registered_model_members(self):
        plan = comparison_plan(self.channels, self.weights)
        self.assertEqual(plan['baseline_yolo_weight_budget'], 11)
        self.assertEqual(plan['groups']['R0_view']['removed_weight'], 1)
        self.assertEqual(plan['groups']['B_views']['removed_weight'], 2)
        self.assertEqual(plan['groups']['B2Long_views']['removed_weight'], 2)
        self.assertEqual(plan['groups']['R1_TTA_subset']['channels'], ['r1_1280_flip', 'r1_1536'])

    def test_delete_renormalization_keeps_original_budget(self):
        before = [w for c, w in zip(self.channels, self.weights) if c not in GROUPS['R1_TTA_subset']]
        after = normalized_weights(before, sum(self.weights))
        self.assertAlmostEqual(sum(after), sum(self.weights))

    def test_pinned_wbf_weighted_centroid_and_average_confidence(self):
        a = Box(0, (.4, .4, .4, .4), .8)
        b = Box(0, (.42, .4, .4, .4), .6)
        output = trace_fuse([[a], [b]], [2, 1], .75)
        self.assertEqual(len(output), 1)
        expected_x = (.8 * 2 * a.xyxy[0] + .6 * 1 * b.xyxy[0]) / (.8 * 2 + .6)
        self.assertAlmostEqual(output[0].xyxy[0], expected_x, places=6)
        self.assertAlmostEqual(output[0].confidence, (0.8 * 2 + 0.6) / 2 * 2 / 3, places=6)


if __name__ == '__main__':
    unittest.main()
