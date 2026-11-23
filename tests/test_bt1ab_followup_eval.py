import unittest

from bt1ab_followup_eval import median_coordinates
from e05_competition_eval import Box
from postproc_eval import submit


class BT1FollowupTests(unittest.TestCase):
    def test_quota_only_changes_membership_when_a_class_loses_the_cutoff(self):
        common = [Box(0, (0.5, 0.5, 0.4, 0.4), 0.9 - i / 1000) for i in range(100)]
        rare = Box(2, (0.5, 0.5, 0.3, 0.3), 0.01)
        base, quota = (submit([*common, rare], k) for k in (0, 1))
        self.assertEqual(len(quota), 100)
        self.assertEqual(set(quota) - set(base), {rare})
        self.assertEqual(set(base) - set(quota), {common[-1]})
        self.assertEqual(submit([*common[:10], rare], 0), submit([*common[:10], rare], 1))

    def test_median_needs_three_matching_members_and_preserves_scores_and_classes(self):
        baseline = Box(4, (0.49, 0.50, 0.4, 0.4), 0.65)
        same_class = [Box(4, (x, 0.50, 0.4, 0.4), 0.9) for x in (0.46, 0.50, 0.51)]
        wrong_class = Box(0, baseline.xywh, 1.0)
        members = [[same_class[0]], [same_class[1]], [wrong_class], []]
        self.assertEqual(median_coordinates([baseline], members), [baseline])
        # Two rows from one member still provide only one vote.
        self.assertEqual(median_coordinates([baseline], [[same_class[0], same_class[1]], [same_class[2]]]), [baseline])
        members[3].append(same_class[2])
        updated, = median_coordinates([baseline], members)
        self.assertEqual((updated.category, updated.confidence), (baseline.category, baseline.confidence))
        self.assertAlmostEqual(updated.xywh[0], 0.50)


if __name__ == "__main__":
    unittest.main()
