import unittest
from e05_competition_eval import Box, score_competition
from r12_rf_parity_audit import coverage, inclusive_ap


class ParityDiagnosticsTests(unittest.TestCase):
    def test_coverage_requires_class_and_does_not_double_count_gt(self):
        gt={'a':[Box(0,(.5,.5,.2,.2))]}
        wrong={'a':[Box(1,(.5,.5,.2,.2),.9)]}
        self.assertEqual(coverage(gt,wrong)['oracle_same_class_recall']['0.95'],0.)
        right={'a':[Box(0,(.5,.5,.2,.2),.9)]*2}
        self.assertEqual(coverage(gt,right)['oracle_same_class_recall']['0.95'],1.)

    def test_inclusive_ap_endpoint_differs_from_competition_strict_recall(self):
        gt={'a':[Box(0,(.5,.5,.2,.2))]}
        metric=inclusive_ap(gt,gt,True)['mAP50-95']
        self.assertAlmostEqual(metric,1/12)
        self.assertAlmostEqual(score_competition(gt,gt)['mAP50-95'],100/101/12)

    def test_perclass_and_global_budgets_are_distinct(self):
        gt={'a':[Box(1,(.5,.5,.2,.2))]}
        bank={'a':[Box(0,(.1,.1,.1,.1),.9)]*100+[Box(1,(.5,.5,.2,.2),.8)]}
        self.assertEqual(inclusive_ap(gt,bank,True)['mAP50-95'],0.)
        self.assertAlmostEqual(inclusive_ap(gt,bank,False)['mAP50-95'],1/12)

if __name__=='__main__': unittest.main()
