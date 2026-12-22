import unittest
from flow import next_action
from test_decision import fixture,U,B

DATA=dict(a_gpu='UNSTARTED',b_gpu='UNSTARTED',upstream=U,production_due=False,no_native_fence=True,
          cpu_admission_a=True,cpu_admission_b=True,cpu_resources=True,budget_a=B,budget_b=B)
class Cases(unittest.TestCase):
    def test_lifecycle(self):
        rows=[
          ({},'NOMINATE_A_SMOKE'),
          ({'a_smoke':'ACTIVE_NATIVE','production_due':True},'TRACK_A_SMOKE_NATIVE'),
          ({'a_smoke':'COMPLETE_VERIFIED'},'NOMINATE_A_GPU'),
          ({'a_smoke':'COMPLETE_VERIFIED','a_gpu':'ZERO_DEFER_VERIFIED'},'NOMINATE_A_REARM'),
          ({'a_gpu':'ACTIVE_NATIVE','production_due':True,'budget_a':None},'TRACK_A_NATIVE_EXISTING'),
          ({'a_gpu':'COMPLETE_VERIFIED','a_score':'UNSTARTED'},'START_A_CPU_ANALYSIS'),
          ({'a_gpu':'COMPLETE_VERIFIED','a_score':'COMPLETE_VERIFIED'},'WAIT_RESULTS'),
          ({'a_gpu':'COMPLETE_VERIFIED','a_score':'COMPLETE_VERIFIED','analysis_receipt':fixture(0,-1)},'CLOSE_A_SKIP_B_SCIENCE'),
          ({'a_gpu':'COMPLETE_VERIFIED','a_score':'COMPLETE_VERIFIED','analysis_receipt':fixture(0,0,1)},'NOMINATE_B_SMOKE'),
          ({'a_gpu':'COMPLETE_VERIFIED','a_score':'COMPLETE_VERIFIED','analysis_receipt':fixture(),'b_smoke':'COMPLETE_VERIFIED'},'NOMINATE_B_GPU'),
          ({'b_gpu':'ACTIVE_NATIVE','budget_b':None},'TRACK_B_NATIVE_EXISTING'),
          ({'b_gpu':'COMPLETE_VERIFIED','b_score':'UNSTARTED'},'START_B_CPU_CLOSURE'),
          ({'b_gpu':'COMPLETE_VERIFIED','b_score':'COMPLETE_VERIFIED'},'CLOSE_COMPLETE'),
        ]
        for diff,expected in rows:
            with self.subTest(diff=diff):self.assertEqual(next_action(dict(DATA,**diff)),expected)
