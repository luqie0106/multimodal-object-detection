"""Portable clock policy tests. Real save/read/restore route in test_owner_epoch_hold.py."""
import unittest
from b_day_window import FROZEN_WINDOW,decision,ts

class Clock(unittest.TestCase):
    def setUp(self):self.p=dict(prior_epoch=10,day_window=FROZEN_WINDOW)
    def test_before_open_does_not_start(self):
        self.assertEqual(decision(self.p,11,now=ts(15)-1)['decision'],'NOT_YET_OPEN')
    def test_reliable_epoch_before_21(self):
        self.assertEqual(decision(self.p,11,now=ts(21)-800)['decision'],'ADMIT_WITHIN_21_PREFERRED')
    def test_explicit_extension_only_for_sealable_epoch(self):
        self.assertEqual(decision(self.p,19,600,720,now=ts(22)-720)['decision'],'ADMIT_WITHIN_EXPLICIT_22_EXTENSION')
        self.assertFalse(decision(self.p,20,600,720,now=ts(22)-500)['admitted'])
    def test_prior_actual_full_epoch_controls(self):
        self.assertFalse(decision(self.p,17,700,850,now=ts(22)-790)['admitted'])
        self.assertTrue(decision(self.p,17,620,850,now=ts(22)-790)['admitted'])
    def test_already_approved_budget_wins_even_if_wall_available(self):
        self.assertFalse(decision(self.p,13,600,650,now=ts(15)+2048)['admitted'])
    def test_h600_optional_and_separate(self):
        self.assertFalse(decision(self.p,None,phase_remaining=390,now=ts(21),export=True)['admitted'])
        self.assertTrue(decision(self.p,None,phase_remaining=720,now=ts(22)-500,export=True)['admitted'])
    def test_no_e21_no_unknown_window(self):
        with self.assertRaises(ValueError):decision(self.p,21,now=ts(15))
        with self.assertRaises(ValueError):decision(dict(self.p,day_window={}),13,now=ts(21))
if __name__=='__main__':unittest.main()
