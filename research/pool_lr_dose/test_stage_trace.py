"""Light Mac fixtures: independent row identity and E05 matching, never read data."""
from dataclasses import dataclass
import unittest

from stage_trace import exact_image_winners, one_member_tuple, source_signatures
from replay_transfer import count_precise_totals
from collections import Counter


@dataclass
class Box:
    category: int
    xyxy: tuple
    confidence: float = 1.


class SourceTraceTests(unittest.TestCase):
    def test_duplicates_mark_ambiguity_not_remapped(self):
        traits=source_signatures([[Box(2,(0,0,1,1),.75), Box(2,(0,0,1,1),.75)]], [[13,19]], [2.])
        self.assertEqual(traits[0][(2,1.5,0,0,1,1)],[13,19])
        self.assertIsNone(one_member_tuple([((0,13),(0,19))]))
        self.assertEqual(one_member_tuple([((3,21),),((2,42),)]),((2,42),(3,21)))

    def test_equal_score_preserves_real_gt_tie_and_same_class(self):
        gt=[Box(0,(0,0,.4,.5)),Box(0,(0,.5,.4,1)),Box(1,(0,0,.4,.5))]
        p=[Box(0,(0,0,.4,1),.8),Box(0,(0,0,.4,.5),.8),Box(1,(0,0,.4,.5),.7)]
        def relation(a,b):
            return 1. if a==b else .5 if a==(0,0,.4,1) else 0.
        self.assertEqual(exact_image_winners(p,gt,.5,relation),{0,2})
        self.assertEqual(exact_image_winners([p[1],p[0],p[2]],gt,.5,relation),{0,1,2})

    def test_gate_distinguishes_old_rescued_damaged(self):
        old={'paired_vs_own_native':{'old':[0]*10,'new':[0]*10,'loss':[0]*10}}
        count_precise_totals(old,Counter())
        with self.assertRaises(ValueError):
            count_precise_totals(old,Counter({'0.75/2/match_damage':1}))


if __name__=='__main__':unittest.main()
