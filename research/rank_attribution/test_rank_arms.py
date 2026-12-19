from dataclasses import dataclass
import unittest
from rank_arms import construct,support

@dataclass(frozen=True)
class Box:
    category:int
    xywh:tuple
    confidence:float

def box(i,c=.3,k=0):return Box(k,(.05*i,.3,.03,.03),c)

class FixedScores(unittest.TestCase):
    def test_cross_local_shuffle_with_tie_and_capacity(self):
        ref={'a':[box(1),box(2)],'b':[box(3),box(4)]}
        full={'a':[box(2,.5),box(1,.1)],'b':[box(4,.6),box(3,.2)]}
        arms,c=construct(ref,full,['a','b'])
        self.assertEqual([b.confidence for b in arms['CROSS']['a']],[.5,.1])
        self.assertEqual([b.confidence for b in arms['LOCAL']['a']],[.3,.3])
        self.assertEqual([b.confidence for b in arms['SHUFFLE']['a']],[.6,.2])
        self.assertEqual(c['local_rank_constrained_by_ties_groups'],2)
        self.assertEqual(c['shuffle_effectively_changed_groups'],2)
        for a in arms.values():self.assertEqual([b.xywh for b in a['a']],[x.xywh for x in ref['a']])
    def test_strict_identity_failure(self):
        with self.assertRaises(ValueError):construct({'a':[box(1)]},{'a':[box(2)]},['a'])
        with self.assertRaises(ValueError):construct({'a':[box(1),box(1)]},{'a':[box(1),box(1)]},['a'])
    def test_singleton_and_separate_class(self):
        r={'a':[box(1,.4),box(2,.2,1)]}; f={'a':[box(2,.8,1),box(1,.7)]}
        a,c=construct(r,f,['a']);self.assertEqual(c['shuffle_singleton_groups'],2)
        self.assertEqual(a['SHUFFLE'],a['CROSS'])
    def test_w_common_no_cross_arm_scores(self):
        r={'a':[box(1),box(2)]};f={'a':[box(1,.9),box(3)]}
        k,c=support(r,f,['a']);self.assertEqual(len(k['a']),1)
        self.assertEqual((c['shared'],c['old_exclusive'],c['new_exclusive'],c['shared_score_changed']),(1,1,1,1))

if __name__=='__main__':unittest.main()
