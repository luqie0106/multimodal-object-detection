"""Data-free tests of proposal mechanics, not formal evidence."""
from dataclasses import dataclass
import unittest

from native_box_bypass import final_competition, patch_before_final_nms


@dataclass(frozen=True)
class Box:
    category:int
    xywh:tuple
    confidence:float


L=25
K=(( (0,8), ),( (L,25), ))
J=(( (0,9), ),( (L,25), ))
L_ONLY=(( (L,25), ),)
S=Box(1,(.3,.4,.2,.2),.618)
RAW=Box(1,(.302,.396,.212,.204),.94)
Z=Box(1,(.31,.4,.2,.2),.6)


def run(n,k,valid=lambda x:True):
    return patch_before_final_nms(n,{'final':[S,Z],'credit':[Z,S],
                              'pool_owners':[-2,0],'m':[k]},[(25,RAW)],L,valid)


class FixedNativeBox(unittest.TestCase):
    def test_one_same_members_with_exact_rank_score_and_only_source_geometry(self):
        a,n=run([K],K)
        self.assertEqual(a,[Z,Box(1,RAW.xywh,S.confidence)]);self.assertIs(a[0],Z)
        self.assertEqual(dict(n),{'eligible':1,'coordinates_changed':1,'not_wbf':1})

    def test_membership_change_and_ambiguity_instead_of_reassignment(self):
        for members in ([J],[K,K],[]):
            with self.subTest(members=members):self.assertEqual(run(members,K)[0],[Z,S])

    def test_same_l_singleton_no_fake_new_source(self):
        self.assertEqual(run([L_ONLY],L_ONLY)[0],[Z,S])

    def test_original_suppression_can_displace_unchanged_row_without_touching_its_score(self):
        entry=Box(2,(.7,.7,.1,.1),.5)
        full={'final':[S,Z],'credit':[S,Z,entry],'pool_owners':[0,-2,-2],'m':[K]}
        def nms(rows,threshold):
            self.assertEqual(threshold,.90);self.assertIs(rows[1],Z);self.assertIs(rows[2],entry)
            self.assertEqual(rows[0].confidence,S.confidence)
            return [rows[0],rows[2]]
        def submit(rows,threshold):
            self.assertEqual(threshold,0);return rows
        a,l=final_competition([K],full,[(25,RAW)],L,lambda z:True,nms,submit)
        self.assertEqual(a,[Box(1,RAW.xywh,S.confidence),entry]);self.assertEqual(l['unchanged_final_out'],1)
        self.assertEqual(l['final_in'],1)

    def test_box_safety_guard_fails_closed(self):
        with self.assertRaises(ValueError):run([K],K,lambda x:False)


if __name__=='__main__':unittest.main()
