"""Data-free tests of proposal mechanics, not formal evidence."""
from dataclasses import dataclass
import unittest

from native_box_bypass import patch_fixed_seats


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
    return patch_fixed_seats(n,{'final':[S,Z],'credit':[Z,S],
                              'pool_owners':[-2,0],'m':[k]},[(25,RAW)],L,valid)


class FixedNativeBox(unittest.TestCase):
    def test_one_same_members_with_exact_rank_score_and_only_source_geometry(self):
        a,n=run([K],K)
        self.assertEqual(a,[Box(1,RAW.xywh,S.confidence),Z]);self.assertIs(a[1],Z)
        self.assertEqual(dict(n),{'eligible':1,'coordinates_changed':1,'not_wbf':1})

    def test_membership_change_and_ambiguity_instead_of_reassignment(self):
        for members in ([J],[K,K],[]):
            with self.subTest(members=members):self.assertEqual(run(members,K)[0],[S,Z])

    def test_same_l_singleton_no_fake_new_source(self):
        self.assertEqual(run([L_ONLY],L_ONLY)[0],[S,Z])

    def test_box_safety_guard_fails_closed(self):
        with self.assertRaises(ValueError):run([K],K,lambda x:False)


if __name__=='__main__':unittest.main()
