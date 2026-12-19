import unittest
import itertools
import numpy as np

from contract import donor_permutation, pair_target
from run import evaluate


class Checks(unittest.TestCase):
    def test_swaps_antisymmetric(self):
        g=(0,0,1,1)
        x=(0,0,.92,1)
        y=(0,0,.81,1)
        xa,ca=pair_target(x,y,[g])
        ya,cb=pair_target(y,x,[g])
        self.assertEqual((ca,cb),("same_instance",)*2)
        self.assertEqual((xa[0],ya[0]),(2,-2))
        self.assertEqual(xa[1],-ya[1])

    def test_tied_thresholds_are_not_missing(self):
        self.assertEqual(pair_target((0,0,.89,1),(0,0,.875,1),[(0,0,1,1)])[0][0],0)

    def test_distinct_and_ambiguous_and_no_support(self):
        a=(0,0,1,1); b=(1,0,2,1)
        self.assertEqual(pair_target(a,b,[a,b]),(None,'different_instance'))
        self.assertEqual(pair_target(a,a,[a,a]),(None,'ambiguous_instance'))
        self.assertEqual(pair_target(a,b,[a]),(None,'one_or_both_below_50'))

    def test_strict_stratum_bijection(self):
        for sizes in itertools.product(range(1,5),repeat=3):
            scenes=[str(j) for j,n in enumerate(sizes) for _ in range(n)]
            strata=[0]*len(scenes)
            ans=donor_permutation(strata,scenes)
            if 2*max(sizes)>len(ans):
                self.assertTrue(all(i==-1 for i in ans))
            else:
                self.assertCountEqual(ans,range(len(ans)))
                self.assertTrue(all(scenes[i]!=scenes[j] for i,j in enumerate(ans)))
                self.assertEqual(ans,donor_permutation(strata,scenes))

    def test_never_move_across_fold_or_stratum(self):
        strata=[0,0,1,1,2]; scenes=['a','b','a','b','c']
        self.assertEqual(donor_permutation(strata,scenes),[1,0,3,2,-1])

    def fixture(self):
        fs=[x for x in range(5) for _ in range(48)]
        sc=[f'{x}-{k//3}' for x in range(5) for k in range(48)]
        donor=donor_permutation(fs,sc)
        rng=np.random.default_rng(20261219)
        g=rng.normal(size=(len(fs),3)); z=np.zeros((len(fs),19,16))
        y=rng.choice([-1,1],size=len(fs))
        z[:,0,0]=y
        return g,z,np.asarray(donor),fs,sc,[(int(d),float(d)*.06) for d in y]

    def test_fivefold_signal_positive_control(self):
        d=evaluate(np,*self.fixture())
        self.assertEqual(d['outcome'],'CONDITIONAL_SIGNAL_ONLY')
        self.assertEqual(d['rates_pct']['REAL'],100.)
        self.assertEqual(d['support']['scenes'],80)

    def test_equal_dose_null_does_not_pass(self):
        g,z,d,f,s,y=self.fixture()
        z[:]=0
        x=evaluate(np,g,z,d,f,s,y)
        self.assertEqual(x['outcome'],'STOP_NO_SEPARABLE_SIGNAL')
        self.assertEqual(x['comparisons']['REAL-PERM']['delta_pp'],0.)

    def test_incomplete_support_rejected(self):
        g,z,d,f,s,y=self.fixture()
        d[:]=-1
        with self.assertRaisesRegex(ValueError,'INSUFFICIENT_SUPPORT'):
            evaluate(np,g,z,d,f,s,y)


if __name__=='__main__':
    unittest.main()
