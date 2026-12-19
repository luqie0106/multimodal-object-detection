"""One lightweight no-assignment/no-data test of selection, swaps and ties."""
import sys,unittest
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parent.parent/'e13_fixed_list')]
from e05_competition_eval import Box,valid_box
from postproc_eval import submit
import mechanism as M
from direct import choices,one_frame

def q(x,p=.7):return [1,x,.5,.2,.2,p]
box=lambda r:Box(r[0],tuple(r[1:5]),r[5])

class Direct(unittest.TestCase):
    def test_ordinal_reversal_uses_no_prefix(self):
        w=[q(.489),q(.507)];pair=[q(.491),q(.509)]
        self.assertEqual(choices(M,pair,w,[q(.489),q(.500)]),(0,1,False))
    def test_no_witness_and_ordinal_tie(self):
        a=q(.5);o=q(.506,.03*a[5]);c=q(.509,.03*a[5])
        self.assertEqual(choices(M,[o,c],[],[a]),(0,0,True))
        self.assertEqual(choices(M,[o,c],[q(.503),q(.517)],[a]),(0,1,True))
    def test_exact_seat_and_reject_bad_primary(self):
        a=q(.5);o=q(.506,.03*a[5]);c=q(.509,.03*a[5]);seats=[[0,11,31,1,0]]
        z=dict(A=[a],O=[a,o],C=[a,c],G=[a,c],P=[a,o]);stats=Counter()
        out,trace=one_frame(M,z,seats,[q(.503)],[q(.517)],box,submit,valid_box,stats)
        self.assertEqual(out,z['O']); self.assertEqual(trace,[[1,0,11,31,1,0]])
        self.assertEqual(stats['decision_disagreements'],1);self.assertEqual(stats['G_CTX_to_G0_ORD'],1)
        z['G']=[a,o]
        with self.assertRaises(AssertionError):
            one_frame(M,z,seats,[q(.503)],[q(.517)],box,submit,valid_box,Counter())
if __name__=='__main__':
    unittest.main()
