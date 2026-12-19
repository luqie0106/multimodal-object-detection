"""Use true Box/scorer ABI on invented frames; never load H600."""
import io,pickle,unittest
import numpy as np
from e05_competition_eval import Box,score_competition,top_predictions
from rank_arms import construct
from run_archive import reopen_box_pickle,verify_same_winner_geometry

class Official(unittest.TestCase):
    def test_wbf_real_numpy_scalar_accepts_only_pinned_box_abi(self):
        r=Box(1,tuple(np.float64(x) for x in (.4,.4,.2,.2)),.73)
        f=reopen_box_pickle(io.BytesIO(pickle.dumps({'W-only':{'i':[r]}})),Box)
        self.assertEqual(f['W-only']['i'][0],r)
        with self.assertRaises(pickle.UnpicklingError):reopen_box_pickle(io.BytesIO(pickle.dumps(set)),Box)
    def test_stable_e05_reorder_and_true_geometry_winner(self):
        a=Box(1,(.3,.3,.1,.1),.5); b=Box(2,(.5,.5,.2,.2),.45)
        ref={'i':[a,b]};raw={'i':[Box(2,b.xywh,.7),Box(1,a.xywh,.6)]}
        arms,_=construct(ref,raw,['i'])
        arms['CROSS']['i']=top_predictions(arms['CROSS']['i'])
        labels={'i':[a,b]};o=np.array([[0]*10,[1]*10]);n=np.array([[1]*10,[0]*10]);keys={('i',0):0,('i',1):1}
        verify_same_winner_geometry(ref,arms['CROSS'],['i'],labels,keys,o,n,np)
        self.assertEqual(score_competition(labels,ref),score_competition(labels,arms['CROSS']))
        with self.assertRaises(ValueError):verify_same_winner_geometry(ref,arms['CROSS'],['i'],labels,keys,o,o,np)

if __name__=='__main__':unittest.main()
