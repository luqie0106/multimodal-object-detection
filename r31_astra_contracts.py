"""Tiny CPU contracts for the research-specific matching and supervision semantics."""
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
from r31_astra import Box, credit, target, np


def test_witness_capacity():
    a=Box(0,(.48,.5,.5,.5),.9); b=Box(0,(.52,.5,.5,.5),.8)
    wrong=Box(1,b.xywh,1.)
    one=credit([a,b],[a,wrong]); two=credit([a,b],[a,b,wrong])
    assert one[1,0]>0 and one[1,1]==0 and one[1,2]==one[1,0]
    assert two[1,1]>0 and two[1,2]==0
    # At strict .95 the shifted row has no witness; capacity resets at each IoU.
    assert np.all(one[1,-3:]==0) and two[1,-2]>0
    assert np.all(credit([a,b],[])==0)


def test_credit_target():
    a=Box(0,(.5,.5,.5,.5),1.); w=Box(1,a.xywh,.9)
    assert np.array_equal(target([a,w,a],[a]),[1.,0.,0.])
    assert np.array_equal(target([a,w,a],[a,w]),[1.,1.,0.])
    assert np.array_equal(target([a,w,a],[]),[0.,0.,0.])


if __name__=='__main__':
    test_witness_capacity(); test_credit_target(); print('pass: exclusive witness, class isolation, threshold reset, marginal TP label')
