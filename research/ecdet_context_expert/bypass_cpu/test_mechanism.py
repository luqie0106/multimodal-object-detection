from dataclasses import dataclass
from collections import Counter
from types import SimpleNamespace
import unittest
import numpy as np
from mechanism import bypass,observe,real_members

@dataclass(frozen=True)
class B:
    category:int
    xywh:tuple
    confidence:float
    @property
    def xyxy(self):
        x,y,w,h=self.xywh
        return x-w/2,y-h/2,x+w/2,y+h/2

class Test(unittest.TestCase):
    def test_fixed_denominator_and_native_no_average(self):
        old=B(1,(.5,.5,.1,.1),.72)
        new=B(1,(.35,.35,.1,.1),.60)
        rows,ids=bypass(SimpleNamespace(Box=B),([old],[[[1,1.30]]],[((2,(0,)),)]),[new],4.,2)
        self.assertEqual(rows[0].xywh,old.xywh)
        self.assertAlmostEqual(rows[0].confidence,.325)
        self.assertAlmostEqual(rows[1].confidence,.30)
        self.assertTrue(np.allclose(rows[1].xywh,new.xywh))
        self.assertEqual(ids,[((2,(0,)),),((25,(0,)),)])
    def test_no_fuzzy_lineage(self):
        b=B(1,(.5,.5,.2,.2),.5)
        r=[1,1.,2.,0.,*b.xyxy]
        self.assertEqual(real_members([[b]],[2.],[[r]]),[((0,(0,)),)])
        r[4]+=.01
        with self.assertRaises(ValueError):real_members([[b]],[2.],[[r]])
    def test_consumption_stages_separate_and_exclude_old_coverage(self):
        g=[[1,.35,.35,.1,.1,1.]]
        source=[[1,.35,.35,.1,.1,.7]]
        strong=[[0],source[0],1,'new_source_only',[1,.9,.2,101,True,0],'scored']
        weak=[[0],[1,.40,.40,.1,.1,.2],2,'changed_mature_members',None,'pre200_displaced']
        cs=Counter();observe(cs,np,source,[weak,strong],[],g,42.,.001000000047)
        self.assertEqual(cs['native_cover_not_in_baseline_final','0.9'],1)
        self.assertEqual(cs['same_cluster_average_loss/changed_mature_members','0.9'],1)
        self.assertEqual(cs['Top100_displaced_after_NMS90','0.9'],1)
        cs=Counter();observe(cs,np,source,[strong],source,g,42.,.001)
        self.assertEqual(cs['native_same_gt_already_in_baseline_final','0.9'],1)
        self.assertEqual(cs['gt_stage_loss:after_credit_cutoff_and_NMS90>after_Top100','0.9'],0)

if __name__=='__main__':unittest.main()
