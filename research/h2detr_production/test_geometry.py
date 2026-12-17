import math
import unittest
from native import to_rows
class ContractFixture(unittest.TestCase):
    def test_anchor_and_inverse(self):
        box=(.15,.25,.45,.65)
        a=to_rows([2],[box],[.95])[0]
        b=to_rows([2],[(1-box[2],box[1],1-box[0],box[3])],[.95],True)[0]
        self.assertEqual(2,a[0])
        for v,w in zip(a,b): self.assertAlmostEqual(v,w,places=15)
    def test_no_scale_clip_or_class_drift(self):
        a=to_rows([11],[(-.1,.2,1.3,.6)],[.8])[0]
        self.assertEqual(a[1],.5)
        self.assertEqual(a[3],1.)
        self.assertEqual(to_rows([0],[(1.1,.1,1.2,.2)],[.5]),[])
        for bad in ((12,0.2),(1.5,.2),(4,float('nan')),(1,-.1)):
            with self.assertRaises(ValueError): to_rows([bad[0]],[(0,0,1,1)],[bad[1]])

if __name__=='__main__':unittest.main()
