from PIL import Image
import unittest
import context as C
from fit import fraction
from project_candidates import project

class Fixture(unittest.TestCase):
 def key(self):
    return next(i for i in range(20) if C.token(i,0,'identity-arm')%2==0)
 def test_exact_control_and_target_crop(self):
    b=[(485,485,510,510),(20,20,80,80)];c=[8,0]
    a=C.crop_plan(b,c,1024,1024,self.key(),0,expert=False)
    z=C.crop_plan(b,c,1024,1024,self.key(),0,expert=True)
    self.assertIsNone(a.rect);self.assertEqual(a.kept,(0,1))
    self.assertEqual(z.reason,'context_crop');self.assertEqual(z.kept,(0,))
    self.assertEqual(C.area(C.kept_xyxy(b,z)[0]),625)
 def test_no_partial_neighbor_regression(self):
    p=C.crop_plan([(485,485,510,510),(20,20,550,550)],[8,0],1024,1024,self.key(),0,expert=True)
    self.assertEqual(p.reason,'neighbor_cut_fallback')
    self.assertIsNone(p.rect);self.assertEqual(p.kept,(0,1))
 def test_sync_deferred_other_modality(self):
    p=C.crop_plan([(480,480,505,505)],[4],1024,1024,self.key(),0,expert=True)
    a=Image.new('RGB',(1024,1024),color=(8,8,8));b=Image.new('I;16',(1024,1024),color=1024)
    rc=C.crop_bundle((a,b),p)
    self.assertEqual(rc[0].size,rc[1].size);self.assertEqual(rc[1].getpixel((0,0)),1024)
    with self.assertRaises(ValueError):C.crop_bundle((a,Image.new('L',(3,4))),p)
 def test_ball_stays_in_control_not_target(self):
    raw={str(i):[[7,.3,.4,.2,.2,.51],[8,.5,.3,.05,.03,.49],[0,.6,.6,.1,.1,.47]] for i in range(600)}
    self.assertEqual(project(raw,'all12'),raw)
    self.assertEqual(project(raw,'target3')['30'],[raw['30'][1]])
 def test_absolute_schedule_no_warm_start_zero(self):
    self.assertEqual([fraction(i) for i in (0,99,100,1399)],[.2,1.,1.,.5])

if __name__=='__main__':unittest.main()
