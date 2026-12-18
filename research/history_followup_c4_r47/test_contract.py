from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from frozen import *
from score import append_final

class Contracts(unittest.TestCase):
 def test_constants(self):
  self.assertEqual(CHRON, {25:2190,50:4389,100:8786})
  self.assertEqual((LIMITS['gpu_s'],LIMITS['cpu_s'],LIMITS['r47_cpu_s']),(300,960,480))
  self.assertTrue(all(len(s)==64 for s in PINS.values()))
 def test_publish_never_replaces(self):
  with TemporaryDirectory() as d:
   p=Path(d)/'r.json';emit(p,{'old':3})
   with self.assertRaises(FileExistsError):emit(p,{'new':42})
   self.assertEqual(rd(p),{'old':3})
 def test_original_bypasses_channels_score_realcredit(self):
  evt=[]
  ids=[i for i in range(26) if i!=19]
  # Sum 42.5; each slot first x coordinate tags its original identity.
  w={i:1 for i in ids};w[21]=4;w[22]=4;w[25]=2;w[20]=4;w[23]=4;w[24]=4;w[12]=2.5
  rows={i:[[0,i/100,0.,.03,.04,.12]] for i in ids}
  def box(c,x,s):return SimpleNamespace(category=c,xywh=x,confidence=s)
  new=[box(1,(.97,.85,.04,.06),.17)]
  def n(rows,a):
   evt.append(('nms',rows[0].xywh[0],a));return rows
  def f(per,a,ww):
   self.assertEqual([r[0].xywh[0] for r in per],[i/100 for i in ids]+[.97])
   self.assertEqual((len(ww),sum(ww),ww[-1],a),(26,44.5,2,.75));return ['fused']
  def m(f,c,b,w,nb):
   self.assertEqual((f,c[0].xywh[0],b[0].xywh[0],w,nb),(['fused'],.22,.21,44.5,4))
   return ['pool'],['kind']
  def r(p,a,b,k,h,name):
   self.assertEqual((p,a[0].xywh[0],b[0].xywh[0],k,h,name),(['pool'],.16,.17,['kind'],123,'TransferExpanded'))
   return 'ok'
  self.assertEqual(append_final(rows,w,123,new,Box=box,nms=n,fuse=f,make_pool=m,rerank_pool=r),'ok')
  self.assertEqual(len([e for e in evt if e[1]==.97]),1)
  self.assertIn(('nms',.22,.9),evt)
  self.assertIn(('nms',.21,.7),evt)

if __name__=='__main__':unittest.main()
