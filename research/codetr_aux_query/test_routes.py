from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np
from pool_contract import Row,lineage_replay,offline_relations
from seal_frame import publish,digest
from pathlib import Path
from tempfile import TemporaryDirectory

@dataclass(frozen=True)
class Box:
    category:int
    xywh:tuple
    confidence:float
    @property
    def xyxy(self):
        x,y,w,h=self.xywh
        return (x-w/2,y-h/2,x+w/2,y+h/2)


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    A=(a[2]-a[0])*(a[3]-a[1]); B=(b[2]-b[0])*(b[3]-b[1])
    return x*y/(A+B-x*y)


class Test(unittest.TestCase):
    def test_atomic_no_overwrite(self):
        with TemporaryDirectory() as d:
            a=Path(d)/'one'
            publish(a,lambda f:f.write(b'original'))
            h=digest(a)
            with self.assertRaises(FileExistsError):
                publish(a,lambda f:f.write(b'wrong'))
            self.assertEqual(h,digest(a))

    def test_frozen_votes_and_bypass_order(self):
        a=Box(0,(.2,.3,.1,.1),.9); b=Box(1,(.25,.25,.12,.12),.8)
        c=Box(2,(.3,.35,.1,.1),.7);j=Box(2,(.8,.8,.1,.1),.6)
        state=[]
        core=SimpleNamespace(labels=['R6','R7','Q32'],ww=np.array([3,4,2]),c4={'s':[]},best={'s':[]},
            cfg={'best_weight':4},valid_box=lambda x:True,CUTOFF=.001,heads={0:SimpleNamespace(
                n_features_in_=32,predict=lambda x:np.full(len(x),.8))},fold={'s':0},
            pool_features=lambda boxes,r6,r7,k,mode:np.zeros((len(boxes),32)),
            nms=lambda inp,t:inp, submit=lambda inp,k:inp,compose=lambda pp,s,a:dict(REF=[
                Box(x.category,x.xywh,float(np.sqrt(x.confidence*.8))) for p in pp for x in p]),
            make_pool=lambda f,c,b,t,bw:(f,np.asarray([0]*len(f))))
        core.fuse=lambda pp,t,w:[x for bank in pp for x in bank]
        def trace(pp,t):
            state.append(tuple(core.ww))
            return core.fuse(pp,t,core.ww),[
                [[x.category,x.confidence*w,w,i,*x.xyxy]]
                for i,(w,bank) in enumerate(zip(core.ww,pp)) for x in bank]
        core.trace=trace
        p=[[Row(a,('r6',))],[Row(b,('r7',))],[Row(c,('Q32:3',))]]
        inject=[Row(j,('J_ATSS:0:3:2',))]
        outputs={k:lineage_replay(core,p,'s',2,inject,p[2],k)
                 for k in ('REF','SLOT','ADD','BYPASS')}
        self.assertEqual(state,[(3,4,2),(3,4,2),(3,4,2,2),(3,4,2)])
        self.assertEqual(len(outputs['REF']['top100']),3)
        self.assertFalse(any('J_' in x for r in outputs['BYPASS']['wbf_or_native'] for x in r.ids))
        self.assertTrue(any('J_' in x for r in outputs['BYPASS']['top100'] for x in r.ids))
        self.assertEqual(list(core.ww),[3,4,2])
        truth=[j]
        relations=offline_relations(outputs['REF']['top100'],outputs['BYPASS']['top100'],truth,iou)
        self.assertTrue(relations[0]['new_recall_50'])
        self.assertTrue(relations[0]['new_geometry']['0.95'])

if __name__=='__main__':unittest.main()
