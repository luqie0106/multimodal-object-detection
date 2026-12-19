"""Portable opt-in engineering fixtures, no old cache or scorer side effects."""
import json
import unittest
import numpy as np
from edge import BINS,FACE,coordinates,decode,gather,offset_target,crop_rect,stable_jitter
from study import model,probability

class Check(unittest.TestCase):
    def test_axis_and_half_patch(self):
        grid=np.empty((20,20,2),np.float32)
        grid[:,:,0]=np.arange(20);grid[:,:,1]=np.arange(20)[:,None]
        uv,m=coordinates([6,8,19,23],(0,0,32,32))
        self.assertEqual(m.tolist(),[True]*4)
        f=gather(grid,uv,m)
        for e in range(4):
            a=uv[e].mean(2).transpose(1,0,2)
            np.testing.assert_allclose(f[e].reshape(4,6),np.c_[a[:,0],a[:,1],a[:,0]-a[:,1]],atol=1e-6)
            self.assertTrue((f[e].reshape(4,6)[:,4+e%2]*FACE[e]>0).all())

    def test_signed_target_and_half_decode(self):
        q=np.array([10.,10.,30.,30.])
        residual,j=offset_target(q,[10.8,10.8,29.2,29.2])
        np.testing.assert_allclose(BINS[j],[.04]*4)
        a=decode(dict(xyxy=q.tolist(),wh=(40,40),visible=[True,False,True,True]),BINS[j])
        np.testing.assert_allclose(a,[.5,.495,.48,.49])
        self.assertEqual(crop_rect([-1,2,5,10],(12,20)),(0,0,7,12))
        np.testing.assert_array_equal(stable_jitter(q,'toy',5),stable_jitter(q,'toy',5))

    def test_origin_class_and_visibility_head(self):
        r=np.tile(np.eye(9,dtype=np.float32),(24,1))*4
        y=np.tile(np.arange(9),24)
        w=model(r,y,0)
        p=probability(r/np.sqrt(9),w)
        np.testing.assert_array_equal(np.argmax(p,axis=1),y)
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue(np.allclose(p.sum(1),1.))

if __name__=='__main__':unittest.main()
