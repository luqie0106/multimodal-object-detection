"""Fabricated pixels only. No device selection, model, dataset or formal experiment."""
from io import BytesIO
import unittest
import numpy as np
from PIL import Image
from j_guide import check_orient, read_depth, ImageGuides

try:
    import torch
except ModuleNotFoundError:
    torch=None


def png(arr):
    b=BytesIO()
    Image.fromarray(arr).save(b,format='PNG')
    b.seek(0)
    return b


def pixel_window(a,x,y):
    return a[max(0,y-1):y+2,max(0,x-1):x+2]


def scalar_depth(a,x,y):
    w=pixel_window(a,x,y).ravel()
    p=w[w>0]
    return np.log(np.median(p)) if len(p)*2>=len(w) and len(p)>0 else None


def ref_weights(x,y,guides,arm):
    u,v=128*x-.5,128*y-.5
    i,j=int(np.floor(u)),int(np.floor(v))
    dx,dy=u-i,v-j
    w=np.array([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy])
    if i<0 or i+1>=128 or j<0 or j+1>=128:
        return w,w
    k=np.ones(4)
    active={'Rg':'R','J':'RID','S':'RID','J-D':'RI','J-I':'RD'}[arm]
    pts=[(x,y)]+[((p+.5)/128,(q+.5)/128) for p,q in ((i,j),(i+1,j),(i,j+1),(i+1,j+1))]
    for m in active:
        a=guides[m]
        if a is None: continue
        h,ww=a.shape[:2]
        p=[(int(ww*xx),int(h*yy)) for xx,yy in pts]
        d=([scalar_depth(a,ux,uy) for ux,uy in p] if m=='D' else
           [np.median(pixel_window(a,ux,uy),axis=(0,1)) for ux,uy in p])
        if any(q is None for q in d): continue
        dif=np.array([np.abs(d[0]-z).mean() for z in d[1:]])
        span=np.ptp(dif)
        if span>0:
            a=(dif.max()-dif)/span
            k+=(a[::-1] if arm=='S' and m!='R' else a)/3
    return w,w*k/(w*k).sum()


class Synthetic(unittest.TestCase):
    def test_png_original_depth_and_black(self):
        a=np.array([[0,1,256,4096],[65535,128,65534,60000]],dtype=np.uint16)
        z,tag=read_depth(png(a),(4,2))
        self.assertEqual(tag,'PNG/16/0')
        np.testing.assert_array_equal(z,a)
        self.assertEqual(z.dtype,np.int32)
        for v in (np.ones((2,4),np.uint8),np.ones((2,4,3),np.uint8)):
            d,tag=read_depth(png(v),(4,2))
            self.assertIsNone(d); self.assertIn(tag,('PNG/8/0','PNG/8/2'))
        with self.assertRaises(ValueError): read_depth(png(a),(2,4))
        self.assertIsNone(scalar_depth(np.array([[0,0],[0,4000]]),0,0))
        self.assertAlmostEqual(scalar_depth(np.array([[0,400],[0,600]]),0,0),np.log(500))
        self.assertIsNone(scalar_depth(np.zeros((5,5)),2,2))

    def test_orientation(self):
        im=Image.new('RGB',(4,5))
        check_orient(im,(4,5))
        im.getexif()[274]=6
        with self.assertRaises(ValueError): check_orient(im,(4,5))

    def test_oracle_weight_and_border(self):
        a=np.zeros((512,512,3),dtype=np.uint8);a[:,260:]=240
        b=np.zeros((512,512,3),dtype=np.uint8);b[260:]=100
        d=np.full((512,512),2000,dtype=np.uint16);d[:,260:]=60000
        x,y=(64.25+.5)/128,(64.5+.5)/128
        _,j=ref_weights(x,y,dict(R=a,I=b,D=d),'J')
        _,s=ref_weights(x,y,dict(R=a,I=b,D=d),'S')
        self.assertGreater(np.max(np.abs(j-s)),1e-4)
        self.assertAlmostEqual(j.sum(),1.)
        self.assertAlmostEqual(s.sum(),1.)
        p,q=ref_weights(0.,.3,dict(R=a,I=b,D=d),'J')
        np.testing.assert_array_equal(p,q)
        p,q=ref_weights(x,y,dict(R=a*0,I=b*0,D=d*0),'J')
        np.testing.assert_allclose(p,q,atol=1e-12)
        for arm in ('Rg','J','S','J-D','J-I'):
            p,q=ref_weights(x,y,dict(R=a,I=b,D=d),arm)
            r=(q/p)[p>0]
            self.assertLessEqual(r.max()/r.min(),2.+1e-10)

    @unittest.skipIf(torch is None,'PyTorch absent in the permitted synthetic-test environment')
    def test_tensor_sparse_weights_against_independent_oracle(self):
        rng=np.random.default_rng(213)
        R=rng.integers(0,256,(321,280,3),dtype=np.uint8)
        I=rng.integers(0,256,(321,280,3),dtype=np.uint8)
        D=rng.integers(0,65536,(321,280),dtype=np.int32)
        D[::4]=0
        g=ImageGuides((R,I,D,'PNG/16/0'),'cpu')
        xy=np.array([[0,.2],[1,1],[.5,.5],[.486,.226],[.6,.4],[.753,.913]],dtype=np.float32)
        t=torch.from_numpy(xy).reshape(1,2,3,2)
        for arm in ('Rg','J','S','J-D','J-I'):
            _,orig,mod,valid,_=g.weights(t,arm)
            for i,(x,y) in enumerate(xy):
                b,bp=ref_weights(float(x),float(y),dict(R=R,I=I,D=D),arm)
                np.testing.assert_allclose(orig.reshape(-1,4)[i].numpy(),b,atol=4e-6)
                if valid.flatten()[i]:
                    np.testing.assert_allclose(mod.reshape(-1,4)[i].numpy(),bp,atol=4e-6)
                else:
                    assert x in (0,1) or y in (0,1) or np.max(np.abs(bp-b))<4e-6

    @unittest.skipIf(torch is None,'PyTorch absent in the permitted synthetic-test environment')
    def test_tensor_native_aggregation_border_and_uniform_guides(self):
        import torch.nn.functional as f
        constant=np.zeros((65,56,3),dtype=np.uint8)
        guide=ImageGuides((constant,constant,None,'PNG/8/0'),'cpu')
        torch.manual_seed(16)
        value=[torch.rand(1,8,32,sz*sz) for sz in (128,64,32)]
        loc=torch.rand(1,300,8,12,2)*1.2-.1
        w=torch.softmax(torch.rand(1,300,8,12),-1)
        s=(128,64,32)
        grids=(2*loc-1).permute(0,2,1,3,4).flatten(0,1).split((3,6,3),-2)
        vals=[f.grid_sample(v.reshape(8,32,z,z),gx,mode='bilinear',padding_mode='zeros',align_corners=False)
              for v,z,gx in zip(value,s,grids)]
        native=(torch.cat(vals,-1)*w.permute(0,2,1,3).reshape(8,1,300,12)).sum(-1).reshape(1,256,300).permute(0,2,1)
        gg=guide.core(value,[(a,a) for a in s],loc,w,(3,6,3),'F0',None)
        jj=guide.core(value,[(a,a) for a in s],loc,w,(3,6,3),'J',None)
        assert torch.equal(native,gg) and torch.equal(native,jj)


if __name__=='__main__':
    unittest.main(verbosity=2)
