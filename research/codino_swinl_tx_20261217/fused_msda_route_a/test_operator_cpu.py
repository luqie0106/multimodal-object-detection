"""Independent CPU geometry oracle, reduction/three gradients and the Torch Function wiring."""
import json,os,pathlib,unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
import fused_msda as ms

def piecewise(value,hw,g,w):
    # Direct normalized x/y -> pixel centers; gather four neighbors with
    # zero outside. Int floor only locates the piece, gradients stay on x/y.
    B,_,H,C=value.shape;Q=g.size(1);P=g.size(4)
    all_batches=[]
    for b in range(B):
        items=[]
        for q in range(Q):
            heads=[]
            for h in range(H):
                base=0; acc=value[b,0,h]*0 + (g[b,q,h].sum()+w[b,q,h].sum())*0
                for i,(hh,ww) in enumerate(hw):
                    for p in range(P):
                        x,y=g[b,q,h,i,p]
                        X=x*ww-.5;Y=y*hh-.5
                        col,row=int(X.detach().floor()),int(Y.detach().floor())
                        dx,dy=X-col,Y-row
                        for yy,cy in ((row,1-dy),(row+1,dy)):
                            for xx,cx in ((col,1-dx),(col+1,dx)):
                                if 0<=yy<hh and 0<=xx<ww:
                                    acc=acc+cy*cx*w[b,q,h,i,p]*value[b,base+yy*ww+xx,h]
                    base+=hh*ww
                heads.append(acc)
            items.append(torch.cat(heads))
        all_batches.append(torch.stack(items))
    return torch.stack(all_batches)

def inputs(dtype=torch.float32):
    B,Q,H,C,L,P=2,5,2,32,3,3
    hw=((2,3),(1,4),(3,1)); S=sum(h*w for h,w in hw)
    v=torch.randn(B,H,S,C*2,dtype=dtype).transpose(1,2)[...,::2]
    loc=torch.empty(B,Q,H,L,P,4,dtype=dtype)[...,::2].uniform_(.05,.96)
    loc[0,0,0,0,0]=torch.tensor([-.13,.66],dtype=dtype)
    loc[1,1,0,1,0]=torch.tensor([1.11,.44],dtype=dtype)
    loc[1,0,0,2,1]=torch.tensor([-2.0,3.0],dtype=dtype)
    w=torch.randn(B,H,Q,L,P*2,dtype=dtype).transpose(1,2)[...,::2]
    assert not v.is_contiguous() and not loc.is_contiguous() and not w.is_contiguous()
    return hw,[q.requires_grad_() for q in (v,loc,w)]

class Test(unittest.TestCase):
    summary={}
    def setUp(self):
        torch.manual_seed(333)
        ms.LAYOUTS.clear();ms.LAYOUT_BY_ID.clear()

    def test_01_independent_fp32_geometry_and_three_grads(self):
        # Deliberately asymmetric feature maps and masked/out-of-bounds points.
        hw,(v,g,w)=inputs()
        s,i=ms.layout(hw,'cpu')
        y=ms.apply(v,s,i,g,w,64)
        r=piecewise(v,hw,g,w)
        z=torch.randn_like(y)
        ours=torch.autograd.grad(y,(v,g,w),z)
        expected=torch.autograd.grad(r,(v,g,w),z)
        self.assertEqual(tuple(y.shape),(2,5,64))
        for a,b in zip((y,*ours),(r,*expected)):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-5)
            self.assertTrue(bool(a.isfinite().all()))
        self.assertTrue(all(float(a.abs().sum())>0 for a in ours))
        self.summary['fp32_max_abs']=[float((a-b).detach().abs().max()) for a,b in zip((y,*ours),(r,*expected))]
        self.summary['three_gradients']=['value','locations_xy','attention']
        # Explicit VJP at a fully out-of-range point must be exactly zero.
        self.assertEqual(float(ours[1][1,0,0,2,1].abs().sum()),0.)

    def test_02_bf16_io_and_real_autograd_function_routing(self):
        hw,(v,g,w)=inputs(torch.bfloat16)
        s,i=ms.layout(hw,'cpu')
        class MockOnly:
            def forward(self,vv,ss,ii,gg,ww,step):
                assert (ss is s and ii is i and step==2)
                assert all(q.dtype==torch.float32 and q.is_contiguous() for q in (vv,gg,ww))
                return piecewise(vv,hw,gg,ww)
            def backward(self,vv,ss,ii,gg,ww,z,step):
                assert z.is_contiguous() and z.dtype==torch.float32 and ss is s and ii is i
                with torch.enable_grad():
                    t=[u.detach().requires_grad_() for u in (vv,gg,ww)]
                    return torch.autograd.grad(piecewise(t[0],hw,t[1],t[2]),t,z)
        native_wiring=ms._Fused.apply(v.float().contiguous(),s,i,g.float().contiguous(),w.float().contiguous(),2,MockOnly()).to(v.dtype)
        actual=ms.apply(v,s,i,g,w,2)
        z=torch.randn_like(actual)
        ga=torch.autograd.grad(actual,(v,g,w),z)
        gb=torch.autograd.grad(native_wiring,(v,g,w),z)
        self.assertTrue(all(u.dtype==torch.bfloat16 for u in (actual,native_wiring,*ga,*gb)))
        torch.testing.assert_close(actual,native_wiring,rtol=.008,atol=.001)
        for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=.016,atol=.002)
        self.summary['bf16_max_abs']=[float((a.float()-b.float()).detach().abs().max()) for a,b in zip((actual,*ga),(native_wiring,*gb))]
        self.summary['fused_function_wiring_only_mock']=True

    def test_03_strict_shape_order_offsets_version_and_capacity(self):
        hw=((2,3),(1,4),(3,1))
        s,i=ms.layout(hw,'cpu');ss,ii=ms.layout(hw,torch.device('cpu'))
        self.assertTrue(s is ss and i is ii)
        self.assertEqual(i.tolist(),[0,6,10])
        shapeshift=(hw[1],hw[0],hw[2]) # total equal, order/cumulative offsets not equal
        a,b=ms.layout(shapeshift,'cpu')
        self.assertTrue(a is not s and b is not i)
        self.assertEqual(b.tolist(),[0,4,10])
        self.assertEqual(ms.validate_layout(a,b,13,torch.device('cpu')),shapeshift)
        with self.assertRaises(ValueError):ms.validate_layout(s,b,13,torch.device('cpu'))
        with self.assertRaises(ValueError):ms.validate_layout(a,b,12,torch.device('cpu'))
        with self.assertRaises(ValueError):ms.validate_layout(a.clone(),b.clone(),13,torch.device('cpu'))
        b[1].add_(1)
        with self.assertRaises(ValueError):ms.layout(shapeshift,'cpu')
        with torch.inference_mode():
            x,y=ms.layout(((13,3),),'cpu')
            self.assertEqual(ms.validate_layout(x,y,39,torch.device('cpu')),((13,3),))
        for n in range(2,20):ms.layout(((n,n+1),),'cpu')
        self.assertEqual(len(ms.LAYOUTS),ms.LAYOUT_LIMIT)
        self.assertEqual(len(ms.LAYOUT_BY_ID),ms.LAYOUT_LIMIT)
        with self.assertRaises(ValueError):ms.validate_layout(s,i,13,torch.device('cpu'))

    def test_04_metadata_not_read_back_in_operator(self):
        hw,(v,g,w)=inputs()
        s,i=ms.layout(hw,'cpu')
        with patch.object(torch.Tensor,'tolist',side_effect=AssertionError('forbidden data roundtrip')):
            y=ms.apply(v,s,i,g,w,2)
        self.assertTrue(bool(y.isfinite().all()))
        with self.assertRaises(ValueError):ms.apply(v,s,i,g[...,0],w,2)
        with self.assertRaises(ValueError):ms.apply(v,s,i,g,w[:,:,:,:2],2)
        with self.assertRaises(ValueError):ms.apply(v,s,i,g,w,0)

    def test_05_sdpa_cpu_feasibility_only_no_graph_change(self):
        # MMCV drops attention weights already, but keep the v4 graph unchanged.
        m=torch.nn.MultiheadAttention(256,8,dropout=0.0,batch_first=False)
        x=torch.randn(17,2,256,requires_grad=True)
        mask=torch.zeros(17,17,dtype=torch.bool);mask[8:,:5]=True
        p=torch.zeros(2,17,dtype=torch.bool);p[1,-3:]=True
        a=m(x,x,x,attn_mask=mask,key_padding_mask=p,need_weights=True)[0]
        b=m(x,x,x,attn_mask=mask,key_padding_mask=p,need_weights=False)[0]
        z=torch.randn_like(a)
        u=torch.autograd.grad(a,x,z)[0];v=torch.autograd.grad(b,x,z)[0]
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-6)
        torch.testing.assert_close(u,v,rtol=1e-4,atol=4e-6)
        self.summary['sdpa_cpu_fixture_max_abs']=[float((a-b).detach().abs().max()),float((u-v).abs().max())]
        self.summary['sdpa_enabled_in_graph']=False

    def test_06_fp32_and_bf16_no_nonfinite_mask_or_cuda_dispatch(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(ms._cuda_impl.cache_info().currsize,0)

    def test_07_consolidated_guards_still_fail_on_invalid_loss_or_gradient(self):
        import fit,freeze
        class Heads:
            def __init__(self,bad=False):self.bad=bad
            def __call__(self,*a,**k):
                p=torch.tensor([2.0],requires_grad=True)
                return dict(loss_cls=p,dn_loss_cls=p,rpn_loss=p,loss_cls0=p,
                            loss_cls1=[p,p],loss_cls_aux=p*float('nan') if self.bad else p)
        q={'inputs':None,'data_samples':None}
        out,ls=fit.loss_parts(Heads(),q,torch,'cpu')
        self.assertEqual(float(out),14.)
        self.assertEqual(len(ls),6)
        del out,ls
        with self.assertRaisesRegex(FloatingPointError,'loss_cls_aux'):fit.loss_parts(Heads(True),q,torch,'cpu')
        class Grouped:
            def __init__(self):
                self.ns=[v+'weight' for v in freeze.TRAIN_PATHS.values()]
                self.ps=[torch.nn.Parameter(torch.ones(2)) for _ in self.ns]
                for i,p in enumerate(self.ps):p.grad=torch.tensor([0.,float(i+1)])
            def named_parameters(self):return iter(zip(self.ns,self.ps))
        u=Grouped()
        norms=freeze.group_grad(u)
        self.assertEqual([d['norm'] for d in norms.values()],list(range(1,8)))
        u.ps[-1].grad=torch.tensor([0.,float('nan')])
        with self.assertRaisesRegex(AssertionError,'atss'):freeze.group_grad(u)
        self.summary['consolidated_fail_closed_guards']=True

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test))
    if r.wasSuccessful():
        pathlib.Path(__file__).with_name('operator-cpu.json').write_text(json.dumps(
            dict(status='PASS_CPU_ONLY',tests=r.testsRun,cuda_initialized=torch.cuda.is_initialized(),
                 native_cuda_kernel_executed=False,autograd_adapter_mock_only=True,**Test.summary),indent=2)+'\n')
    raise SystemExit(not r.wasSuccessful())
