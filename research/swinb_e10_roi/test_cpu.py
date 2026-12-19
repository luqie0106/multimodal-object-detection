import unittest
import torch
from bridge import *
from modal import same_crop,paired_branches,loss_same_samples,cross_scene_mapping
from visual import four_perturb,union_rows
from visual_scores import pure_rank,cross_fixed_order

def m(fl=False):
    return dict(img_shape=(64,128,3),ori_shape=(32,64,3),pad_shape=(64,128,3),
        batch_input_shape=(64,128),scale_factor=(2,2,2,2),flip=fl,flip_direction='horizontal' if fl else None)

class Tests(unittest.TestCase):
    def test_rectangular_and_flip_roundtrip(self):
        t=torch.tensor([[.2,.3,.1,.2]])
        for flip in (True,False):
            z=normalized_boxes(t,m(flip))
            y=orig_xyxy(z,m(flip))
            self.assertTrue(torch.allclose(y,torch.tensor([[9.6,6.4,16.,12.8]]),atol=1e-5))
    def test_mixed_dedup_source_id_and_original_rpn_backfill(self):
        r=torch.stack([torch.tensor([i%120,i//120,i%120+1,i//120+1,1-i/1000]) for i in range(220)]).float()
        q=r[[0,1,2]]
        a=torch.tensor([[110.,12.,114.,18.,.88]])
        b,u=freeze_sources(r,q,a,m())
        self.assertEqual(len(b.boxes),220)
        self.assertEqual([k for k,i in u.lineage].count('ATSS'),1)
        self.assertEqual(len(u.boxes),221);self.assertEqual(len(set(u.lineage)),221)
        self.assertEqual(u.lineage[100],('ATSS',0))
        self.assertEqual(u.lineage[101],('RPN',100))
    def test_union_stable_and_four_displacements(self):
        q=[1,.35,.35,.20,.20,.7]
        z,r=union_rows(('p2','p13'),{'p2':[q],'p13':[[*q[:5],.5]]})
        self.assertEqual(len(z),1);self.assertEqual(r,{'p2':(0,),'p13':(0,)})
        t=torch.tensor([[20.,20.,40.,40.]])
        g,ok,clip=four_perturb(t,m())
        self.assertEqual(ok.sum(),4);self.assertFalse(clip.any())
        self.assertTrue(torch.equal(g[0,0],torch.tensor([21.,20.,41.,40.])))
    def test_two_modalities_same_grid_mask_zero_init_and_gradient(self):
        a=torch.arange(64.).expand(32,-1)+torch.arange(32.)[:,None]/30.
        raw=torch.stack((a,a),0)[:,None]
        b=torch.tensor([[1.,1.,32.,32.],[85.,25.,109.,45.]])
        x=same_crop(raw,b,m(True))
        self.assertTrue(torch.equal(x[0],x[1]))
        self.assertTrue(((x[:,:,1]==0)|(x[:,:,1]==1)).all())
        branches=paired_branches(46,'cpu')
        original=torch.randn(2,13)
        self.assertTrue(torch.equal(branches['IR'](x[1],original)[1],original))
        loss=loss_same_samples(branches,x,original,torch.tensor([1,12]))
        self.assertTrue(torch.equal(loss['IR'],loss['RGB']))
        loss['IR'].backward();loss['RGB'].backward()
        self.assertTrue(bool(branches['IR'].delta.weight.grad.abs().sum()>0))
    def test_cross_scene_derangement_and_fixed_seats(self):
        row=[1,.35,.35,.20,.20,.7]
        b=[dict(row=row,scene=s,stem=s,position=0,
            metrics=dict(cls_margin_bg=v,cls_margin_other=v,D=.1,U=.2,stability_known=True))
             for s,v in [('a',1.),('b',-1.)]]
        d,info=pure_rank(b)
        self.assertEqual(info['cross_scene'],2)
        self.assertEqual(d['C_PERM'][0][-1],d['C'][1][-1])
        self.assertEqual(cross_fixed_order(d['REF'],d['C_PERM'])[0][:5],row[:5])
        self.assertEqual(cross_scene_mapping([
             dict(scene='a',stem='a',row_id=0,area_bin=1,**{'class':1}),
             dict(scene='b',stem='b',row_id=0,area_bin=1,**{'class':1})]),[1,0])
