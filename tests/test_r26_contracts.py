"""Bounded CPU admission checks. No detector checkpoint, training study, or H600 selection."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from r24_data import read, save, sha
from r26_a import edge_fuse, strict_permutation
from r26_boundary import BoundaryHead, buckets, decode, apply_residual, edge_grid, jitter, crop, boundary_loss, refine
from r26_native import NativeCapture, distribution_stats

torch.set_num_threads(2)
CFG = read('mmd_r26.json')


def native_classes():
    """Execute selected REAL pinned source definitions without importing its training dependencies."""
    source = Path(read('mmd_r15_deimv2.json')['source_root']) / 'engine/deim'
    ns = dict(torch=torch, nn=nn, F=F, copy=copy, init=nn.init, get_activation=lambda name: nn.ReLU())
    def convert(x):
        return torch.cat([(x[..., :2]+x[..., 2:])/2, x[..., 2:]-x[..., :2]], -1)
    ns.update(box_xyxy_to_cxcywh=convert, inverse_sigmoid=lambda x: torch.logit(x.clamp(1e-6,1-1e-6)))
    selected = {'dfine_utils.py': {'weighting_function','distance2bbox'},
                'dfine_decoder.py': {'MLP','Integral','LQE'}, 'deim_decoder.py': {'TransformerDecoder'}}
    for file,names in selected.items():
        tree = ast.parse((source/file).read_text())
        tree.body = [n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        exec(compile(tree,str(source/file),'exec'),ns)
    return ns


class Contracts(unittest.TestCase):
    def test_actual_native_eval_hooks_and_physical_decode(self):
        ns = native_classes()
        class Layer(nn.Module):
            def forward(self, target, *args):
                return target + .01
        class Wrapper(nn.Module):
            def __init__(self,bins):
                super().__init__()
                self.decoder = nn.Module()
                d = self.decoder
                d.up, d.reg_scale = nn.Parameter(torch.tensor([.5]),requires_grad=False), nn.Parameter(torch.tensor([4.]),requires_grad=False)
                d.integral = ns['Integral'](bins)
                d.decoder = ns['TransformerDecoder'](8,Layer(),Layer(),2,2,bins,d.reg_scale,d.up,layer_scale=1)
                self.bbox = nn.ModuleList([nn.Linear(8,4*(bins+1)) for _ in range(2)])
                self.score = nn.ModuleList([nn.Linear(8,12) for _ in range(2)])
                self.pos = nn.Linear(4,8); self.pre = nn.Linear(8,4)
            def forward(self,x,ref,memory):
                d=self.decoder
                out=d.decoder(x,ref,memory,[(2,2)],self.bbox,self.score,self.pos,self.pre,d.integral,d.up,d.reg_scale)
                return dict(pred_boxes=out[0][-1],pred_logits=out[1][-1])
        for reg_max in (16,32):
            torch.manual_seed(26)
            model=Wrapper(reg_max).eval()
            args=(torch.randn(1,5,8),torch.randn(1,5,4),torch.randn(1,4,8))
            with torch.no_grad():
                original=model(*args)
                with NativeCapture(model) as cap:
                    observed=model(*args)
                self.assertTrue(all(torch.equal(original[k],observed[k]) for k in original))
                logits=cap.value['corners'][0].reshape(5,4,reg_max+1)
                stats=distribution_stats(logits,cap.value['refs'][0],cap.value['support'],4)
                cx=observed['pred_boxes'][0]
                xy=torch.cat([cx[:,:2]-cx[:,2:]/2,cx[:,:2]+cx[:,2:]/2],1)
                torch.testing.assert_close(stats['mean'],xy,atol=1e-6,rtol=1e-5)
                self.assertEqual(len(cap.value['support']),reg_max+1)
                self.assertTrue((stats['variance']>=0).all())
            self.assertFalse(model.training)
            self.assertEqual(len(model.decoder.decoder._forward_hooks),0)

    def test_boundary_target_decode_deployment(self):
        target=torch.tensor([[-.111,.019,.121,-.003]])
        idx,fine=buckets(target,.2,33)
        logits=torch.full((1,4,33),-100.); logits.scatter_(-1,idx[...,None],100.)
        offset=torch.zeros_like(logits).scatter_(-1,idx[...,None],torch.atanh((fine*2).clamp(-.999999,.999999))[...,None])
        residual=decode(logits,offset,.2)
        torch.testing.assert_close(residual,target,atol=1e-6,rtol=0)
        anchor=torch.tensor([[.3,.3,.7,.7]])
        deployed=apply_residual(anchor,residual)
        want=anchor+target*torch.tensor([-1,-1,1,1])*.4
        torch.testing.assert_close(deployed,want)
        torch.testing.assert_close(apply_residual(anchor,torch.zeros_like(target)),anchor,rtol=0,atol=0)

    def test_four_normals_and_crop_restore(self):
        grid=edge_grid(CFG['B'],'cpu',torch.float32)
        self.assertTrue((grid[0,:,-1,0]<grid[0,:,0,0]).all())
        self.assertTrue((grid[1,:,-1,1]<grid[1,:,0,1]).all())
        self.assertTrue((grid[2,:,-1,0]>grid[2,:,0,0]).all())
        self.assertTrue((grid[3,:,-1,1]>grid[3,:,0,1]).all())
        image=Image.fromarray(np.random.default_rng(2).integers(0,255,(127,211,3),dtype=np.uint8))
        x=crop(image,np.array([-.03,.1,.4,.8]),CFG['B'])
        self.assertEqual(tuple(x.shape),(3,224,224)); self.assertTrue(torch.isfinite(x).all())

    def test_trainable_early_features_and_identity(self):
        cfg=copy.deepcopy(CFG)
        # Strict official weights if present locally; no downloads and no performance claim.
        if not Path(cfg['weight_path']).exists():
            cfg['weight_path']=str(Path.home()/'Downloads/resnet18-f37072fd.pth')
        self.assertTrue(Path(cfg['weight_path']).exists())
        torch.manual_seed(26)
        anchor=torch.tensor([[.2,.2,.7,.7],[.1,.1,.5,.5]])
        batch=dict(image=torch.randn(2,3,224,224),geo=torch.randn(2,18),anchor=anchor,
                   target=anchor+torch.tensor([[-.01,.01,.02,-.01],[0,0,0,0]]),positive=torch.tensor([True,False]))
        for mode in ('Geometry','Image-aware','Image-shuffle'):
            head=BoundaryHead(cfg,mode).train()
            optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3)
            before=head.backbone[0].weight.detach().clone() if head.visual else None
            value=boundary_loss(head,batch); self.assertTrue(torch.isfinite(value)); value.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None))
            optimizer.step()
            if head.visual:
                self.assertFalse(torch.equal(before,head.backbone[0].weight))
                self.assertFalse(head.backbone[1].training)
            with torch.no_grad():
                head.keep[-1].weight.zero_(); head.keep[-1].bias.fill_(-100)
                pred,_,take=refine(head.eval(),batch)
            torch.testing.assert_close(pred,anchor,rtol=0,atol=0); self.assertFalse(take.any())
            with tempfile.TemporaryDirectory() as d:
                from r24_model import atomic_torch,load_torch
                atomic_torch(Path(d)/'ck.pt',dict(model=head.state_dict(),optimizer=optimizer.state_dict()))
                ck=load_torch(Path(d)/'ck.pt'); head.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])

    def test_shuffle_is_exact_multiset_cross_scene(self):
        rows=[dict(category=c,band=1,scene=s) for c in (0,1) for s in range(4) for _ in range(2)]
        donor=strict_permutation(rows,26)
        self.assertEqual(sorted(donor),list(range(len(rows))))
        for i,j in enumerate(donor):
            self.assertNotEqual(rows[i]['scene'],rows[j]['scene'])
            self.assertEqual(rows[i]['category'],rows[j]['category'])

    def test_only_deim_coordinate_weight_changes(self):
        anchor=np.array([.2,.2,.7,.7])
        members=np.array([[0,2,2,0,.1,.1,.6,.6],[0,4,4,1,.25,.25,.75,.75]])
        np.testing.assert_array_equal(edge_fuse(anchor,members,[1],[np.ones(4)]),anchor)
        out=edge_fuse(anchor,members,[1],[np.ones(4)*2])
        expected=anchor+4*(members[1,4:]-anchor)/(6+4)
        np.testing.assert_allclose(out,expected)

    def test_online_jitter_reproducible_and_independent(self):
        target=np.array([.2,.2,.6,.6])
        a=jitter(target,np.random.default_rng(1),CFG['B'])
        np.testing.assert_array_equal(a,jitter(target,np.random.default_rng(1),CFG['B']))
        self.assertFalse(np.array_equal(a,jitter(target,np.random.default_rng(2),CFG['B'])))

    def test_cpu_score_does_not_check_cuda(self):
        from types import SimpleNamespace
        import r26_pipeline as P
        with patch.object(P,'score_case') as score, patch.object(P,'publish'), patch('torch.cuda.is_available',side_effect=AssertionError('CPU stage touched CUDA')):
            P.worker(SimpleNamespace(output='unused',stage='score',arch='A',mode='Distribution'),CFG)
            score.assert_called_once()

    def test_completed_training_and_inference_recover_without_model(self):
        from r26_boundary import train,infer
        with tempfile.TemporaryDirectory() as d:
            case=Path(d)/'B/cases/Image-aware'; save(case/'train.json',dict(exit_code=0)); save(case/'internal.json',dict(exit_code=0))
            with patch('r26_boundary.BoundaryHead',side_effect=AssertionError('completed stage repeated')):
                train(CFG,d,'Image-aware'); infer(CFG,d,'Image-aware')

    def test_score_failure_resume_keeps_completed_training(self):
        from types import SimpleNamespace
        import r26_pipeline as P
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cfg=copy.deepcopy(CFG); cfgpath=root/'input.json'; save(cfgpath,cfg)
            save(root/'config.json',cfg)
            save(root/'smoke.json',dict(exit_code=0,core={p:sha(p) for p in P.CORE},config_sha256=sha(root/'config.json')))
            save(root/'A/decision.json',dict(passed=False))
            save(root/'B/internal_gate.json',dict(passed=True))
            for mode in P.B_MODES:
                save(root/'B/cases'/mode/'train.json',dict(exit_code=0))
                save(root/'B/cases'/mode/'inference.json',dict(exit_code=0))
            args=SimpleNamespace(output=d,config=str(cfgpath),command='run',arch='B',mode=None)
            calls=[]
            def fake(root,source,cfg,stage,arch,mode):
                calls.append((stage,mode))
                if stage=='score':
                    raise RuntimeError('intentional scorer failure')
            with patch.object(P,'snapshot',return_value=root),patch.object(P,'launch',side_effect=fake):
                with self.assertRaisesRegex(RuntimeError,'intentional scorer failure'):
                    P.orchestrate(args,cfg)
            self.assertEqual(calls,[('score','Geometry')])
            calls.clear()
            def repaired(root,source,cfg,stage,arch,mode):
                calls.append((stage,mode))
                if stage=='score':
                    save(root/arch/'cases'/mode/'result.json',dict(arch=arch,mode=mode,delta_pp={}))
                elif stage=='finalize':
                    save(root/arch/'statistics.json',dict(passed=False))
            with patch.object(P,'snapshot',return_value=root),patch.object(P,'launch',side_effect=repaired):
                P.orchestrate(args,cfg)
            self.assertEqual(calls,[('score',m) for m in P.B_MODES]+[('finalize',None)])

    def test_sparse_visual_donor_retains_class_and_scene(self):
        from r26_data import visual_donors
        rows=[dict(stem='a',scene='a',category=11,target=[0,0,.04,.04]),
              dict(stem='b',scene='b',category=11,target=[0,0,.4,.4])]
        self.assertEqual(visual_donors(rows,dict(a=[1000,1000],b=[1000,1000]),26),[1,0])

    def test_impossible_background_remains_valid_identity_negative(self):
        from r26_boundary import OnlineRows
        from r9_cpu.util import iou_matrix
        row=dict(stem='full',category=6,target=[0,0,1,1])
        ds=object.__new__(OnlineRows); ds.partition='train'; ds.cfg=copy.deepcopy(CFG); ds.by_stem={'full':[row]}
        ds.cfg['B']['negative_fraction']=1.0
        found=False
        for seed in range(10):
            anchor,category,positive,fallback=ds.sample(row,np.random.default_rng(seed))
            self.assertFalse(positive); self.assertNotEqual(category,6)
            self.assertTrue(np.all(anchor[2:]>anchor[:2]))
            found=found or fallback
        self.assertTrue(found)

    def test_amp_overflow_skips_without_contaminating_weights(self):
        from r26_boundary import optimizer_step
        model=nn.Linear(1,1); optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        for p in model.parameters():p.grad=torch.full_like(p,float('inf'))
        before=[p.detach().clone() for p in model.parameters()]
        class Scaler:
            value=65536.
            def unscale_(self,opt):pass
            def get_scale(self):return self.value
            def is_enabled(self):return True
            def step(self,opt):pass  # GradScaler skips when unscale found inf.
            def update(self):self.value/=2
        self.assertTrue(optimizer_step(model,optimizer,Scaler()))
        for a,b in zip(before,model.parameters()):torch.testing.assert_close(a,b)
        with self.assertRaises(FloatingPointError):
            optimizer_step(model,optimizer,torch.cuda.amp.GradScaler(enabled=False))

    def test_final_epoch_checkpoint_publishes_without_retraining(self):
        from r26_boundary import train
        from r24_model import atomic_torch
        cfg=copy.deepcopy(CFG); cfg['B']['epochs']=1
        model=BoundaryHead(cfg,'Geometry')
        optimizer=torch.optim.AdamW([dict(params=[],lr=cfg['B']['backbone_lr']),
                                    dict(params=list(model.parameters()),lr=cfg['B']['lr'])],weight_decay=cfg['B']['weight_decay'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); case=root/'B/cases/Geometry'
            save(root/'data/manifest.json',dict(fixture=True))
            atomic_torch(case/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler={},
                         epoch=1,history=[dict(epoch=1,loss=1.)],config=cfg,mode='Geometry'))
            with patch('r26_boundary.OnlineRows') as rows, patch('r26_boundary.loader',side_effect=AssertionError('retrained completed epoch')):
                rows.return_value.donor_cross_band=0
                train(cfg,root,'Geometry',device='cpu')
            self.assertTrue((case/'train.json').exists()); self.assertTrue((case/'model.pt').exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
