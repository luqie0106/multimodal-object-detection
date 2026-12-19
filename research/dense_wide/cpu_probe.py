"""Use byte-exact deployed source on Mac CPU; no assets or full detector inference."""
import argparse, ast, importlib.util, json, os, sys, time, types
from pathlib import Path
from geometry import HW,GRIDS,COUNT,POSITION_SOURCE_SHA,exact,install_encoder,position,update_config

DEC_SHA='78e196166407f6cd5086913291d8c7533c420a6eae1252bf038ef6fa1b170eef'
UTIL_SHA='aaffe0ef73e9f335b77b6d5ccf3d5f06975b657551563de39dc9cfb797168929'
BOX_SHA='2a97ccb412b4a668a999e6ab31da8fa653d3e589535385267a3d11c9fc2f6580'
PRIOR_SHA='fb3b9607dfc874512d0c6cd396492838ae10bffc17513b876cbabb6a8501855e'

def loaded(name,p):
    s=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return m

def run(up,legacy):
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=time.monotonic()
    def package(n):
        p=types.ModuleType(n);p.__path__=[];sys.modules[n]=p;return p
    package('cp_engine'); package('cp_engine.edgecrafter')
    package('cp_engine.core').register=lambda:lambda c:c
    def unused(*a,**k):raise AssertionError('unexercised torchvision box_area called')
    # Mac has torch but no torchvision. A fail-on-call stand-in only satisfies
    # the unused box_area import. All real encoder computation uses actual torch.
    package('torchvision');package('torchvision.ops');package('torchvision.ops.boxes').box_area=unused
    u=up/'edgecrafter'
    loaded('cp_engine.edgecrafter.box_ops',exact(u/'box_ops.py',BOX_SHA))
    loaded('cp_engine.edgecrafter.utils',exact(u/'utils.py',UTIL_SHA))
    e=loaded('cp_engine.edgecrafter.hybrid_encoder',exact(u/'hybrid_encoder.py',POSITION_SOURCE_SHA)).HybridEncoder
    orig=e.build_2d_sincos_position_embedding
    a=orig(40,40);b=position(40,40)
    assert torch.equal(a,b)
    bad=orig(54,30)
    install_encoder(e,u/'hybrid_encoder.py')
    # Real native class/forward, lighter head only to spend no meaningful Mac time.
    e0=e(in_channels=[32]*3,hidden_dim=32,dim_feedforward=64,nhead=4,csp_type="csp2",fuse_op="sum",eval_spatial_size=list(HW))
    attached=[]
    def peek(_,args,kw):
        attached.append((args[0][0,:,0].detach().clone(),kw['pos_embed'].detach().clone()))
    e0.encoder[0].register_forward_pre_hook(peek,with_kwargs=True)
    grids=[torch.zeros((1,32,*s)) for s in GRIDS]
    y,x=GRIDS[-1];actual=torch.arange(y*x,dtype=torch.float32).reshape(y,x)
    grids[-1][0,0]=actual
    with torch.inference_mode():
        e0.train();yd=e0([v.clone() for v in grids])
        e0.eval();ys=e0([v.clone() for v in grids])
    assert [tuple(x.shape[-2:]) for x in yd]==[tuple(x.shape[-2:]) for x in ys]==list(GRIDS)
    assert len(attached)==2 and torch.equal(attached[0][1],attached[1][1])
    assert torch.equal(attached[0][1],e0.pos_embed2)
    coords=((0,53),(1,0),(29,53));p=[]
    for ident,(r,c) in zip((53,54,1619),coords,strict=True):
        assert attached[0][0][ident].item()==attached[1][0][ident].item()==actual[r,c].item()==ident
        dims=e0.hidden_dim//4
        exp=attached[0][1][0,ident,torch.tensor([0,dims,2*dims,3*dims])]
        g=torch.tensor([float(r),float(c)])
        torch.testing.assert_close(exp,torch.stack([g[0].sin(),g[0].cos(),g[1].sin(),g[1].cos()]))
        p.append(dict(flat=ident,expected_row_col=(r,c),sincos_first_channels=exp.tolist()))
    assert not torch.equal(bad,position(54,30,256))
    assert e0.pos_embed2.shape==(1,1620,32)
    # Reuse exact deployed native method body, without constructing a fake full decoder.
    tree=ast.parse(exact(u/'decoder.py',DEC_SHA).read_text())
    mt=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_generate_anchors')
    env={'torch':torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[mt],type_ignores=[])),'native_decoder.py','exec'),env)
    f=env['_generate_anchors'];owner=types.SimpleNamespace(eval_spatial_size=HW,feat_strides=[8,16,32],eps=.01)
    x,m=f(owner);xd,md=f(owner,GRIDS)
    assert tuple(x.shape)==(1,COUNT,4) and tuple(m.shape)==(1,COUNT,1)
    assert torch.equal(x,xd) and torch.equal(m,md)
    idx=120*216+60*108+10*54+11
    torch.testing.assert_close(x[0,idx,:2].sigmoid(),torch.tensor([11.5/54,10.5/30]),rtol=1e-6,atol=1e-6)
    old=loaded('cp_fixed_formal_contract',exact(legacy/'contract.py',PRIOR_SHA))
    dl=dict(dataset={'transforms':{'ops':[{'type':'Mosaic'},{'type':'Resize','size':[1024,1024]},
                                                      {'type':'SanitizeBoundingBoxes'}]}},collate_fn={})
    c=update_config(dict(eval_spatial_size=[1024,1024],train_dataloader=dl,val_dataloader=dl),old.config_pair)
    assert all(next(z for z in c[k]['dataset']['transforms']['ops'] if z['type']=='Resize')['size']==HW
               for k in ('train_dataloader','val_dataloader'))
    return dict(outcome='TRUE_DEPLOYED_ENCODER_RECT_CPU_CONTRACT_PASS',original_native_class=True,
                full_encoder_training_dynamic_forward=True,full_encoder_eval_cached_forward=True,
                feature_fixture_only=True,test_dim=32,reference_position_dim=256,square_40_exact=True,
                true_decoder_anchor_method_grids=GRIDS,true_decoder_anchor_count=COUNT,
                probes=p,wall_s=time.monotonic()-t,cuda_initialized=torch.cuda.is_initialized(),
                full_detector_weights_or_images_read=False,actual_optimizer_or_gpu_work=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--upstream',type=Path,required=True);p.add_argument('--legacy',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.upstream,a.legacy),indent=2))
