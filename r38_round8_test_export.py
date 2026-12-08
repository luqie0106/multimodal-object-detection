"""One frozen native parent per Windows GPU process; durable per-image reuse."""
import argparse
import contextlib
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import version
import io
import os
from pathlib import Path
import sys
import tempfile
import time

from r38_round8_production_contracts import ROOT,OPS,FREEZE,IDENTITY,load,official,sha,read,checked,save,candidate_contract,validate_candidate


@contextlib.contextmanager
def build(parent):
    f,s=load();rec=s['checkpoints'][parent]
    import torch
    from PIL import Image
    from r32_route2_export import native_rows
    torch.set_num_threads(4)
    if parent=='C3':
        import r38_train as T
        p,spec=T.plan();T.B.runtime(p)
        ref=read(T.OUT/'endpoint/report.json');complete=read(T.RUN/'complete.json')
        checked(T.RUN/'final100-ema.pth',rec['sha256'])
        assert ref['checkpoint_sha256']==complete['ema_sha256']==rec['sha256']
        assert ref['complete_sha256']==sha(T.RUN/'complete.json') and ref['identity']==complete['identity']
        for n,h in ref['identity']['sources'].items():checked(ROOT/n,h)
        from engine.core import YAMLConfig
        from engine.data.transforms import Compose
        config=T.RUN/'effective_config.yml';cfg=YAMLConfig(str(config))
        assert cfg.yaml_cfg['eval_spatial_size']==[1024,1024]
        assert cfg.yaml_cfg['DINOv3STAs']['weights_path'] is None and not cfg.yaml_cfg['HGNetv2']['pretrained']
        cfg.tuning=cfg.resume=None
        ops=deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
        assert [v['type'] for v in ops]==['Resize','ConvertPILImage','Normalize'] and ops[0]['size']==[1024,1024]
        transform=Compose(ops);checkpoint=T.RUN/'final100-ema.pth'
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert ck['last_epoch']==99 and ck['ema']['updates']==8790 and ck['r38_identity']==ref['identity']
        provenance=dict(h600_report_sha256=sha(T.OUT/'endpoint/report.json'),config_sha256=sha(config),
            training_identity=ref['identity'],checkpoint_clock=ck['r38_counters'])
        # This reuses the exact official Compose; no H600 model forward is needed.
        def tensor(rgb,ir):
            x,_,_=transform(rgb,{},None)
            return x.as_subclass(torch.Tensor).unsqueeze(0)
        yield from loaded(parent,cfg,ck,tensor,provenance,ref['loaded_ema_sha256'])
    else:
        import r32_route2_export as E
        cfgpath=checked(ROOT/'research/round8/sources/effective_config.yml','c5d86d5b1180c5e402c3174f955860bd9a10f32a27aaf9b8fee40810cb6023fa')
        checkpoint=checked(OPS/'incoming'/('best.pth' if parent=='Best' else 'epoch100.pth'),rec['sha256'])
        for n in ('dfine_rgbir.py','deimv2_rgbir_model.py','train_deimv2_rgbir.py'):checked(E.FROZEN/n,E.FILES[n])
        archive=ROOT/'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip'
        patch=checked(OPS/'incoming/block.py','d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe')
        with tempfile.TemporaryDirectory(prefix='r38-r8-native-') as td:
            src=Path(td);E.extract_source('R7',archive,E.R7_ZIP,src)
            patched=E.server_patch('R7',src,patch,'engine/backbone/dinov3/layers/block.py',sha(patch))
            sys.path[:0]=[str(E.FROZEN),str(src)]
            import deimv2_rgbir_model
            from engine.core import YAMLConfig
            import torchvision
            if torchvision.__version__.split('+')[0]=='0.22.1':
                from r12_deim_transforms import install
                install()
            from engine.data.transforms import Compose
            cfg=YAMLConfig(str(cfgpath));cfg.tuning=cfg.resume=None
            assert cfg.yaml_cfg['model']=='DEIMRGBIR' and cfg.yaml_cfg['eval_spatial_size']==[1280,1280]
            assert cfg.yaml_cfg['DEIMRGBIR']==dict(backbone='DINOv3STAs',encoder='HybridEncoder',decoder='DEIMTransformer',ir_mode='fuse',max_shift_px=80,points=4)
            assert cfg.yaml_cfg['DINOv3STAs']['weights_path'] is None and not cfg.yaml_cfg['HGNetv2']['pretrained']
            ops=deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops'])
            assert ops==[dict(type='Resize',size=[1280,1280]),dict(type='ConvertPILImage',dtype='float32',scale=True),dict(type='StackIR')]
            transform=Compose(ops)
            ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert (ck.get('epoch')==79 if parent=='Best' else ck['last_epoch']==99 and ck['ema']['updates']==8800)
            torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
            provenance=dict(config_sha256=sha(cfgpath),archive_sha256=sha(archive),server_patch=patched,
                glue_sha256={n:E.FILES[n] for n in ('dfine_rgbir.py','deimv2_rgbir_model.py','train_deimv2_rgbir.py')},
                compatibility='Existing R7 Windows native path, same registry/glue; original 1280 config; no H600 GPU replay',
                checkpoint_clock={k:ck.get(k) for k in ('epoch','last_epoch')})
            def tensor(rgb,ir):
                x,_,_=transform(rgb,{'ir':ir},None)
                return x.as_subclass(torch.Tensor).unsqueeze(0)
            yield from loaded(parent,cfg,ck,tensor,provenance)


def loaded(parent,cfg,ck,tensor,provenance,expected_ema=None):
    import torch
    import torchvision
    from r32_route2_export import native_rows
    model=cfg.model.cpu().eval();ema=ck['ema']['module'];model.load_state_dict(ema,strict=True)
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        a=t.detach().contiguous().numpy().tobytes();b=ema[k].detach().cpu().contiguous().numpy().tobytes()
        assert a==b and (not t.is_floating_point() or t.dtype==torch.float32),k
        h.update(k.encode());h.update(a)
    if expected_ema:assert h.hexdigest()==expected_ema
    del ema,ck
    post=cfg.postprocessor
    assert cfg.yaml_cfg['num_classes']==post.num_classes==12 and post.num_top_queries==300
    assert post.use_focal_loss and not post.remap_mscoco_category and not post.deploy_mode
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    model=model.cuda();post=post.cuda()
    provenance.update(loaded_ema_sha256=h.hexdigest(),restored_tensors_exact=True,
        runtime={n:version(n) for n in ('torch','torchvision','numpy','Pillow','transformers')},
        cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    @torch.inference_mode()
    def predict(rgb,ir):
        w,h=rgb.size
        if ir is not None:assert ir.size==(w,h)
        x=tensor(rgb,ir)
        assert x.shape==((1,3,1024,1024) if parent=='C3' else (1,6,1280,1280)) and x.dtype==torch.float32
        assert torch.isfinite(x).all()
        raw=model(x.cuda())
        assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for k,v in raw.items() if k in ('pred_logits','pred_boxes'))
        # Original C3 orig_size is integer; original Round8 is floating-point.
        sizes=torch.tensor([[w,h]] if parent=='C3' else [[float(w),float(h)]],device='cuda')
        result=post(raw,sizes)[0]
        return native_rows(result['labels'].tolist(),result['boxes'].tolist(),result['scores'].tolist(),w,h)
    yield predict,provenance


def main(parent,authorized):
    assert os.name=='nt' and authorized
    f,s=load();identity,ids,stems=official();out=ROOT/f['test_assets'][parent]['path']
    if out.exists():
        validate_candidate(parent,out);print('Reused complete '+parent);return
    stage=out.with_name(out.name+'.partial');stage.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    from PIL import Image
    from r32_route2_export import fp,rows_ok
    bind=dict(parent=parent,freeze_sha256=FREEZE,checkpoint_sha256=s['checkpoints'][parent]['sha256'],
        test_identity_sha256=IDENTITY,exporter_sha256=sha(__file__),contract=candidate_contract(parent))
    if (stage/'binding.json').exists():assert read(stage/'binding.json')==bind
    else:save(stage/'binding.json',bind)
    (stage/'rows').mkdir(exist_ok=True)
    rows={};index={};computed=0;reused=0
    with build(parent) as (predict,provenance):
        if (stage/'provenance.json').exists():assert read(stage/'provenance.json')==provenance
        else:save(stage/'provenance.json',provenance)
        for name,stem in zip(ids,stems):
            item=stage/'rows'/(stem+'.json.gz')
            names=[name]+([] if parent=='C3' else ['infrared/'+Path(name).name])
            hashes=[identity['files'][n]['sha256'] for n in names]
            if item.exists():
                r=read(item);assert r['binding']==bind and r['input_sha256']==hashes and fp(r['rows'])==r['rows_sha256'];reused+=1
            else:
                payload=[checked(ROOT/'datasets/Test1000'/n,h).read_bytes() for n,h in zip(names,hashes)]
                with Image.open(io.BytesIO(payload[0])) as im:rgb=im.convert('RGB')
                ir=None
                if len(payload)>1:
                    with Image.open(io.BytesIO(payload[1])) as im:ir=im.convert('RGB')
                values=predict(rgb,ir);rows_ok(values)
                r=dict(binding=bind,input_sha256=hashes,rows=values,rows_sha256=fp(values));save(item,r);computed+=1
            rows[stem]=r['rows'];index[stem]=dict(input_sha256=hashes,rows_sha256=r['rows_sha256'],rows=len(r['rows']))
            if (computed+reused)%100==0:print(f'{parent}: {computed+reused}/1000',flush=True)
        import torch
        peak=torch.cuda.max_memory_reserved()/2**20
    save(stage/'candidates.json.gz',rows);save(stage/'index.json',index)
    save(stage/'report.json',dict(schema='mmd-r38-round8-test-native-v1',status='complete',split='Test1000',
        **bind,images=1000,image_stems=stems,checkpoint_epoch=s['checkpoints'][parent]['epoch'],
        candidate_sha256=sha(stage/'candidates.json.gz'),index_sha256=sha(stage/'index.json'),
        rows=sum(map(len,rows.values())),computed_images=computed,reused_images=reused,provenance=provenance,
        peak_reserved_mib=peak,seconds=time.monotonic()-start,completed_utc=datetime.now(timezone.utc).isoformat()))
    validate_candidate(parent,stage);stage.rename(out)
    print('Native export verified: '+parent,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--parent',choices=['C3','Best','Final'],required=True)
    ap.add_argument('--authorize-production',action='store_true');a=ap.parse_args();main(a.parent,a.authorize_production)
