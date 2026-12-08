"""Portable exact C4 Final100 EMA loader and native RGB1024 inference."""
import copy
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def load_model(source,config,checkpoint,record):
    import torch
    import torchvision
    sys.path.insert(0,str(Path(source).resolve()))
    from engine.core import YAMLConfig
    if torchvision.__version__.split('+')[0]=='0.22.1':
        import r12_deim_transforms
        r12_deim_transforms.install()
    else:assert torchvision.__version__.split('+')[0]=='0.16.2'
    assert sha(checkpoint)==record['sha256']
    d=json.loads(Path(config).read_text())
    # Preserve the effective dictionary exactly, avoiding YAML scientific-notation coercion.
    cfg=YAMLConfig(str(config));cfg.yaml_cfg=copy.deepcopy(d)
    for key in list(cfg.__dict__):
        if not key.startswith('_') and key in d:setattr(cfg,key,copy.deepcopy(d[key]))
    cfg.tuning=cfg.resume=None
    assert d['model']=='DEIM' and d['DEIM']==dict(backbone='HGNetv2',encoder='HybridEncoder',decoder='DFINETransformer')
    assert d['HGNetv2']['name']=='B5' and not d['HGNetv2']['pretrained']
    assert d['num_classes']==12 and d['eval_spatial_size']==[1024,1024]
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert ck['last_epoch']==99 and ck['ema']['updates']==record['ema_updates']
    model=cfg.model.cpu().eval();ema=ck['ema']['module'];model.load_state_dict(ema,strict=True)
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        b=tensor.detach().contiguous().numpy().tobytes()
        assert b==ema[name].detach().cpu().contiguous().numpy().tobytes()
        assert not tensor.is_floating_point() or tensor.dtype==torch.float32
        h.update(name.encode());h.update(b)
    assert h.hexdigest()==record['loaded_ema_sha256']
    del ck,ema
    post=cfg.postprocessor
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss
    assert not post.remap_mscoco_category and not post.deploy_mode
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    return model.cuda(),post.cuda(),h.hexdigest()


def native_rows(post,width,height):
    from math import isfinite
    assert width>0 and height>0 and len(post['boxes'])==len(post['labels'])==len(post['scores'])<=300
    rows=[]
    for box,label,score in zip(post['boxes'],post['labels'],post['scores']):
        assert int(label)==label
        label,score=int(label),float(score)
        assert label in range(12) and 0<=score<=1 and all(isfinite(float(x)) for x in box)
        x1,y1,x2,y2=[min(1.,max(0.,float(v)/d)) for v,d in zip(box,(width,height,width,height))]
        if x2>x1 and y2>y1:rows.append([label,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,score])
    return rows


def infer(model,post,image):
    import torch
    from torchvision.transforms import functional as F
    width,height=image.size
    tensor=F.to_tensor(F.resize(image.convert('RGB'),[1024,1024])).unsqueeze(0).cuda()
    assert tensor.shape==(1,3,1024,1024) and tensor.dtype==torch.float32 and torch.isfinite(tensor).all()
    with torch.inference_mode():
        raw=model(tensor)
        assert raw['pred_logits'].shape==(1,300,12) and raw['pred_boxes'].shape==(1,300,4)
        assert all(raw[k].dtype==torch.float32 and torch.isfinite(raw[k]).all() for k in ('pred_logits','pred_boxes'))
        pred=post(raw,torch.tensor([[width,height]],device='cuda'))[0]
    return native_rows({k:v.cpu().tolist() for k,v in pred.items()},width,height)


if __name__=='__main__':
    import argparse,gzip
    from PIL import Image
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--test-root',type=Path,required=True)
    p.add_argument('--identity',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    here=Path(__file__).resolve().parent;f=json.loads((here/'recipes.json').read_text())
    assert sha(a.identity)==f['test_identity_sha256'] and not a.output.exists()
    identity=json.loads(a.identity.read_text());model,post,_=load_model(here/'vendor/deim',here/'configs/C4.yml',a.checkpoint,f['checkpoint'])
    rows={}
    for name in identity['official_visible_ids']:
        path=a.test_root/name;assert sha(path)==identity['files'][name]['sha256']
        with Image.open(path) as im:rows[Path(name).stem]=infer(model,post,im)
    a.output.mkdir(parents=True)
    with gzip.open(a.output/'candidates.json.gz','wt') as z:json.dump(rows,z,allow_nan=False)
    (a.output/'report.json').write_text(json.dumps(dict(images=len(rows),checkpoint_sha256=f['checkpoint']['sha256'],contract=f['native_contract'],candidate_sha256=sha(a.output/'candidates.json.gz')),indent=2))
