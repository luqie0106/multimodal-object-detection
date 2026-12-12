"""Serial queue GPU stages. Native production adapters, alternate weights only."""
import argparse,copy,gc,gzip,json,os,sys,time
from pathlib import Path
import coefficients
root=Path.cwd()
run=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'runs/ops/frozen-inference-20261211/source'),str(root)]
import frozen_export as F
import torch
from PIL import Image
archive=root/'runs/archive/autodl-teammate'
ec=root/F.ECDET_RUN/'formal-final-20261209a'
paths={100:archive/'r39-runs/c4-rgb1024/epoch100.pth',120:archive/'c4-final120-77f7fd4/train/epoch120.pth',
       40:ec/'checkpoint0039.pth',50:ec/'final.pth',150:root/'runs/research/ecdet_long_20261211/formal150-20261211a/final.pth'}
def state(epoch,raw=False):
    ck=torch.load(paths[epoch],map_location='cpu',weights_only=False)
    assert ck['last_epoch']==epoch-1 and ck['ema']['updates']=={40:28000,50:35000,100:8786,120:10546,150:105000}[epoch]
    w=ck['model'] if raw else ck['ema']['module']
    del ck
    gc.collect()
    return w

def combine(late,early,beta):
    assert late.keys()==early.keys()
    for k,x in late.items():
        y=early[k]
        # Spatial and sampling constants belong to the endpoint, even if the
        # EMA updates accumulated harmless floating drift in finite entries.
        if k.endswith(('.anchors','.valid_mask','.num_points_scale')):continue
        if not x.is_floating_point() or torch.equal(x,y):continue
        if not torch.isfinite(x).all() or not torch.isfinite(y).all() or 'anchor' in k:
            raise ValueError('unexpected changing constant or nonfinite state: '+k)
        v=x.double().mul_(1+beta).add_(y.double(),alpha=-beta)
        if not torch.isfinite(v).all() or (k.endswith('running_var') and v.min()<0):raise ValueError(k)
        late[k]=v.to(x.dtype)
    return late

def calibrate(model,items,bs):
    from torchvision.transforms import functional as V
    bn=[m for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    assert bn and not model.training
    records=json.loads(Path('runs/data/mmd-r11-coco/train.json').read_text())['images']
    files=[root/'datasets/Train2000/visible'/x['file_name'] for x in records]
    assert len(files)==len(set(files))==1400 and not {p.stem for p in files}.intersection(s for s,*_ in items)
    for layer in bn:
        layer.reset_running_stats();layer.momentum=None;layer.train()
    def image(p):
        with Image.open(p) as im:return V.to_tensor(V.resize(im.convert('RGB'),[1024,1024]))
    with torch.no_grad():
        for i in range(0,len(files),bs):
            model(torch.stack([image(p) for p in files[i:i+bs]]).cuda())
    model.eval()
    return dict(layers=len(bn),batch=bs,images=len(files),stat='cumulative batch moments, not exact population variance')

def c4(w,items,bn,receipt):
    F.unused_import_shims()
    from research.r43_production.native_runtime import infer
    sys.path.insert(0,str(root/F.DEFAULTS['C4']['source']))
    from engine.core import YAMLConfig
    import torchvision
    if torchvision.__version__.split('+')[0]=='0.22.1':
        import r12_deim_transforms
        r12_deim_transforms.install()
    config=root/F.DEFAULTS['C4']['config']
    cfg=YAMLConfig(str(config));d=json.loads(config.read_text());cfg.yaml_cfg=copy.deepcopy(d)
    for key in list(cfg.__dict__):
        if not key.startswith('_') and key in d:setattr(cfg,key,copy.deepcopy(d[key]))
    cfg.tuning=cfg.resume=None
    model=cfg.model.cpu().eval()
    model.load_state_dict(w,strict=True)
    model.cuda();post=cfg.postprocessor.cuda()
    if bn:
        try:receipt['bn']=calibrate(model,items,4)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            receipt['bn']=calibrate(model,items,2)
    for stem,path,width,height in items:
        with Image.open(path) as im:
            assert im.size==(width,height)
            yield stem,infer(model,post,im)

def main(arm):
    os.fstat(int(os.environ['MMD_GPU_LOCK_FD']))
    start=time.monotonic()
    out=run/arm;out.mkdir(exist_ok=True)
    if (out/'export.json').exists():return
    torch.set_num_threads(2)
    if not arm.startswith(('ec','prodEC')):
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prod=arm.startswith('prod')
    if prod:
        frozen=json.loads((run/'freeze.json').read_text())
        assert arm in frozen['arms'] and F.sha(paths[150 if arm=='prodEC150' else 120])==frozen['checkpoint_sha256'][arm]
    items=F.images(root,'test1000' if prod else 'h600',root/'datasets/Test1000')
    isec=arm.startswith('ec') or arm=='prodEC150'
    epoch=150 if arm=='prodEC150' else 50 if isec else 100 if '100' in arm else 120
    beta=coefficients.get(arm)
    r=dict(arm=arm,epoch=epoch,checkpoint=str(paths[epoch]),beta=beta,split='Test1000' if prod else 'H600')
    w=state(epoch,arm.startswith('raw'))
    if beta is not None:
        early=40 if isec else 100
        w=combine(w,state(early),beta);r['earlier']=str(paths[early])
    print(r,flush=True)
    if isec:
        a=argparse.Namespace(out=out,**{k:root/v for k,v in F.DEFAULTS['ECDet'].items()})
        with torch.inference_mode():bank=dict(ecdet(a,torch,w)(items,False))
    else:bank=dict(c4(w,items,arm.endswith('BN'),r))
    torch.cuda.synchronize()
    if isec and not prod:
        from ecdet_adapter import nms_top100
        primary={k:nms_top100([x for x in v if x[5]>=.001],torch) for k,v in bank.items()}
        with gzip.open(out/'nms70.json.gz','wt') as f:json.dump(primary,f,allow_nan=False)
    assert set(bank)=={x[0] for x in items}
    with gzip.open(out/'candidates.json.gz','wt',compresslevel=2) as f:json.dump(bank,f,allow_nan=False)
    r.update(images=len(bank),seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20,sha=F.sha(out/'candidates.json.gz'))
    (out/'export.json').write_text(json.dumps(r,indent=1))
    print(r,flush=True)
def ecdet(a, torch, state):
    sums = dict(line.split()[::-1] for line in (a.scripts / 'SHA256SUMS').read_text().splitlines() if line.strip())
    if F.sha(a.scripts / 'ecdet_adapter.py') != sums['ecdet_adapter.py'] or F.sha(a.config) != F.ECDET_CONFIG_SHA256:
        raise RuntimeError('ECDet adapter or config differs from the deployed Final50 export')
    sys.path[:0] = [str(a.source), str(a.scripts)]
    from engine.core import YAMLConfig
    from ecdet_adapter import native_to_rows
    held = {}

    def loader(items, tag):
        # The production exporter's own val loader, pointed at a label-free image list.
        ann = a.out / f'images-{tag}.json'
        ann.write_text(json.dumps(dict(
            images=[dict(id=i + 1, file_name=p.name, width=w, height=h) for i, (_, p, w, h) in enumerate(items)],
            annotations=[], categories=[dict(id=i, name=n) for i, n in enumerate(F.CLASSES)])))
        cfg = YAMLConfig(str(a.config), device='cuda', output_dir=str(a.out), resume=None, tuning=None)
        if cfg.yaml_cfg.get('num_classes') != 12 or cfg.yaml_cfg.get('eval_spatial_size') != [1024, 1024]:
            raise RuntimeError('config must be the fixed RGB12 1024 model')
        ds = cfg.yaml_cfg['val_dataloader']
        ds['dataset']['img_folder'], ds['dataset']['ann_file'], ds['num_workers'] = str(items[0][1].parent), str(ann), 0
        cfg._val_dataloader = None
        if not held:
            model = cfg.model.to('cuda').eval()
            loaded = model.load_state_dict(state, strict=True)
            if loaded.missing_keys or loaded.unexpected_keys:
                raise RuntimeError('strict EMA load failed')
            post = cfg.postprocessor
            held.update(model=model, post=post.to('cuda') if hasattr(post, 'to') else post)
        result = cfg.val_dataloader
        if len(result.dataset) != len(items) or result.batch_size != 1:
            raise RuntimeError('ECDet loader does not match the image list')
        return result

    def run(items, flip):
        for samples, targets in loader(items, 'flip' if flip else 'parity'):
            stem, _, w, h = items[int(targets[0]['image_id'].item()) - 1]
            if tuple(samples.shape) != (1, 3, 1024, 1024) or [float(v) for v in targets[0]['orig_size'].tolist()] != [w, h]:
                raise RuntimeError(f'ECDet sample differs from the image list for {stem}')
            x = samples.to('cuda')
            if flip:
                x = x.flip(-1)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                out = held['model'](x)
            raw = {'pred_logits': out['pred_logits'].float(), 'pred_boxes': out['pred_boxes'].float()}
            F.raw_ok(raw, torch)
            r = held['post'](raw, torch.tensor([[w, h]], dtype=torch.float32, device='cuda'))[0]
            yield stem, native_to_rows(r, float(w), float(h))
    return run

if __name__=='__main__':main(sys.argv[1])
