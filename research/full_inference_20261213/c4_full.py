"""Portable exact C4 Full120 EMA loader and native RGB1024 inference."""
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
    assert ck['last_epoch']==119 and ck['ema']['updates']==record['ema_updates']
    assert ck['identity']['protocol']=='mmd-c4-train2000-full120-v1' and ck['identity']['training_images']==2000
    model=cfg.model.cpu().eval();ema=ck['ema']['module'];model.load_state_dict(ema,strict=True)
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        b=tensor.detach().contiguous().numpy().tobytes()
        assert b==ema[name].detach().cpu().contiguous().numpy().tobytes()
        assert not tensor.is_floating_point() or tensor.dtype==torch.float32
        h.update(name.encode());h.update(b)
    del ck,ema
    post=cfg.postprocessor
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss
    assert not post.remap_mscoco_category and not post.deploy_mode
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    return model.cuda(),post.cuda(),h.hexdigest()


if __name__ == '__main__':
    from PIL import Image
    from output import Export, BASE, TEST
    from research.r43_production.native_runtime import infer

    run = BASE / 'c4-rgb1024-full120-20261212a'
    ckpt, config = run / 'epoch120.pth', run / 'effective_config.yml'
    result = Export('C4Full', ckpt, '45e7e8e0128b87408b63d54049a6b5d258f9a0ba94fad3a1f2576630eb1a4deb', config)
    model, post, fingerprint = load_model(BASE / 'deploy-c4-624dd2e/source', config, ckpt, {'ema_updates': 14986})
    for stem, name in result.stems.items():
        image = TEST / name
        assert sha(image) == result.files[name]['sha256']
        with Image.open(image) as im:
            result.add(stem, *im.size, infer(model, post, im))
    result.finish(__file__, 119, 14986, fingerprint, 'FP32 no TF32', 'PIL RGB square 1024 unit range')
