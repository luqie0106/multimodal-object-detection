"""CPU check only: real Mosaic contact sheet, stage cutovers, stem registration and optimizer."""
from pathlib import Path
import json, random, sys, torch
from torchvision.utils import save_image
from engine.core import YAMLConfig
from irx_data import configure, ir_stem, IMAGENET_MEAN, IMAGENET_STD
from pretrained_init import load_pretrained_backbone_and_detector, audit_optimizer_groups
from admission_core import data_contract

def main():
    out = Path(sys.argv[1])
    hist = Path("runs/research/ecdet_x_migration_20261209").resolve()
    cfg = configure(YAMLConfig(str(hist/"config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml"),device="cpu",output_dir=str(out)))
    data_contract(cfg,hist/"source-guarded-04/ecdetseg")
    random.seed(46)
    torch.manual_seed(46)
    train, valid = cfg.train_dataloader.dataset, cfg.val_dataloader.dataset
    assert not (set(train.previous_ir)&set(valid.previous_ir))
    assert len(train)==1400 and len(valid)==600 and len(cfg.train_dataloader)==700
    mean, std = [torch.tensor(z)[:,None,None] for z in (IMAGENET_MEAN,IMAGENET_STD)]
    pairs=[]
    for idx in (19,111,232,327,692,1148):
        train.set_epoch(0)
        x, target = train[idx]
        assert x.shape==(6,1024,1024) and target["image_id"].numel()==4
        if idx in (692,1148):
            pairs.extend([(v*std+mean)[:,::2,::2].clamp(0,1) for v in x.chunk(2)])
    save_image(torch.stack(pairs),out/"mosaic-check.png",nrow=2)
    for e in (24,48):
        train.set_epoch(e)
        x, target=train[113]
        assert x.shape==(6,1024,1024) and target["image_id"].numel()==1
    x,_=valid[0];valid.permute_ir=True;y,_=valid[0]
    assert torch.equal(x[:3],y[:3]) and not torch.equal(x[3:],y[3:])
    model=cfg.model
    init=load_pretrained_backbone_and_detector(model,hist/"ecdet_x_o3652coco.pth")
    stem=ir_stem.install(model)
    ema=cfg.ema
    audit=audit_optimizer_groups(model,cfg.optimizer)
    assert not torch.count_nonzero(stem.ir_conv.weight)
    assert any('ir_conv.weight' in k for k in ema.module.state_dict())
    result=dict(train=len(train),val=len(valid),views=['e0_mosaic','e24','e48','val','shuffle'],groups=[(g['lr'],g['parameter_tensors']) for g in audit['groups']],ir_shape=list(stem.ir_conv.weight.shape),device=str(stem.ir_conv.weight.device),pretrain=init.get('checkpoint_sha256'))
    print(result)
    (out/'cpu.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
