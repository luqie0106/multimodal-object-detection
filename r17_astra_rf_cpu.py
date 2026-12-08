"""Actual Windows RF module/data/optimizer inspection, without any model forward."""
from pathlib import Path
import argparse
import hashlib
import json
import time


def main():
    from r17_astra_cpu import constrain, memory_snapshot
    before=constrain()
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    from r17_astra_deim import ROOT, read, write, digest
    import r12_rfdetr as legacy
    from rfdetr.config import RFDETRMediumConfig, TrainConfig
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule
    from rfdetr.training.param_groups import get_param_dict
    from rfdetr._namespace import _namespace_from_configs
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    p=read(ROOT/'mmd_r17_astra_rf_conservative.json')
    legacy.environment(); data_manifest=legacy.verify_data()
    weights=ROOT/p['initialization']['path']
    if hashlib.md5(weights.read_bytes()).hexdigest()!=p['initialization']['md5']:
        raise ValueError('Existing RF initialization hash mismatch')
    mc=RFDETRMediumConfig(num_classes=12,resolution=1024,gradient_checkpointing=True,
        pretrain_weights=str(weights),device='cpu')
    tc=TrainConfig(**{**p['train'],'num_workers':0,'amp_dtype':None},epochs=p['epochs'],
        dataset_dir=str(legacy.DATA),output_dir=str(args.output),batch_size=2,grad_accum_steps=8)
    module=RFDETRModelModule(mc,tc)
    assert module.model.class_embed.out_features==13
    groups=get_param_dict(_namespace_from_configs(mc,tc),module.model)
    named={id(v):k for k,v in module.model.named_parameters()}
    def members(g):
        return [g['params']] if isinstance(g['params'],torch.Tensor) else list(g['params'])
    records=[{'lr':g.get('lr',tc.lr),'weight_decay':g.get('weight_decay',tc.weight_decay),
              'parameters':sum(x.numel() for x in members(g)),
              'sample_names':[named[id(x)] for x in members(g)][:3]} for g in groups]
    seen=[id(x) for g in groups for x in members(g)]
    assert len(seen)==len(set(seen))==sum(x.requires_grad for x in module.model.parameters())
    data=RFDETRDataModule(mc,tc); data.setup('fit')
    assert len(data._dataset_train)==1400
    batch=next(iter(data.val_dataloader()))
    images,targets=batch
    # Public native contract: nested tensor at 768x1344, not declared square1024.
    shape=list(images.tensors.shape)
    assert shape==[1,3,768,1344]
    assert not torch.cuda.is_initialized()
    write(args.output/'cpu_admission.json',{'passed':True,'cuda_smoke':'not_run','model_forward':'not_run',
        'class_slots':module.model.class_embed.out_features,'parameters':sum(x.numel() for x in module.model.parameters()),
        'parameter_groups':records,'native_val_shape':shape,
        'training_images':1400,'validation_images':600,'seconds':time.perf_counter()-start,
        'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
        'before':before,'after':memory_snapshot(minimum_free_gib=3),'cuda_initialized':torch.cuda.is_initialized(),
        'source_sha256':digest(__file__),'config_sha256':digest(ROOT/'mmd_r17_astra_rf_conservative.json')})
    print('CPU RF module/data inspection passed; CUDA and detector forward not run')


if __name__=='__main__':
    main()
