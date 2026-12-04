"""One resumable C4 native Test1000 pass after synthetic GPU admission."""
from importlib.metadata import version
import io
import os
import subprocess
import time
from research.r43_production.common import ROOT,OPS,INCOMING,frozen,official,read,save,sha,checked,validate_export
from research.r43_production.native_runtime import load_model,infer


def main():
    assert os.name=='nt'
    f,seal=frozen();start=time.monotonic()
    if (OPS/'cache/C4-Test1000').exists():validate_export();print('Reused complete C4 native cache');return
    source=OPS/'source/DEIM'
    for n,h in seal['source_files'].items():checked(source/n,h)
    config=checked(INCOMING/'train/effective_config.yml',seal['config_sha256'])
    import torch
    from PIL import Image
    from r32_route2_export import fp,rows_ok
    model,post,digest=load_model(source,config,ROOT/f['checkpoint']['path'],f['checkpoint'])
    props=torch.cuda.get_device_properties(0)
    assert '5050' in props.name
    free,total=torch.cuda.mem_get_info();assert free>2*1024**3
    torch.cuda.reset_peak_memory_stats()
    # One synthetic forward only; no duplicate H600/Test detector inference for admission.
    synthetic=Image.new('RGB',(800,600),(127,127,127))
    rows_ok(infer(model,post,synthetic));torch.cuda.synchronize()
    save(OPS/'gpu-admission.json',dict(device=props.name,total_mib=total/2**20,free_before_probe_mib=free/2**20,
        synthetic_forward=1,real_image_forwards=0,checkpoint_sha256=f['checkpoint']['sha256'],loaded_ema_sha256=digest,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,fp32=True,tf32=False,
        environment={n:version(n) for n in ('torch','torchvision','numpy','Pillow','PyYAML','faster-coco-eval')},exit_code=0))
    identity,ids,stems=official();out=OPS/'cache/C4-Test1000';stage=out.with_name(out.name+'.partial')
    stage.mkdir(parents=True,exist_ok=True);(stage/'rows').mkdir(exist_ok=True)
    binding=dict(recipe_sha256=seal['recipe_sha256'],checkpoint_sha256=f['checkpoint']['sha256'],contract=f['native_contract'],
                 identity_sha256=f['test_identity_sha256'],loaded_ema_sha256=digest)
    if (stage/'binding.json').exists():assert read(stage/'binding.json')==binding
    else:save(stage/'binding.json',binding)
    rows={};index={};computed=reused=0
    for name,stem in zip(ids,stems):
        path=stage/'rows'/(stem+'.json.gz');ih=identity['files'][name]['sha256']
        if path.exists():
            entry=read(path);assert entry['binding']==binding and entry['input_sha256']==ih and entry['rows_sha256']==fp(entry['rows']);reused+=1
        else:
            payload=checked(ROOT/'datasets/Test1000'/name,ih).read_bytes()
            with Image.open(io.BytesIO(payload)) as im:values=infer(model,post,im)
            rows_ok(values);entry=dict(binding=binding,input_sha256=ih,rows=values,rows_sha256=fp(values));save(path,entry);computed+=1
        rows[stem]=entry['rows'];index[stem]=dict(input_sha256=ih,rows_sha256=entry['rows_sha256'],rows=len(entry['rows']))
        if (computed+reused)%100==0:print(f'C4 native {computed+reused}/1000',flush=True)
    save(stage/'candidates.json.gz',rows);save(stage/'index.json',index)
    save(stage/'report.json',dict(status='complete',split='Test1000',images=1000,image_stems=stems,**binding,
        rows=sum(map(len,rows.values())),candidate_sha256=sha(stage/'candidates.json.gz'),index_sha256=sha(stage/'index.json'),
        computed_images=computed,reused_images=reused,checkpoint_epoch=100,state_key='ema.module',
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,seconds=time.monotonic()-start,exit_code=0))
    stage.rename(out);validate_export();print('C4 native Test1000 validated and published',flush=True)


if __name__=='__main__':main()
