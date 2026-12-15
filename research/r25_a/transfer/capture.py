"""Reuse R24-A Q-B's F_A Reader and masked decoder on the actual H strong-pool seats."""
from pathlib import Path
import os, sys, time
from PIL import Image
import numpy as np
import torch
from torchvision.transforms.v2 import functional as TF
from b1_transfer import (FA, FA_CHECKPOINT_SHA, OUT, ROOT, SEATS, ROWS, REQUESTS,
                         read, save, sha)
sys.path.insert(0,str(FA/'src'))
import quality as Q
from engine.edgecrafter.decoder import inverse_sigmoid

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gpu=torch.cuda.get_device_properties(0)
    cap=int(1.2*2**30)
    assert '5050' in gpu.name
    torch.cuda.set_per_process_memory_fraction(cap/gpu.total_memory)
    meta=read(OUT/'h_parents.json')
    bank_sha=sha(SEATS)
    assert bank_sha==meta['bank_sha'] and meta['B_lock']==read(OUT/'heads.json')['model_sha']
    assert sha(FA/'src/quality.py')=='e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68'
    assert read(FA/'fa/run_receipt.json')['attempts'][-1]['final_checkpoint_sha256']==FA_CHECKPOINT_SHA
    assert not REQUESTS.exists()
    with np.load(SEATS) as f:
        stems,images,dims,off,p,cls=[f[k] for k in ('stems','images','dims','offsets','p','cls')]
    assert len(stems)==600 and off[-1]==ROWS
    ds=Q.cfg().yaml_cfg['val_dataloader']['dataset']
    tf=ds['transforms']['ops']
    assert [x['type'] for x in tf]==['Resize','ConvertPILImage','Normalize']
    assert tuple(tf[0]['size'])==(1024,1024) and tf[1]['dtype']=='float32' and tf[1]['scale']
    # Q.loader('H') reads annotations. Resolve identical authorized image files without that loader.
    rgb=Path(ds['img_folder'])
    images=[rgb/Path(p).name for p in images]
    assert [p.stem for p in images]==list(stems) and all(p.is_file() for p in images)
    reader=Q.Reader(False)
    outer=reader.model.decoder
    dec=outer.decoder
    emb=outer.denoising_class_embed
    assert tuple(emb.weight.shape)==(13,256) and emb.padding_idx==12
    assert len(dec.layers)==4 and dec.eval_idx==3 and not dec.training and not hasattr(dec,'project')
    q=np.empty((ROWS,4),'f');hidden=np.empty((ROWS,256),'f')
    origin=float(os.environ['GPU_START_MONO'])
    budget=float(os.environ['GPU_BUDGET'])
    rec=dict(source=os.environ['SRC'],checkpoint=FA_CHECKPOINT_SHA,precision='FP32 (R24 Q-B)',
             bank_sha=bank_sha,head_sha=meta['B_lock'],gpu=gpu.name,first=[],max_reserved_limit=cap,
             budget_seconds=budget,torch=torch.__version__)
    start=time.monotonic()
    elapsed=lambda:time.monotonic()-origin
    for i,(file,dim) in enumerate(zip(images,dims)):
        with Image.open(file) as handle:
            image=handle.convert('RGB')
            assert image.size==tuple(dim),(file,image.size,dim)
            image=TF.resize(image,[1024,1024])
            image=TF.to_dtype(TF.pil_to_tensor(image),torch.float32,scale=True)
            image=TF.normalize(image,tf[2]['mean'],tf[2]['std']).unsqueeze(0)
        hook=[]
        token=dec.register_forward_pre_hook(lambda _,args:hook.append(args))
        pred=reader.model(image.cuda())
        token.remove()
        assert len(hook)==1 and tuple(hook[0][1].shape)==(1,300,256)
        assert pred['pred_boxes'].dtype==torch.float32
        args=list(hook.pop())
        a,b=off[i:i+2]
        m=b-a
        c=emb(torch.as_tensor(cls[a:b],device='cuda').long()).unsqueeze(0)
        ref=inverse_sigmoid(torch.as_tensor(p[a:b],device='cuda',dtype=torch.float32)).unsqueeze(0)
        def ask(n):
            feed=args.copy()
            feed[1]=torch.cat((c[:,:n],args[1]),1)
            feed[2]=torch.cat((ref[:,:n],args[2]),1)
            mask=torch.zeros((300+n,300+n),device='cuda',dtype=torch.bool)
            mask[:,:n]=True
            mask.fill_diagonal_(False)
            v=dec(*feed,attn_mask=mask,dn_meta=None)
            return v[0][-1,0],v[1][-1,0],reader.stash['hidden'][0]
        z,l,h=ask(m)
        assert z.shape==(m+300,4) and h.shape==(m+300,256)
        q[a:b]=z[:m].cpu().numpy(); hidden[a:b]=h[:m].cpu().numpy()
        assert np.isfinite(q[a:b]).all() and np.isfinite(hidden[a:b]).all()
        if i<8:
            vmax=lambda x,y:float((x-y).abs().max())
            diag=dict(stem=str(stems[i]),m=int(m),
                      suffix_box=vmax(z[m:],pred['pred_boxes'][0]),
                      suffix_prob=vmax(l[m:].sigmoid(),pred['pred_logits'][0].sigmoid()))
            if i<2:
                zb,lb,hb=ask(1)
                diag.update(single_box=vmax(zb[0],z[0]),single_probability=vmax(lb[0].sigmoid(),l[0].sigmoid()),
                            single_h=vmax(hb[0],h[0]))
            rec['first'].append(diag)
            print(diag,flush=True)
            assert max(diag.get(k,0) for k in ('suffix_box','suffix_prob','single_box','single_probability'))<=1e-5,diag
        if i==7:
            t=elapsed()
            save(OUT/'pilot.json',rec)
        if i==31:
            now=elapsed()
            forecast=now+(now-t)/24*(600-32)
            rec.update(first32_s=now,forecast_s=forecast,seconds_per_image_9_32=(now-t)/24)
            save(OUT/'pilot.json',rec)
            print('GPU lock forecast',forecast,'budget',budget,flush=True)
            assert forecast<=budget,forecast
        if (i+1)%100==0:print('captured',i+1,elapsed(),flush=True)
    torch.cuda.synchronize()
    rec.update(n=len(stems),requests=int(off[-1]),peak_reserved=torch.cuda.max_memory_reserved(),
               peak_allocated=torch.cuda.max_memory_allocated(),capture_seconds=time.monotonic()-start)
    assert rec['peak_reserved']<=cap
    np.savez(REQUESTS,stems=stems,offsets=off,q=q,hidden=hidden,parent_sha=bank_sha)
    rec.update(requests_sha=sha(REQUESTS),gpu_until_receipt_s=elapsed())
    save(OUT/'capture.json',rec)
    print('capture frozen',rec['requests_sha'],rec['gpu_until_receipt_s'],flush=True)

if __name__=='__main__':run()
