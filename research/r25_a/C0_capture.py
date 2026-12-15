"""C0 unlabeled capture. One native P-Q2 BF16 forward + one masked replay per H600 image."""
import gzip, hashlib, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.transforms import functional as TF

ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
BASE=ROOT/'runs/research/ecdet_x_migration_20261209'
PQ=ROOT/'runs/research/ecdet-pq2-20261214a/capture'
REF=ROOT/'runs/ops/ecdet-closeout-fusion-20261210/results/V38-dual44-control-ECDet2/predictions.json.gz'
W='3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b'
REF_SHA='fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1'
RAW_SHA='ce201580dae3ba6c176811f4306c4f6ba2fb4e6d74d5b40ba21dcc9121e19dc0'
sys.path[:0]=[str(BASE/'source-guarded-04/ecdetseg'),str(BASE/'formal-scripts-07')]
from engine.core import YAMLConfig
from ecdet_adapter import native_to_rows
from export_final_h600 import _sha256
from r9_cpu.util import iou_matrix

def save(name,doc):
    p=OUT/name
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n')
    temp.replace(p)

def corners(x):
    return np.clip(np.c_[x[:,:2]-x[:,2:]/2,x[:,:2]+x[:,2:]/2],0,1)

def select(ids,z,p,f):
    # All inputs in rectified xyxy. Tie order is grid ID, even when priorities become zero.
    rank=np.lexsort((ids,-p))
    n=len(ids)
    def greed(prior):
        out=[]
        for _ in range(min(n,32)):
            a=np.lexsort((ids,-p*(1-prior)))[0]
            out.append(a)
            prior=np.maximum(prior,iou_matrix(z,z[a:a+1])[:,0])
            prior[out]=np.inf
        return np.asarray(out,dtype=int)
    return {'N':rank[:32],'D32':greed(np.zeros(n)),
            'C32':greed(iou_matrix(z,f).max(1,initial=0.))}

def t_branches(logits,boxes,flat):
    probs=logits.sigmoid().cpu().numpy()
    top=np.zeros(probs.shape,dtype=bool);top.reshape(-1)[flat]=True
    q=np.flatnonzero(~top.any(1))
    x=q*12+np.argmax(probs[q],axis=1)
    y=np.flatnonzero((top.any(1)[:,None]&~top).reshape(-1))
    def arr(ii):
        v=probs.reshape(-1)[ii]
        idx=ii[np.lexsort((ii,-v))[:32]]
        return np.c_[idx%12,boxes[idx//12],probs.reshape(-1)[idx],idx].tolist()
    return {'Tq':arr(x),'Tc':arr(y)},[len(set(flat//12)),len(x),len(y)]

def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    ckpt=BASE/'formal-final-20261209a/final.pth'
    path_cfg=BASE/'config-overlay-03/ecdet/ecdet_x_tx_1024_mmd_formal.yml'
    native_path=PQ/'final_ema_h600_raw_top300.json'
    for path,sha in ((ckpt,W),(native_path,RAW_SHA),(REF,REF_SHA)):
        actual=_sha256(path)
        assert actual==sha,(path.name,actual,sha)
    historical=json.loads(native_path.read_bytes())
    with gzip.open(REF,'rt') as h:
        ref=json.load(h)
    images=[Path(p) for _,p in sorted(historical['images'].items(),key=lambda pair:int(pair[0]))]
    assert len(images)==600 and len({s.stem for s in images})==600
    assert {s.stem for s in images}==set(ref)==set(historical['rows'])
    assert all(len(p.parts)==1 for p in images)
    cfg=YAMLConfig(str(path_cfg),device='cuda',output_dir=str(OUT),resume=None,tuning=None)
    ds=cfg.yaml_cfg['val_dataloader']['dataset']
    tf=ds['transforms']['ops']
    assert [i['type'] for i in tf]==['Resize','ConvertPILImage','Normalize'] and tuple(tf[0]["size"])==(1024,1024)
    assert tf[1]['dtype']=='float32' and tf[1]['scale']
    rgb=Path(ds['img_folder'])
    model=cfg.model
    weights=torch.load(ckpt,map_location='cpu',weights_only=False)
    assert weights['last_epoch']==49 and weights['ema']['updates']==35000
    model.load_state_dict(weights['ema']['module'],strict=True)
    del weights
    model=model.cuda().eval()
    outer=model.decoder
    dec=outer.decoder
    post=cfg.postprocessor.cuda()
    assert not model.training and not dec.training and dec.eval_idx==3 and len(dec.layers)==4
    assert outer.query_select_method=='default' and not outer.learn_query_content
    assert post.num_classes==12 and post.num_top_queries==300 and post.use_focal_loss and not post.remap_mscoco_category
    ctx={}
    select0=outer._select_topk
    def read_selection(memory,logits,anchors,n):
        result=select0(memory,logits,anchors,n)
        ctx.update(enc_mem=memory,enc_logits=logits,anchor=anchors,native_mem=result[0])
        return result
    outer._select_topk=read_selection
    def read_dec(_,args,kwargs):
        ctx.update(dec=args,kwargs=kwargs)
    handle=dec.register_forward_pre_hook(read_dec,with_kwargs=True)
    admit=dict(source=os.environ['SRC'],checkpoint_sha=W,native_sha=RAW_SHA,ref_sha=REF_SHA,
               cfg_sha=_sha256(path_cfg),decoder_sha=_sha256(BASE/'source-guarded-04/ecdetseg/engine/edgecrafter/decoder.py'),
               cfg=str(path_cfg),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
               torchvision=torchvision.__version__,first=[],precision='BF16 autocast, FP32 post',
               grid=[],cohort='H600 from historical unlabelled raw export',decoder_eval_idx=3,ema_updates=35000)
    budgets=float(os.environ['GPU_BUDGET'])
    started=time.monotonic()
    service_started=float(os.environ['GPU_START_MONO'])
    dst=OUT/f'unlabelled-{os.environ["ATTEMPT"]}.jsonl'
    overlap=Counter()
    with torch.inference_mode(),dst.open('w',buffering=1) as f:
        for i,path in enumerate(images):
            stem=path.stem
            with Image.open(rgb/path) as raw:
                im=raw.convert('RGB'); w,h=im.size
                x=TF.resize(im,[1024,1024])
                x=TF.normalize(TF.pil_to_tensor(x).float()/255.,tf[2]['mean'],tf[2]['std']).unsqueeze(0).cuda()
            ctx.clear()
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                pred=model(x)
                args=list(ctx['dec'])
                assert args[1].shape==(1,300,256) and ctx['kwargs'].get('attn_mask') is None and ctx['kwargs'].get('dn_meta') is None
                mem=ctx['enc_mem']
                maxlog=ctx['enc_logits'][0].max(-1).values
                qids=maxlog.topk(300).indices
                assert torch.equal(mem[:,qids],args[1]) and torch.equal(ctx['native_mem'],args[1])
                available=outer.valid_mask[0,:,0].clone()
                available[qids]=False
                ix=torch.where(available)[0]
                probabilities=maxlog[ix].float().sigmoid().cpu().numpy()
                ix=ix.cpu().numpy()
                order=np.lexsort((ix,-probabilities))[:512]
                sel=ix[order]
                ps=probabilities[order]
                refs=outer.enc_bbox_head(mem[:,sel])+ctx['anchor'][:,sel]
                assert torch.isfinite(refs).all()
                z=corners(refs[0].float().sigmoid().cpu().numpy())
                good=(z[:,2:]>z[:,:2]).all(1)
                refrow=np.asarray(ref[stem],dtype=float)
                fxy=corners(refrow[:,1:5])
                choices={k:np.flatnonzero(good)[v] for k,v in select(sel[good],z[good],ps[good],fxy).items()}
                union=np.unique(np.concatenate(list(choices.values())))
                n=len(union)
                assert 0<n<=96
                def decode(sub):
                    a=args.copy(); m=len(sub)
                    a[1]=torch.cat((mem[:,sel[sub]],args[1]),1)
                    a[2]=torch.cat((refs[:,sub],args[2]),1)
                    mask=torch.zeros((300+m,300+m),device='cuda',dtype=torch.bool)
                    mask[:,:m]=True
                    mask.fill_diagonal_(False)
                    o=dec(*a,attn_mask=mask,dn_meta=None)
                    return o[0][-1,0].float(),o[1][-1,0].float()
                box,scores=decode(union)
                one=decode(union[:1]) if i<8 else None
            pb=pred['pred_boxes'].float()
            pl=pred['pred_logits'].float()
            assert pred.get('pred_masks') is None
            if not all(torch.isfinite(v).all() for v in (pb,pl,box,scores)):
                raise FloatingPointError(f'non-finite output at image index {i}')
            v,flat=pl[0].sigmoid().flatten().topk(300)
            size=pl.new_tensor([[w,h]])
            result=post({'pred_boxes':pb,'pred_logits':pl},size)[0]
            rowpx=torchvision.ops.box_convert(pb[0],'cxcywh','xyxy')[flat//12]*size[0].repeat(2)
            assert torch.equal(result['labels'],flat%12) and torch.equal(result['scores'],v) and torch.equal(result['boxes'],rowpx)
            native=native_to_rows(result,w,h)
            flat=flat.cpu().numpy()
            ta,tc=t_branches(pl[0],pb[0].cpu().numpy(),flat)
            score,cat=scores[:n].sigmoid().max(-1)
            decoded=np.c_[cat.cpu().numpy(),box[:n].cpu().numpy(),score.cpu().numpy(),sel[union]]
            space={k:decoded[np.searchsorted(union,a)].tolist() for k,a in choices.items()}
            if i<8:
                old=np.asarray(historical['rows'][stem])
                delta=abs(np.asarray(native)-old)
                assert delta.max(initial=0)<=1e-6
                with np.load(PQ/'features'/f'{stem}.npz') as q:
                    assert np.array_equal(flat,q['flat_id'])
                dsx=(box[n:]-pb[0]).abs().cpu().numpy()
                dsp=(scores[n:].sigmoid()-pl[0].sigmoid()).abs().cpu().numpy()
                dx=float((box[0]-one[0][0]).abs().max()); dp=float((scores[0].sigmoid()-one[1][0].sigmoid()).abs().max())
                rec=dict(index=i,old_max=float(delta.max(initial=0)),suffix_box_p99=float(np.quantile(dsx,.99)),
                   suffix_score_p99=float(np.quantile(dsp,.99)),suffix_box_max=float(dsx.max()),
                   suffix_score_max=float(dsp.max()),single_box_max=dx,single_score_max=dp,
                   suffix_argmax_change=int((scores[n:].argmax(-1)!=pl[0].argmax(-1)).sum()))
                admit['first'].append(rec);save('pilot.json',admit)
                # P-Q2 raw identity must be exact in index. The extra BF16 decoder uses
                # a different GEMM shape: allow normal rounding, not a semantic change.
                assert rec['suffix_box_p99']<=.008 and rec['suffix_score_p99']<=.02 and dx<=.01 and dp<=.03,rec
            for k in ('N','D32','C32'):
                for l in ('N','D32','C32'):
                    if l>k: overlap[k+'_'+l]+=len(np.intersect1d(choices[k],choices[l]))
            line=dict(stem=stem,wh=[w,h],grid=int(len(maxlog)),valid_grid=int(outer.valid_mask.sum()),
                native=native,native_flat=flat.tolist(),native_grid=qids.cpu().tolist(),
                availability=tc,arms=ta|space,
                seeds={k:np.c_[sel[a],ps[a],z[a]].tolist() for k,a in choices.items()},union_n=n)
            f.write(json.dumps(line,allow_nan=False,separators=(',',':'))+'\n')
            if i==7: first8=time.monotonic()
            if i==31:
                now=time.monotonic(); forecast=now-service_started+(now-first8)/24*(600-32)
                admit.update(first32_seconds=now-service_started,seconds_per_image_9_32=(now-first8)/24,forecast_lock_s=forecast)
                save('pilot.json',admit)
                print('forecast',forecast,'budget',budgets,flush=True)
                if forecast>=budgets-3: raise TimeoutError('C0 projected GPU lock time exceeds bound')
            if (i+1)%100==0:print('captured',i+1,time.monotonic()-started,flush=True)
    handle.remove()
    torch.cuda.synchronize()
    admit.update(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        n=len(images),arms=list(line['arms']),grid=line['grid'],valid_grid=line['valid_grid'],
        queries_overlap=overlap,cache=dst.name,cache_sha=_sha256(dst),capture_inference_seconds=time.monotonic()-started)
    assert admit['peak_reserved']<=3*2**30
    save('capture.json',admit)
    print('capture complete',admit['n'],admit['capture_inference_seconds'],flush=True)

if __name__=='__main__':run()
