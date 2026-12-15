"""R24-A Q-B: request coordinates and last hidden state, no fitting. TX only."""
import sys,os,time,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
R=Path.cwd()/'runs/research'
FA=R/'c3r-20261214a'
sys.path.insert(0,str(FA/'src'))
import quality as q
from quality import torch
from engine.edgecrafter.decoder import inverse_sigmoid

W='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'

def compare_native(reader,image,meta,old):
    # Exact historical forward is BF16 -> FP32 post; do not join against another precision.
    z=reader.read(image,meta,[],flip=False)[2]
    ref=np.asarray(old)
    v=z['rows']
    assert ref.shape==v.shape and np.array_equal(v[:,0],ref[:,0])
    err=abs(v-ref).max()
    assert err<=1e-5,(meta,err)
    return dict(old_rows=len(v),old_max=float(err))

def check_fp32(reader,pred,meta,old):
    _,w,h=meta
    scale=torch.tensor([[w,h]],device='cuda',dtype=torch.float32)
    pp=reader.post(pred,scale)[0]
    rows=np.array(q.native_to_rows(pp,w,h))
    val,idx=pred['pred_logits'].sigmoid().flatten(1).topk(300)
    assert torch.equal(pp['labels'],idx[0]%12) and torch.equal(pp['scores'],val[0])
    xy=pred['pred_boxes'][0,idx[0]//12].double().cpu().numpy()
    corners=np.clip(np.c_[xy[:,:2]-xy[:,2:]/2,xy[:,:2]+xy[:,2:]/2],0,1)
    keep=(corners[:,2:]>corners[:,:2]).all(1)
    assert np.array_equal(rows[:,0],(idx[0]%12).cpu().numpy()[keep])
    inv=np.c_[rows[:,1:3]-rows[:,3:5]/2,rows[:,1:3]+rows[:,3:5]/2]
    pix=float((abs(inv-corners[keep])*[w,h,w,h]).max())
    assert pix<=.01,pix
    # Per-rank disagreement documents precision drift; not an identity mapping.
    k=min(len(rows),len(old))
    return dict(fp32_valid=len(rows),fp32_max_roundtrip_px=pix,
                precision_rank_label_disagreement=int((rows[:k,0]!=np.array(old)[:k,0]).sum()),
                common_ranks=k)

def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

@torch.no_grad()
def run():
    assert sys.argv[1:]==['capture'] and __debug__
    assert q._sha256(FA/'src/quality.py')=='e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68'
    assert json.loads((FA/'fa/run_receipt.json').read_text())['attempts'][-1]['final_checkpoint_sha256']==W
    bank=np.load(HERE/'parents.npz')
    stems=bank['stems'].tolist()
    ids={s:i for i,s in enumerate(stems)}
    assert len(ids)==700 and len(stems)==700
    boxes=bank['boxes'].reshape(700,100,4)
    cls=bank['cls'].reshape(700,100)
    dims=bank['dims']
    old=json.loads((R/'r19-lf-e0-20261215a/inputs/B.json').read_bytes())['rows']
    admit=dict(source=os.environ['R24_SOURCE'],checkpoint=W,request='FP32',historical='BF16 autocast, FP32 post',first=[])
    raw=np.empty((700,100,4),'f')
    hidden=np.empty((700,100,256),'f')
    seen=set()
    torch.set_num_threads(1)
    fd,lock=q.acquire_gpu_lock()
    start=time.monotonic()
    admit.update(lock=str(lock))
    assert '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    reader=q.Reader(False)
    outer=reader.model.decoder
    dec=outer.decoder
    emb=outer.denoising_class_embed
    assert emb.weight.shape==(13,256) and emb.padding_idx==12
    assert len(dec.layers)==4 and dec.eval_idx==3 and not dec.training and not hasattr(dec,'project')
    admit.update(embedding=list(emb.weight.shape),padding=emb.padding_idx,layers=len(dec.layers),
                 gpu=torch.cuda.get_device_name(0),parent_sha=q._sha256(HERE/'parents.npz'))
    def elapsed():return time.monotonic()-start
    for n,(image,meta,_) in enumerate(q.loader('B')):
        s,w,h=meta
        i=ids[s]
        assert s not in seen and (w,h)==tuple(dims[i]) and tuple(image.shape)==(1,3,1024,1024)
        seen.add(s)
        if n<8:diag=compare_native(reader,image,meta,old[s])
        hook=[]
        token=dec.register_forward_pre_hook(lambda m,args:hook.append(args))
        pred=reader.model(image.cuda())
        token.remove()
        assert len(hook)==1 and hook[0][1].shape==(1,300,256)
        assert pred['pred_boxes'].dtype==torch.float32 and image.dtype==torch.float32
        args=list(hook.pop())
        content=emb(torch.as_tensor(cls[i],device='cuda').long()).unsqueeze(0)
        refs=inverse_sigmoid(torch.as_tensor(boxes[i],device='cuda',dtype=torch.float32)).unsqueeze(0)
        def ask(m):
            # Original decoder, original encoder memory and native 300 queries.
            a=args.copy()
            a[1]=torch.cat((content[:,:m],args[1]),1)
            a[2]=torch.cat((refs[:,:m],args[2]),1)
            mask=torch.zeros((300+m,300+m),device='cuda',dtype=torch.bool)
            mask[:,:m]=True
            mask.fill_diagonal_(False)
            v=dec(*a,attn_mask=mask,dn_meta=None)
            return v[0][-1,0],v[1][-1,0],reader.stash['hidden'][0]
        z,logits,hid=ask(100)
        assert z.shape==(400,4) and hid.shape==(400,256)
        assert all(torch.isfinite(x).all() for x in [z,logits,hid,pred['pred_boxes'],pred['pred_logits']])
        raw[i]=z[:100].cpu().numpy()
        hidden[i]=hid[:100].cpu().numpy()
        if n<8:
            diag.update(stem=s,**check_fp32(reader,pred,meta,old[s]))
            maxabs=lambda x,y:float((x-y).abs().max())
            diag.update(suffix_box=maxabs(z[100:],pred['pred_boxes'][0]),
                        suffix_prob=maxabs(logits[100:].sigmoid(),pred['pred_logits'][0].sigmoid()))
            if n<2:
                zb,lb,hb=ask(1)
                diag.update(single_box=maxabs(zb[0],z[0]),single_probability=maxabs(lb[0].sigmoid(),logits[0].sigmoid()),
                            single_h=maxabs(hb[0],hid[0]))
            admit['first'].append(diag)
            print(diag)
            assert max(diag.get(k,0) for k in ['suffix_box','suffix_prob','single_box','single_probability'])<=1e-5,diag
        if n==7:
            save('pilot.json',admit)
            t=elapsed()
        if n==31:
            now=elapsed()
            forecast=now+(now-t)/24*(700-32)
            admit.update(first32_s=now,seconds_per_image_9_32=(now-t)/24,forecast_s=forecast)
            save('pilot.json',admit)
            print('forecast',forecast)
            assert forecast<=float(os.environ['GPU_BUDGET']),forecast
        if (n+1)%100==0:print(n+1,elapsed())
    assert seen==set(ids)
    torch.cuda.synchronize()
    admit.update(peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
                 n=len(seen),requests=70000,elapsed_before_write=elapsed())
    assert admit['peak_reserved']<=3*2**30
    np.savez(HERE/'requests.npz',stems=stems,raw_cxcywh=raw,hidden=hidden)
    admit.update(gpu_lock_seconds=elapsed())
    save('capture.json',admit)
    print('completed',elapsed())

if __name__=='__main__':run()
