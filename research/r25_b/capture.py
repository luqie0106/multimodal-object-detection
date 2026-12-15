"""MH-1: capture all native FP32 FDR queries, from the B700 ordinary forward only."""
import sys,time,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
R=Path.cwd()/'runs/research'
FA=R/'c3r-20261214a'
sys.path.insert(0,str(FA/'src'))
import quality as q
from quality import torch
from engine.edgecrafter.decoder import weighting_function, distance2bbox
W='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'

@torch.no_grad()
def run():
    assert json.loads((FA/'fa/run_receipt.json').read_text())['attempts'][-1]['final_checkpoint_sha256']==W
    bank=np.load(R/'r24-a-20261215/parents.npz')
    stems=bank['stems'].tolist()
    dims=bank['dims']
    ids={s:i for i,s in enumerate(stems)}
    assert len(ids)==len(stems)==700
    torch.set_num_threads(1)
    fd,lock=q.acquire_gpu_lock()
    start=time.monotonic()
    assert '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(1.2*2**30/torch.cuda.get_device_properties(0).total_memory)
    reader=q.Reader(False)
    outer=reader.model.decoder
    dec=outer.decoder
    proj=weighting_function(dec.reg_max,outer.up,outer.reg_scale)
    assert dec.eval_idx==3 and not dec.training and not hasattr(dec,'project')
    seen=set();stage={}
    def tap(m,args,out):
        stage.update(ref=out[3][-1],corners=out[2][-1])
    dec.register_forward_hook(tap)
    def elapsed():return time.monotonic()-start
    def cpu(x):return x.detach().cpu().numpy()
    report=dict(lock=str(lock),source=os.environ['SRC'],checkpoint=W,gpu=torch.cuda.get_device_name(0),
               max_error=0.,decoder_sha=q._sha256(Path(sys.modules[dec.__class__.__module__].__file__)))
    arrays={k:np.empty((700,300,*dims0),'f') for k,dims0 in
            dict(corners=(4,33),ref=(4,),hidden=(256,),logits=(12,),boxes=(4,),native=(6,)).items()}
    flat=np.empty((700,300),np.int32)
    for n,(image,meta,_) in enumerate(q.loader('B')):
        s,w,h=meta
        i=ids[s]
        assert s not in seen and (w,h)==tuple(dims[i]) and tuple(image.shape)==(1,3,1024,1024)
        seen.add(s)
        stage.clear();reader.stash.clear()
        pred=reader.model(image.cuda())
        boxes=pred['pred_boxes'];logits=pred['pred_logits']
        hidden=reader.stash['hidden']
        assert all(x.dtype==torch.float32 for x in [boxes,logits,hidden,*stage.values()])
        decoded=distance2bbox(stage['ref'],outer.integral(stage['corners'],proj),outer.reg_scale)
        err=float((decoded-boxes).abs().max())
        assert err<1e-5,err
        report['max_error']=max(report['max_error'],err)
        scale=torch.tensor([[w,h]],device='cuda',dtype=torch.float32)
        pp=reader.post(pred,scale)[0]
        sv,idx=logits.sigmoid().flatten(1).topk(300)
        assert torch.equal(pp['labels'],idx[0]%12) and torch.equal(pp['scores'],sv[0])
        xy=pp['boxes'].clamp(min=0).minimum(pp['boxes'].new_tensor([w,h,w,h]))
        keep=(xy[:,2:]>xy[:,:2]).all(1)
        rows=np.asarray(q.native_to_rows(pp,w,h)).reshape(-1,6)
        assert len(rows)==int(keep.sum()) and np.array_equal(rows[:,0],cpu(idx[0,keep]%12))
        flat[i]=cpu(idx[0])
        arrays['native'][i]=0
        arrays['native'][i,cpu(keep)]=rows
        for k,x in dict(corners=stage['corners'].reshape(1,300,4,33),ref=stage['ref'],hidden=hidden,logits=logits,boxes=boxes).items():
            a=cpu(x[0]);assert np.isfinite(a).all()
            arrays[k][i]=a
        if n==7:t=elapsed()
        if n==31:
            now=elapsed()
            forecast=now+(now-t)/24*(700-32)
            report.update(first32_s=now,seconds_per_image_9_32=(now-t)/24,forecast_s=forecast)
            (HERE/'pilot.json').write_text(json.dumps(report,indent=2))
            print('forecast',forecast)
            assert forecast<=float(os.environ['GPU_BUDGET']),forecast
        if (n+1)%100==0:print(n+1,elapsed())
    torch.cuda.synchronize()
    assert seen==set(stems)
    report.update(peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
                  n=len(seen),queries=210000,elapsed_before_write=elapsed())
    assert report['peak_reserved']<=1.2*2**30
    np.savez(HERE/'fdr.npz',stems=stems,query=np.arange(300),top_flat=flat,project=cpu(proj),
             reg_scale=cpu(outer.reg_scale),up=cpu(outer.up),**arrays)
    report.update(lock_seconds=elapsed(),bytes=(HERE/'fdr.npz').stat().st_size)
    (HERE/'capture.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':run()
