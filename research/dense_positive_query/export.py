"""Identical unmodified B700 producer with labels stripped before load."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from train import FA, JOB, DENSE,W,CAP,CK,read,write,sha,SOURCES

B=FA/'B.json'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'

def main(arm):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert arm in ('C','P') and torch.cuda.device_count()==1
    assert sha(B)==BSHA and all(sha(p)==v for p,v in SOURCES.items())
    st=CK.stat()
    assert [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==read(JOB/'inputs.json')['weights_stat']
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    metadata=read(B)
    metadata['annotations']=[]
    out=JOB/arm
    mp=out/'B-images.json'
    write(mp,metadata)
    images={x['id']:x for x in metadata['images']}
    assert len(images)==700
    import quality as q
    cfg=q.cfg()
    cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']=str(mp)
    cfg.yaml_cfg.pop('evaluator',None)
    net=cfg.model.eval().requires_grad_(False)
    post=cfg.postprocessor.eval().cuda()
    train=read(out/'train.json')
    ep=out/'final.pth'
    assert sha(ep)==train['final_checkpoint_sha'] and train['updates']==train['ema_updates']==700
    def setup(path,n):
        ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        assert ck['last_epoch']==49 and ck['ema']['updates']==n
        if n==700:assert ck['mother']==W
        raw=ck['ema']['module']
        native={k:v for k,v in raw.items() if not k.startswith('dense_aux.')}
        assert len(raw)-len(native)==8
        net.load_state_dict(native,strict=True)
    setup(CK,17500)
    net.cuda()
    prior=read(DENSE/'export.json')
    archived=DENSE/'B-native.json'
    assert sha(archived)==prior['native_sha256']
    old=read(archived)['rows']
    rows={}
    def run(x,w,h):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=net(x)
        assert set(v)=={'pred_boxes','pred_logits','pred_masks'} and v['pred_logits'].shape==(1,300,12)
        l=v['pred_logits'].float()
        _,flat=l.sigmoid().flatten(1).topk(300,dim=-1)
        z=post(dict(pred_logits=l,pred_boxes=v['pred_boxes'].float()),l.new_tensor([[w,h]]))[0]
        assert torch.equal(z['labels'],flat[0]%12)
        return q.native_to_rows(z,w,h)
    prefix=[];err=0.;start=None
    deadline=float(os.environ['NG_STAGE_DEADLINE'])
    with torch.inference_mode():
        for n,(x,t) in enumerate(cfg.val_dataloader,start=1):
            assert x.shape==(1,3,1024,1024) and not t[0]['boxes'].numel()
            item=images[int(t[0]['image_id'].item())]
            stem=Path(item['file_name']).stem
            w,h=item['width'],item['height']
            x=x.cuda()
            if n<=8:
                a,b=np.asarray(run(x,w,h)),np.asarray(old[stem])
                assert a.shape==b.shape and np.array_equal(a[:,0],b[:,0])
                diff=float(np.abs(a-b).max(initial=0))
                assert diff<=2*np.finfo(np.float32).eps,(stem,diff)
                err=max(err,diff)
                prefix.append((stem,x,w,h))
                if n<8:continue
                setup(ep,700)
                for k,z,ww,hh in prefix:rows[k]=run(z,ww,hh)
                prefix.clear()
                start=time.monotonic()
            else:
                assert stem not in rows
                rows[stem]=run(x,w,h)
            assert time.monotonic()+2<deadline and torch.cuda.max_memory_reserved()<=CAP
            if n==32:
                assert 1.2*(time.monotonic()-start)/24*(700-32)+10<deadline-time.monotonic()
    assert set(rows)==set(old) and len(rows)==700
    write(out/'B-native.json',dict(rows=rows))
    write(out/'native.json',dict(arm=arm,images=700,rows=sum(map(len,rows.values())),
        parity_first_8=True,parity_largest=err,native_sha256=sha(out/'B-native.json'),
        checkpoint_sha=train['final_checkpoint_sha'],reserved_bytes=torch.cuda.max_memory_reserved(),B_only=True))

if __name__=='__main__':main(sys.argv[1])
