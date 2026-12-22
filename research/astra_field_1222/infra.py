"""Two equal-scale RPN sources, one shared RGB measurement. No B labels."""
from pathlib import Path
import sys,time,random,json
from common import torch, F, write, resources, sha, restore
from landing import split, setup, A, INPUTS, load, SIZE, d, W
from extract import axes
D=Path(__file__).resolve().parents[1]
O=D/'ir'

def subset():
    _,b,sc=split()
    bins={}
    for s in b:
        bins.setdefault(sc[s],[]).append(s)
    rng=random.Random(46)
    assert len(bins)==290
    return [rng.choice(g) for g in bins.values()]

@torch.no_grad()
def extract(rank,n):
    tic=time.monotonic()
    names=subset()[rank::n]
    rows={Path(r['file_name']).stem:r for r in axes()[:1400]}
    m=d.Profiles(W).eval()
    base=m.base
    roi=base.roi_heads
    models,opt=setup()
    last=A/'epoch-10.pt'
    assert sha(last)==json.loads((A/'fit-10.json').read_bytes())['final_sha']
    restore(last,models,opt,INPUTS)
    head=models['O']
    def predict(r):
        a,rgb=head.cls(r['x']),r['delta']+head.reg(r['x'])
        return a,rgb,r['proposal']
    def publish(args):
        logits,delta,p=[torch.cat(v) for v in zip(*args)]
        assert torch.isfinite(logits).all() and torch.isfinite(delta).all()
        b,s,c=roi.postprocess_detections(logits,delta.repeat(1,13),[p],[SIZE])
        return d.native(dict(boxes=b[0],scores=s[0],labels=c[0]),SIZE)
    done=0
    for key in names:
        path=O/(key+'.pt')
        if path.exists():continue
        r=rows[key]
        rgb=d.image(r)
        ir=d.cv2.imread(str(d.VISIBLE.parent/'infrared'/r['file_name']),d.cv2.IMREAD_COLOR)
        assert ir.shape[:2]==rgb.shape[1:]
        ir=torch.from_numpy(d.cv2.cvtColor(ir,d.cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255.
        im,_=base.transform([rgb])
        assert im.image_sizes==[SIZE]
        f=base.backbone(im.tensors)
        base.transform.max_size=640
        pair,_=base.transform([rgb,ir])
        base.transform.max_size=1024
        assert pair.image_sizes==[(360,640)]*2
        bb,_=base.rpn(pair,base.backbone(pair.tensors))
        v,i=[p[:128]*(1024/640) for p in bb]
        assert v.shape==i.shape==(128,4)
        mirror=i.clone()
        mirror[:,[0,2]]=1024-i[:,[2,0]]
        p=torch.cat([v,i,mirror])
        z=roi.box_roi_pool(f,[p],[SIZE])
        x=torch.cat([roi.box_head(h) for h in z.split(64)])
        s,b=roi.box_predictor(x)
        delta=(s[:,m.ids].softmax(-1)[:,:,None]*b.reshape(-1,91,4)[:,m.ids]).sum(1)
        raw={'O':predict(load(key))}
        for k,j in zip('VIM',range(0,384,128)):
            sl=slice(j,j+128)
            raw[k]=predict(dict(x=F.layer_norm(x[sl],(1024,)),delta=delta[sl],proposal=p[sl]))
        banks={k:publish([r]) for k,r in raw.items()}
        banks.update({'O'+k:publish([raw['O'],raw[k]]) for k in 'VIM'})
        tmp=path.with_suffix('.pending')
        torch.save(dict(banks=banks,raw=raw,key=key),tmp)
        tmp.rename(path)
        done+=1
        if done==1 or done%10==0:print(rank,done,resources(tic))
    rec=dict(rank=rank,images=len(names),completed=done,source=sha(Path(__file__)),
             checkpoint=sha(last),donor=d.DONOR,tensors=m.donor_tensors,resources=resources(tic))
    write(O/f'shard-{rank}.json',rec)
    print('COMPLETE',rec)
if __name__=='__main__':extract(*map(int,sys.argv[1:]))
