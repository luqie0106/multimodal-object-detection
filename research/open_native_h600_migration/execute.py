"""Authorized OWL H600 direct addition only. No training or external loads."""
from pathlib import Path
from dataclasses import replace
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import os
import runpy
import sys
import time

ROOT=Path('/home/luqie/projects/mmd')
RUN=Path(__file__).resolve().parent
OLD=ROOT/'runs/research/owlv2-b700-20261217a'
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
AUTH='Sentinel_ca431d511d848191a7c73bb0ea41e649'
CUDA_CAP=2<<30
DISK_CAP=int(.45*(1<<30))
sys.path.insert(0,str(ROOT))

def file_digest(stream, kind):
    d=hashlib.new(kind)
    for b in iter(lambda:stream.read(1<<20),b''):d.update(b)
    return d
if not hasattr(hashlib,'file_digest'):hashlib.file_digest=file_digest

def sha(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())
def atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('x') as f:
        json.dump(obj,f,default=lambda x:x.tolist(),allow_nan=False,sort_keys=True,indent=2);f.write('\n')
    assert not path.exists()
    tmp.rename(path)
def cg():
    line=next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    return Path('/sys/fs/cgroup')/line[3:].lstrip('/')
def pins():return {r['path']:r['sha256'] for r in read(RUN/'assets.json')['files']}
def checked(path):
    assert sha(path)==pins()[str(path.relative_to(ROOT))],path
    return path
def himages():
    from e05_competition_eval import validation_images, CLASSES
    spec=read(checked(ROOT/'mmd_r38_r39_v16.json'))
    dims=read(checked(ROOT/spec['dimensions']['path']))
    rgb=ROOT/'datasets/Train2000/visible'
    images=validation_images(checked(ROOT/spec['manifest']['path']),rgb.parent)
    assert len(images)==600 and len(dims)==600
    rows=[(p.stem,str(p),list(dims[p.stem])) for p in images]
    assert len({r[0] for r in rows})==600 and set(dims)=={r[0] for r in rows}
    assert all(Path(r[1]).parent==rgb and Path(r[1]).is_file() and len(r[2])==2 and min(r[2])>0 for r in rows)
    return rows,CLASSES

def export():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),os.stat(LOCK))
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.monotonic()
    deadline=float(os.environ['OWL_END'])
    import torch
    from PIL import Image
    sys.path.insert(0,str(OLD))
    from owlv2_mmd import NAMES,PROMPTS,REV,load,predict_raw,decode
    checked(OLD/'owlv2_mmd.py')
    rows,classes=himages(); assert NAMES==classes
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,CUDA_CAP/torch.cuda.get_device_properties(0).total_memory),0)
    model,proc=load(OLD/'weights',torch.device('cuda:0'))
    assert not any(w.requires_grad for w in model.parameters())
    torch.cuda.synchronize()
    loaded=time.monotonic(); path=RUN/'H600-native.jsonl.gz'
    total_b=total_k=0
    with gzip.open(path,'xt',compresslevel=3) as f:
        for i,(stem,impath,dim) in enumerate(rows,1):
            assert time.monotonic()<deadline-7,('gpu deadline',i)
            with Image.open(impath) as im:
                assert list(im.size)==dim,(stem,im.size,dim)
                before,kept=decode(predict_raw(model,proc,im.convert('RGB')),im.size)
            total_b+=len(before);total_k+=len(kept)
            k=[v['query'] for v in kept]
            assert len(k)==len(set(k))<=300 and len({v['query'] for v in before})==len(before)
            f.write(json.dumps([stem,dim,before,k],separators=(',',':'),allow_nan=False)+'\n')
            assert torch.cuda.max_memory_reserved()<=CUDA_CAP
            if i==32 or i%25==0 or i==600:
                torch.cuda.synchronize();now=time.monotonic()
                if i==32:
                    last=(now-loaded)*(600-i)/i*1.20
                    atomic(RUN/'admission32.json',dict(images=32,load_s=loaded-start,first32_s=now-loaded,
                        projected_remaining_s=last,remaining_gpu_s=deadline-now,ram_peak_bytes=int((cg()/'memory.peak').read_text()),
                        reserved_bytes=torch.cuda.max_memory_reserved(),projected_native_disk=path.stat().st_size*600/i))
                    assert last+8<deadline-now,'real first32 +20% GPU forecast'
                    assert path.stat().st_size*600/i+int(.15*(1<<30))<DISK_CAP,'real first32 disk forecast'
                print('OWL-H600',i,'/600',round(now-start,3),flush=True)
    atomic(RUN/'native.json',dict(approval=AUTH,stage='H600 only',images=600,revision=REV,prompts=PROMPTS,
        rows_before=total_b,rows_kept=total_k,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        confidence=.001,nms=.70,topk=300,candidate_sha256=sha(path),manifest_sha256=sha(RUN/'assets.json')))

def transformed(stem, allrows, kept, dim):
    from e05_competition_eval import Box, valid_box
    w,h=dim
    ids={v['query']:v for v in allrows}
    assert len(ids)==len(allrows) and len(kept)==len(set(kept))<=300,stem
    result=[]
    for j in kept:
        q=ids[j];x,y,r,b=q['xyxy'];c=q['cls']
        assert type(c) is int and type(j) is int and 0<=j<3600 and 0<=x<r<=w and 0<=y<b<=h and q['score']>=.001
        a=Box(c,((x+r)/(2*w),(y+b)/(2*h),(r-x)/w,(b-y)/h),q['score']);assert valid_box(a),stem
        result.append(a)
    assert result==sorted(result,key=lambda b:-b.confidence),stem
    return result

def cpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    import numpy as np
    from e05_competition_eval import CLASSES,IOU_THRESHOLDS as T,top_predictions,valid_box,iou
    ids,_=himages();stems=[n for n,_,_ in ids]
    data=RUN/'H600-native.jsonl.gz';rec=read(RUN/'native.json')
    assert rec['approval']==AUTH and rec['images']==600 and rec['candidate_sha256']==sha(data)
    native={}
    with gzip.open(data,'rt') as f:
        for n,_,dim in ids:
            s,d,proposals,kept=json.loads(next(f));assert (s,d)==(n,dim)
            native[s]=transformed(s,proposals,kept,d)
        assert next(f,None) is None
    ns=runpy.run_path(str(checked(CORE))); assert ns['stems']==stems and len(ns['streams'])==25
    streams=ns['streams'];refs=ns['refs']
    trace=ns['trace'];world=trace.__globals__
    all_pred={'native':{n:top_predictions(native[n]) for n in stems}}
    owl_support={}
    for pool,count0 in (('P2E2',38.5),('P13E2',42.5)):
        ns['switch'](pool)
        old=ns['ww']; assert sum(old)==count0
        w=np.r_[old,2.]
        assert len(w)==26 and sum(w)==count0+2
        top={};survival={}
        for i,s in enumerate(stems):
            p=[v[s] for _,v,_ in streams]
            if i<32:
                assert ns['compose'](p,s,'REF')['REF']==refs[pool][s],('exact cached REF anchor',pool,s)
            p.append(native[s])
            world['ww']=w
            try: fused, members=trace(p,.75)
            finally:world['ww']=old
            if i<32:
                assert fused==ns['fuse'](p,.75,w.tolist()),('traced WBF oracle check',pool,s)
            rows,kinds=ns['make_pool'](fused,ns['c4'][s],ns['best'][s],float(sum(w)),ns['cfg']['best_weight'])
            rc=np.clip(ns['heads'][ns['fold'][s]].predict(ns['pool_features'](rows,p[ns['ix']['R6']],p[ns['ix']['R7']],kinds,'TransferExpanded')),.001,1.)
            ranking=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(rows,rc)]
            out=ns['submit'](ns['nms'](ranking,.9),0)
            assert top_predictions(out)==out and all(valid_box(x) for x in out),s
            top[s]=out
            k=lambda b:(b.category,b.xywh)
            support={k(b) for b,g in zip(fused,members) if (g[:,3]==25).any()}
            allow={k(b) for b,t in zip(rows,kinds) if t==0}
            survival[s]=[k(b) in support and k(b) in allow for b in out]
            if (i+1)%100==0:print('REPLAY',pool,i+1,flush=True)
        all_pred[pool+'-REF']=refs[pool];all_pred[pool+'-OWL2']=top;owl_support[pool]=survival
    # Sealed predictions come first, before loading any evaluation labels.
    fpath=RUN/'sealed-S0.json.gz'
    with gzip.open(fpath,'xt',compresslevel=3) as f:
        json.dump({a:{s:[[b.category,*b.xywh,b.confidence] for b in rows] for s,rows in bank.items()} for a,bank in all_pred.items()},f,separators=(',',':'),allow_nan=False)
    seal=sha(fpath)
    scorer,truth,W,cnt,keys=ns['evaluation']()
    met={a:scorer.assess_arm(bank,truth,stems,W,cnt,keys,None,a) for a,bank in all_pred.items()}
    thresholds=np.array(T)
    out=dict(approval=AUTH,images=600,GT=4028,dimensions='original RGB',labels=scorer.META,
       interpretation='same H600 in two mature S0 pools, without SAM/Agree/HS',
       native_sha256=rec['candidate_sha256'],predictions_sha256=seal,results={},coverage={})
    def packed(x):return dict(overall=x['ap'][0],per_class=x['per_class'],rows=int(x['lengths'].sum()),tp=x['tp'].sum(0),fp=x['fp'].sum(0))
    out['native']=packed(met['native'])
    native_raw=np.zeros((len(keys),10),bool); raw_only=np.zeros_like(native_raw)
    for s in stems:
        src=Counter()
        table={}
        for b in native[s]:table.setdefault(b.category,[]).append(b.xyxy)
        for j,g in enumerate(truth[s]):
            best=max((iou(x,g.xyxy) for x in table.get(g.category,[])),default=0.)
            if best<.50:continue
            orig=max((iou(b.xyxy,g.xyxy) for _,v,_ in streams for b in v[s] if b.category==g.category),default=0.)
            idx=keys[s,j];native_raw[idx]=best>=thresholds
            raw_only[idx]=native_raw[idx]&(orig<thresholds)
    out['coverage']=dict(raw_OWL= native_raw.sum(0),raw_exclusive_vs_all_25=raw_only.sum(0),
        native_top100_formal_exclusive=(raw_only&(met['native']['winners']>=0)).sum(0))
    for pool,counts in (('P2E2',(25,38.5,26,40.5)),('P13E2',(25,42.5,26,44.5))):
        before=met[pool+'-REF'];after=met[pool+'-OWL2'];d=after['ap']-before['ap']
        assert abs(before['ap'][0,0]-ns['scope'][pool]['irx_pct']['mAP50-95'])<1e-8,pool
        hits=after['winners']>=0; old=before['winners']>=0
        source_hit=np.zeros_like(hits)
        for (s,j),i in keys.items():
            flags=owl_support[pool][s]
            previous=after['winners'][i]
            source_hit[i]=[k>=0 and flags[k] for k in previous]
        out['results'][pool]=dict(reference=packed(before),owl_plus2=packed(after),weights=counts,
            delta_pp=d[0],ci95=np.quantile(d[1:601],[.025,.975],axis=0).T,fold_delta_pp=d[601:606],
            new_GT=(hits&~old).sum(0),lost_GT=(old&~hits).sum(0),
            OWL_cluster_formal_rescues=(source_hit&~old).sum(0),
            raw_exclusive_new_formal_matches=(raw_only&hits&~old).sum(0),
            OWL_cluster_raw_exclusive_new_formal=(raw_only&source_hit&~old).sum(0),
            final_OWL_cluster_rows=sum(sum(z) for z in owl_support[pool].values()))
    np.savez_compressed(RUN/'e05-paired-ledger.npz',**{a+'_'+k:x[k] for a,x in met.items() for k in ('ap','winners','covered','lengths')})
    out['ledger_sha256']=sha(RUN/'e05-paired-ledger.npz')
    atomic(RUN/'result.json',out)
    print('OWL_H600_COMPLETE', {k:float(x['delta_pp'][0]) for k,x in out['results'].items()},flush=True)

if __name__=='__main__':
    assert os.environ.get('OWL_APPROVAL')==AUTH
    {'export':export,'cpu':cpu}[sys.argv[1]]()
