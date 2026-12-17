"""Stage A real-cache preparation, training, locked score; no queue operations."""
import argparse, gzip, hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from residual import Frame,Residual,label,loss_for,select

ROOT=Path.cwd()
N=ROOT/'runs/research/nrf-20261217a'
JOB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(N/'src'),str(ROOT)]
from relation import build_gt
from e05_competition_eval import Box,score_competition,valid_box
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse
import ensemble_boxes.ensemble_boxes_wbf as W

def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def asrows(b):
    return [[x.category,*x.xywh,x.confidence] for x in b]

def fromrow(r):
    return Box(int(r[0]),tuple(r[1:5]),float(r[-1]))

def clipped(b):return [min(1.,max(0.,v)) for v in b.xyxy]

def join_trace(banks,lookup):
    # Exact historical WBF membership, native normalized xyxy and weight 1.
    # Retain reported native query ID from verified cached rows.
    filtered=W.prefilter_boxes([[clipped(b) for b in bank] for bank in banks],
       [[b.confidence for b in bank] for bank in banks],[[b.category for b in bank] for bank in banks],
       np.ones(3),.001)
    members={}
    for rows in filtered.values():
        clusters=[]
        weighted=np.empty((0,8))
        for b in rows:
            i,_=W.find_matching_box_fast(weighted,b,.75)
            if i<0:
                clusters.append([b.copy()]);weighted=np.vstack((weighted,b.copy()))
            else:
                clusters[i].append(b);weighted[i]=W.get_weighted_box(clusters[i],'avg')
        for wb,group in zip(weighted,clusters):
            a,b,c,d=wb[4:]
            key=(int(wb[0]),((a+c)/2,(b+d)/2,c-a,d-b))
            if key in members: raise RuntimeError('duplicate baseline geometry with ambiguous origins')
            members[key]=[lookup[int(t[3])][(int(t[0]),tuple(t[4:]),float(t[1]))] for t in group]
    return members

def build(parts):
    allbox=[[fromrow(r) for r in t['rows'].tolist()] for t in parts]
    banks=[nms(rr,.7) for rr in allbox]
    # This is the exact three-source baseline scored in NRF, not the production 26-stream pool.
    chosen=sorted((b for b in nms(fuse(banks,.75,[1,1,1]),.7)
        if b.confidence>=.001 and valid_box(b)),key=lambda b:-b.confidence)[:100]
    lookup=[]
    for s,bank in enumerate(allbox):
        lk={}
        allowed={id(p) for p in banks[s]}
        for i,b in enumerate(bank):
            if id(b) not in allowed: continue
            key=(b.category,tuple(clipped(b)),b.confidence)
            if key in lk: raise RuntimeError('ambiguous duplicate native row in WBF witness')
            lk[key]=(s,i)
        lookup.append(lk)
    members=join_trace(banks,lookup)
    rows=asrows(chosen); base=len(rows)
    witness=[members[(b.category,b.xywh)] for b in chosen]
    # All three native caches, not just candidates in a WBF slot.
    for j,bank in enumerate(allbox):
        for i,b in enumerate(bank):
            if not valid_box(b):continue
            rows.append([b.category,*b.xywh,b.confidence]);witness.append([(j,i)])
    n=len(rows);assert n<=1000
    feats=torch.zeros(n,3,256,dtype=torch.float16)
    logits=torch.zeros(n,3,12,dtype=torch.float16)
    mask=torch.zeros(n,3,dtype=torch.bool)
    lineage=[]
    for k,group in enumerate(witness):
        lineage.append([(s,i,int(parts[s]['query_id'][i]),int(parts[s]['rows'][i,0])) for s,i in group])
        for s in range(3):
            ii=[i for j,i in group if j==s]
            if ii:
                feats[k,s]=parts[s]['native_feature'][ii].float().mean(0)
                logits[k,s]=parts[s]['native_logits'][ii,:12].float().mean(0)
                mask[k,s]=True
    return Frame(rows,base,feats,logits,mask,lineage,[len(z) for z in witness])

def paths(scope):
    return [N/f'features-{x}{scope}.pt' for x in 'DER']

def cached(scope):
    docs=[torch.load(p,map_location='cpu',weights_only=True,mmap=True) for p in paths(scope)]
    assert set(docs[0])==set(docs[1])==set(docs[2])
    return docs

def atomic(path,obj):
    p=path.with_name(path.name+'.part')
    with p.open('x') as f:json.dump(obj,f,allow_nan=False,indent=2)
    p.rename(path)

def input_files():
    return [p for f in 'BH' for p in paths(f)]

def manifest():
    doc={str(p.relative_to(ROOT)):sha(p) for p in input_files()}
    source={name:sha(Path(__file__).parent/name) for name in ('stage_a.py','residual.py','production_link.py')}
    atomic(JOB/'input-seal.json',dict(features=doc,source=source,scope='243 B fit, 371 H locked, no Test1000'))

def verify_manifest():
    s=json.loads((JOB/'input-seal.json').read_text())
    assert s['source']=={name:sha(Path(__file__).parent/name) for name in ('stage_a.py','residual.py','production_link.py')}
    assert s['features']=={str(p.relative_to(ROOT)):sha(p) for p in input_files()}

def b_truth(keys):
    # No H annotations are read in formal train/eval-inference process.
    p=ROOT/'runs/research/c3r-20261214a/B.json'
    assert sha(p)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    doc=json.loads(p.read_text());gt={s:[] for s in keys}
    lookup={r['id']:r for r in doc['images']}
    for a in doc['annotations']:
        r=lookup[a['image_id']];k=Path(r['file_name']).stem
        if k not in gt:continue
        x,y,w,h=a['bbox'];W,H=r['width'],r['height']
        gt[k].append([a['category_id'],(x+w/2)/W,(y+h/2)/H,w/W,h/H])
    return gt

def tobox(bank):
    return {k:[fromrow(r) for r in rows] for k,rows in bank.items()}

def cache_profile():
    t=time.monotonic();c=time.process_time()
    b=cached('B')
    for k in sorted(b[0])[:12]:
        f=build([doc[k] for doc in b]);assert len(f.rows)<=1000
    print(json.dumps(dict(examples=12,cpu_s=time.process_time()-c,wall_s=time.monotonic()-t)),flush=True)

def smoke():
    st=time.monotonic();c=time.process_time()
    b=cached('B');k=sorted(b[0])[0];f=build([doc[k] for doc in b])
    gt=build_gt()['B']
    expected=f.rows[:f.anchor]
    head=Residual()
    assert select(head,f)==expected and select(head,f,bypass=True)==expected
    assert all(f.member_count[:f.anchor])
    opt=torch.optim.AdamW(head.parameters(),lr=3e-4)
    target=label(f,gt[k]);loss=loss_for(head,f,target,'cpu')
    assert torch.isfinite(loss);loss.backward();assert torch.count_nonzero(head.out.weight.grad)
    opt.step()
    out=select(head,f); lineage={(r[0],*r[1:5]) for r in f.rows}
    assert len(out)<=100 and all((r[0],*r[1:5]) in lineage for r in out)
    print(json.dumps(dict(baseline=f.anchor,native=len(f.rows)-f.anchor,source_bound=int(f.present.sum()),
           active_after_one_step=len(out),loss=float(loss),preserved_exact_baseline=True,wall_s=time.monotonic()-st,
           cpu_s=time.process_time()-c)),flush=True)

def run(device, out):
    import fcntl
    # GPU exposure requires a later released executor. No device override in this preparation.
    assert device=='cuda' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
    deadline=float(os.environ['HYBRID_A_GPU_DEADLINE'])
    lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    fd=int(os.environ['MMD_GPU_LOCK_FD']);assert os.path.samestat(os.fstat(fd),lock.stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.cuda.set_per_process_memory_fraction((3<<30)/torch.cuda.get_device_properties(0).total_memory)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_properties(0).total_memory>7<<30
    verify_manifest()
    seed=20261218; torch.manual_seed(seed); rng=np.random.default_rng(seed)
    b=cached('B');truth=b_truth(b[0])
    assert set(truth)==set(b[0]) and len(truth)==243
    head=Residual().to(device);opt=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=1e-4)
    def budget():
        assert time.monotonic()<deadline-3 and torch.cuda.max_memory_reserved()<=3<<30
    # One build per image per epoch, max single-image memory; no 1000×1000 matrix cache.
    for ep in range(4):
        total=0.
        for k in rng.permutation(sorted(truth)):
            budget();f=build([doc[k] for doc in b]); target=label(f,truth[k]);opt.zero_grad(set_to_none=True)
            loss=loss_for(head,f,target,device);assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opt.step();total+=float(loss)
        print('epoch',ep+1,'mean',total/len(truth),flush=True)
    out.mkdir(exist_ok=False)
    torch.save(head.cpu().state_dict(),out/'relation.pth')
    head=head.to(device).eval()
    del b,truth
    h=cached('H'); assert len(h[0])==371
    base={};pred={}
    for k in h[0]:
        budget();f=build([doc[k] for doc in h]);base[k]=f.rows[:f.anchor];pred[k]=select(head,f,device)
    atomic(out/'frozen-predictions.json',dict(base=base,pred=pred))

def evidence(truth,base,pred):
    from e05_competition_eval import iou,top_predictions
    result={}
    for t in (.50,.75,.90,.95):
        improve=hurt=native_rescued=0
        for k,g in truth.items():
            def matched(bank):
                used={}
                for r in top_predictions(bank):
                    candidates=[(iou(r.xyxy,x.xyxy),i) for i,x in enumerate(g) if x.category==r.category and i not in used]
                    if not candidates:continue
                    q,i=max(candidates,key=lambda y:(y[0],-y[1]))
                    if q>=t:used[i]=r
                return used
            before=matched(base[k]);after=matched(pred[k])
            add=set(after)-set(before)
            improve+=len(add);hurt+=len(set(before)-set(after))
            coords={(r.category,r.xywh) for r in base[k]}
            native_rescued+=sum((after[i].category,after[i].xywh) not in coords for i in add)
        result[str(t)]=dict(gained=improve,lost=hurt,new_native_coordinate_matches=native_rescued)
    return result

def check_score(p,out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    rows=json.loads(p.read_text()); truth=build_gt()['H']
    assert set(rows['pred'])==set(rows['base'])==set(truth)
    truth=tobox({k:[z+[1.] for z in v] for k,v in truth.items()})
    banks={k:tobox(v) for k,v in rows.items()}
    arms={k:score_competition(truth,v) for k,v in banks.items()}
    assert abs(100*arms['base']['mAP50-95']-51.21247)<.001, 'historical baseline replay mismatch'
    atomic(out,dict(arms=arms,delta_pp=100*(arms['pred']['mAP50-95']-arms['base']['mAP50-95']),matches=evidence(truth,banks['base'],banks['pred']),target='371 H600 scene-isolated, equal-three WBF / not RealHS'))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['smoke','profile','seal','formal','score']);a.add_argument('--out',type=Path);a.add_argument('--input',type=Path)
    k=a.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if k.mode=='smoke':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='';smoke()
    elif k.mode=='profile':cache_profile()
    elif k.mode=='seal':
        assert os.environ['CUDA_VISIBLE_DEVICES']=='';manifest()
    elif k.mode=='formal':run('cuda',k.out)
    else:check_score(k.input,k.out)
