"""Real B-only instance-association smoke. CUDA/FIFO/prod deliberately absent."""
import hashlib, json, os, sys, time
from collections import defaultdict, deque
from pathlib import Path
import importlib.metadata as md
import numpy as np
import torch
from torch import nn
import torch.nn.functional as ft
from sklearn.metrics import roc_auc_score
import ensemble_boxes.ensemble_boxes_wbf as wbf

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box, score_competition, valid_box
from postproc_eval import fuse
from r9_cpu.d2_rt_duplicates_lib import nms

NRF=ROOT/'runs/research/nrf-20261217a'
GTS=ROOT/'runs/research/c3r-20261214a/B.json'
SCENES=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
PINS=dict(DB='b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49',
          EB='8473fcd6644f51fdf7fe3a28cf988d7a99e8acd19429ee0a1282b7365e36b9f3',
          RB='2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab')
SEED=94181

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def clipped(b): return tuple(min(1.,max(0.,v)) for v in b.xyxy)

def iou(x,y):
    x=np.asarray(x);y=np.asarray(y)
    d=np.maximum(0,np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2]))
    inter=d[...,0]*d[...,1];u=np.prod(x[...,2:]-x[...,:2],axis=-1)+np.prod(y[...,2:]-y[...,:2],axis=-1)-inter
    return inter/np.maximum(u,1.e-12)

def setup(full=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert digest(GTS)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    assert digest(SCENES)=='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
    d=json.loads(GTS.read_text()); scene=json.loads(SCENES.read_text())['scene_groups']
    inputs=[]
    for name,h in PINS.items():
        p=NRF/f'features-{name}.pt';assert digest(p)==h,p
        inputs.append(torch.load(p,map_location='cpu',mmap=True,weights_only=True))
    names=set(inputs[0]);assert all(set(d)==names for d in inputs) and len(names)==243
    images={i['id']:i for i in d['images']}; truth=defaultdict(list)
    for a in d['annotations']:
        r=images[a['image_id']];n=Path(r['file_name']).stem
        if n not in names or a.get('iscrowd',0): continue
        x,y,w,h=a['bbox'];W,H=r['width'],r['height']
        truth[n].append(Box(a['category_id'],((x+w/2)/W,(y+h/2)/H,w/W,h/H),1.))
    groups={s:[] for s in {scene[n] for n in names}}
    for n in sorted(names): groups[scene[n]].append(n)
    chosen=sorted(groups,key=lambda n:hashlib.sha256(f'{SEED}:{n}'.encode()).hexdigest())[:60]
    assert len(chosen)>=24
    fit=[groups[c][0] for j,c in enumerate(chosen) if j%3!=0]
    hold=[groups[c][0] for j,c in enumerate(chosen) if j%3==0]
    assert not {scene[k] for k in fit}&{scene[k] for k in hold}
    return (inputs,truth,{n:scene[n] for n in sorted(names)}) if full else (inputs,truth,fit,hold)

def frame(parts, targets, *, record_identity=False):
    banks=[]; xy=[]; rows=[]; family=[]; feat=[]; refs=[]; owner=[]
    for j,p in enumerate(parts):
        ar=p['rows'].tolist(); h=p['native_feature'];qid=p['query_id'].flatten().tolist()
        assert len(ar)==len(qid)==len(h) and tuple(h.shape[1:])==(256,)
        keys=[(int(q),int(r[0])) for q,r in zip(qid,ar)]
        assert len(keys)==len(set(keys)) and all(k[0]>=0 for k in keys)
        boxes=[Box(int(a),tuple(row),float(v)) for a,*row,v in ar]
        ix={id(b):i for i,b in enumerate(boxes)}
        bank=nms(boxes,.70);banks.append(bank)
        for b in bank:
            n=ix[id(b)]
            if b.confidence<.001: continue
            assert valid_box(b)
            x=np.asarray(clipped(b))
            candidates=[(float(iou(x,clipped(y))),k) for k,y in enumerate(targets) if y.category==b.category]
            candidates.sort(reverse=True)
            best=candidates[0] if candidates else (0.,-1)
            second=candidates[1][0] if len(candidates)>1 else 0.
            # Ignore background and ambiguity; negatives must be different assigned GTs.
            owner.append(best[1] if best[0]>=.50 and best[0]-second>=.10 else -1)
            rows.append([b.category,*b.xywh,b.confidence]);xy.append(x);family.append(j)
            feat.append(h[n].float().numpy());refs.append((j,n,qid[n],b.category))
    rows=np.asarray(rows,np.float32);xs=np.asarray(xy); fam=np.asarray(family,np.int64); ids=np.asarray(owner)
    ov=iou(xs[:,None,:],xs[None,:,:]); allowed=np.triu((ov>=.45)&(fam[:,None]!=fam[None,:])&(rows[:,0,None]==rows[None,:,0]),1)
    a,b=np.nonzero(allowed); x=rows[a];y=rows[b]
    geom=np.column_stack((ov[a,b],np.abs(x[:,1:3]-y[:,1:3])/np.maximum(.002,np.minimum(x[:,3:5],y[:,3:5])),
                         np.log(np.maximum(x[:,3:5],y[:,3:5])/np.minimum(x[:,3:5],y[:,3:5])),
                         np.minimum(x[:,-1],y[:,-1]),np.maximum(x[:,-1],y[:,-1]))).astype(np.float32)
    lab=np.where((ids[a]>=0)&(ids[b]>=0),(ids[a]==ids[b]).astype(np.int8),-1)
    feat=np.asarray(feat,np.float32);assert np.isfinite(feat).all()
    return banks, xs, rows, fam, feat, refs, a, b, geom, lab, (ids if record_identity else None)

def pair_tensor(fs,labeled=True):
    out=[[] for _ in range(6)]
    for f in fs:
        _,_,_,m,h,_,a,b,g,y,_=f
        take=y>=0 if labeled else np.ones(len(y),bool)
        a,b=a[take],b[take]
        for cell,z in zip(out,(m[a],m[b],h[a],h[b],g[take],y[take])): cell.append(z)
    return tuple(torch.from_numpy(np.concatenate(v)) for v in out)

class Pair(nn.Module):
    def __init__(self,visual):
        super().__init__(); self.visual=visual
        self.proj=nn.ModuleList(nn.Linear(256,32,bias=False) for _ in range(3)) if visual else nn.ModuleList()
        self.head=nn.Sequential(nn.Linear(7+3+(64 if visual else 0),32),nn.GELU(),nn.Linear(32,1))
    def embed(self,h,src):
        z=h.new_zeros(h.shape[0],32)
        for i,l in enumerate(self.proj):
            a=src==i; z[a]=l(ft.normalize(h[a],dim=1))
        return ft.normalize(z,dim=1)
    def forward(self, a,b,x,y,g):
        p=ft.one_hot(a+b-1,3).float()
        if not self.visual: return self.head(torch.cat((g,p),1)).flatten()
        x=self.embed(x,a);y=self.embed(y,b)
        return self.head(torch.cat((g,p,torch.abs(x-y),x*y),1)).flatten()

def train(x,visual):
    torch.manual_seed(SEED);m=Pair(visual);o=torch.optim.AdamW(m.parameters(),lr=.003)
    y=x[-1].float();pos=int(y.sum());neg=len(y)-pos
    assert min(pos,neg)>0,'no jointly GT-matched hard negatives; no head trained'
    w=torch.where(y>0,0.5/pos,0.5/neg)
    rng=torch.Generator().manual_seed(SEED)
    for _ in range(4):
        for i in torch.randperm(len(y),generator=rng).split(192):
            p=m(*(a[i] for a in x[:-1])); loss=(ft.binary_cross_entropy_with_logits(p,y[i],reduction='none')*w[i]).sum()*len(y)/len(i)
            o.zero_grad();loss.backward();o.step()
    with torch.no_grad():
        p=m(*x[:-1]);assert torch.isfinite(p).all()
        a,b,x0,x1,g=x[:-1]; assert torch.allclose(p,m(b,a,x1,x0,g),rtol=1e-5,atol=2e-6)
    return m

def final(boxes):
    return sorted((b for b in nms(boxes,.70) if b.confidence>=.001 and valid_box(b)),key=lambda b:-b.confidence)[:100]

def merge(f, probabilities=None, *, trace=None, forced=None, audit=None):
    """Optional read-only stock offers or one exact forced event per class."""
    banks,_,rows,fam,_,refs,a,b,_,_,_=f
    filtered=wbf.prefilter_boxes([[clipped(q) for q in bs] for bs in banks],
       [[q.confidence for q in bs] for bs in banks],[[q.category for q in bs] for bs in banks],np.ones(3),.001)
    if probabilities is None and trace is None and forced is None:
        return final(fuse(banks,.75,[1,1,1])),dict(veto_override=0,bridges=0)
    p=dict(zip(zip(a.tolist(),b.tolist()),map(float,probabilities))) if probabilities is not None else {}
    pair_keys=set(zip(a.tolist(),b.tolist()))
    def prob(i,j): return p.get((min(i,j),max(i,j)))
    keys=defaultdict(deque)
    for source,bs in enumerate(banks):
        i0=iter(int(k) for k in np.flatnonzero(fam==source))
        for q in bs:
            if q.confidence>=.001:
                keys[(source,q.category,clipped(q),q.confidence)].append(next(i0))
    weighted_groups=[];actions=dict(veto_override=0,bridges=0)
    # Identical equal-weight candidates could have ambiguous native identities:
    # abstain from active association for those whole frames, rather than guess.
    if any(len(v)>1 for v in keys.values()):
        return final(fuse(banks,.75,[1,1,1])),dict(actions,identity_ambiguous=1)
    consumed=[]
    for source_rows in filtered.values():
        groups=[];weighted=np.empty((0,8)); ids=[]
        for q in source_rows:
            key=(int(q[3]),int(q[0]),tuple(q[4:]),float(q[1]))
            i=keys[key].popleft();consumed.append(i)
            k,stock_overlap=wbf.find_matching_box_fast(weighted,q,.75)
            c=int(q[0])
            if k>=0:
                partners=[j for j in ids[k] if fam[i]!=fam[j] and (min(i,j),max(i,j)) in pair_keys]
                if partners:
                    ps=[prob(i,j) for j in partners]
                    event=('veto_override',i,ids[k][0])
                    if trace is not None: trace.append((c,event,tuple(partners),float(stock_overlap)))
                    if forced is not None:
                        act=event==forced.get(c)
                    else:
                        act=trace is None and min(ps)<=.15 and max(ps)<.50
                    if act:
                        if audit is not None: audit.append((c,event,tuple(partners),float(stock_overlap)))
                        k=-1; actions['veto_override']+=1
            else:
                # Complete cross-source visual evidence, one vote per source on a bridge.
                ovs=iou(weighted[:,4:],q[4:]) if len(weighted) else []
                options=[]
                for g,overlap in enumerate(ovs):
                    if not .55<=overlap<=.75 or any(fam[i]==fam[j] for j in ids[g]): continue
                    if not all((min(i,j),max(i,j)) in pair_keys for j in ids[g]): continue
                    ps=[prob(i,j) for j in ids[g]]
                    event=('bridges',i,ids[g][0])
                    if trace is not None: trace.append((c,event,tuple(ids[g]),float(overlap)))
                    if forced is not None:
                        if event==forced.get(c): options.append((1.,overlap,-g))
                    elif trace is None and all(x>=.90 for x in ps):
                        options.append((min(ps),overlap,-g))
                if options:
                    k=-max(options)[2];actions['bridges']+=1
                    if audit is not None: audit.append((c,('bridges',i,ids[k][0]),tuple(ids[k]),float(ovs[k])))
            if k<0:
                groups.append([q]);weighted=np.vstack((weighted,q.copy()));ids.append([i])
            else:
                groups[k].append(q);weighted[k]=wbf.get_weighted_box(groups[k],'avg');ids[k].append(i)
        for j,g in enumerate(groups): weighted[j,1]=weighted[j,1]*min(3,len(g))/3.
        weighted_groups.extend(weighted)
    assert sorted(consumed)==list(range(len(rows))) and len(refs)==len(rows)
    if forced is not None: assert sum(actions.values())==len(forced), 'matched force identity did not execute'
    if not any(actions.values()):
        reference=final(fuse(banks,.75,[1,1,1]))
    result=np.asarray(weighted_groups)
    result=result[result[:,1].argsort()[::-1]] if len(result) else result
    boxes=final([Box(int(r[0]),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(1.,float(r[1])))
            for r in result for x1,y1,x2,y2 in [r[4:]]])
    if not any(actions.values()): assert boxes==reference,'no-action path changed WBF quantities/order'
    return boxes,actions

def smoke():
    t=time.monotonic();cpu=time.process_time()
    docs,truth,tr,te=setup()
    ft=[frame([d[n] for d in docs],truth[n]) for n in tr]
    fe=[frame([d[n] for d in docs],truth[n]) for n in te]
    x=pair_tensor(ft);y=pair_tensor(fe)
    def counts(x):return dict(same=int((x==1).sum()),different_matched_instances=int((x==0).sum()))
    out=dict(train_images=len(tr),held_B_images=len(te),dataset='B only',train=counts(x[-1]),hold=counts(y[-1]),
             per_family_pair={str(k):dict(fit=counts(x[-1][x[0]+x[1]==k]),hold=counts(y[-1][y[0]+y[1]==k])) for k in (1,2,3)},
             nms70_baseline_frames_checked=0,env=dict(numpy=np.__version__,wbf=md.version('ensemble-boxes'),torch=torch.__version__))
    preds={}; tt={n:truth[n] for n in te}; models=[]
    base={}
    for n,f in zip(te,fe):
        base[n],_=merge(f)
        z,log=merge(f,np.full(len(f[6]),.5))
        assert z==base[n] and not log['veto_override'] and not log['bridges']
        out['nms70_baseline_frames_checked']+=1
    out['base_mAP_smoke_only']=score_competition(tt,base)['mAP50-95']
    for visual in (False,True):
        k='visual' if visual else 'geometry'; m=train(x,visual)
        with torch.no_grad():
            scores=torch.sigmoid(m(*y[:-1])).numpy()
            logits=roc_auc_score(y[-1],scores) if len(np.unique(y[-1]))==2 else None
            actions=defaultdict(int);pred={}
            for n,f in zip(te,fe):
                probs=torch.sigmoid(m(*pair_tensor([f],False)[:-1])).numpy()
                pred[n],log=merge(f,probs)
                for action,v in log.items(): actions[action]+=int(v)
        preds[k]=pred
        out[k]=dict(pair_auc_smoke_only=logits,actions=dict(actions),frames_changed=sum(pred[n]!=base[n] for n in te),
                    mAP_smoke_only=score_competition(tt,pred)['mAP50-95'])
    out.update(cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-t,gpu_seconds=0,
               scientific_result=False)
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    assert sys.argv[1:]==['smoke']
    smoke()
