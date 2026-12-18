"""CAS-R bounded driver. CPU smoke is the only presently authorized route.

Use exact TX detector and scorer interpreters for formal producer and consumer;
the command line requires a separately approved, sealed plan before using CUDA.
"""
from pathlib import Path
import argparse, collections, gzip, hashlib, importlib.metadata, json, os, random, sys, time
import numpy as np
from PIL import Image
from e05_competition_eval import Box, valid_box

ASHA='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
CKSHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
WSHA='fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a'
CFG='463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0'
SOURCES={'quality.py':'e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68'}
RAW_A=('3dfb41a913a1af941883112e6b0614a759f41bdd54c7e3cad455ad14cb11ee63',
       '3cb9782a38582d53d7c05aa5d031a4ed5522193c6d964e8773225b868c7b7598',
       '9aabad50e3f3d1143656a8cb4cc65b4af9d8eb670bf5013918514154fe637426')
SCENE_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
HISTORY={'rf2-a-to-f-20261216a/src/clusters.py':'8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f',
         'rf2-a-to-f-20261216a/src/single.py':'46481b697bce31316ec2984a5a7f6d3a6c4710091cdf4e118bff45d3dc10c66d',
         'rf2-a-to-f-20261216a/src/assets.py':'88117c1532bcf8980f4cf1577d0b30ac5e8b2c68314832f3e89801f318f91bcc',
         'r28-k-local-response-20261216/lib/r27.py':'4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098',
         'r28-k-local-response-20261216/r28.py':'8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3',
         'r22-kiro-20261215/r22.py':'504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**22), b''): h.update(b)
    return h.hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else p.open()) as f:return json.load(f)
def emit(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')

def roots(root):
    rr=root/'runs/research'
    return rr,rr/'c3r-20261214a',rr/'r24-a-20261215/parents.npz'

def splits(root,which):
    rr,fa,w=roots(root)
    p=fa/f'{which}.json'; assert sha(p)=={'A':ASHA,'B':BSHA}[which]
    data=read(p); wc={Path(x['file_name']).stem:x for x in data['images']}
    assert len(wc)==700 and sorted(x['id'] for x in data['categories'])==list(range(12))
    g=collections.defaultdict(list)
    if which=='A':
        ids={x['id']:k for k,x in wc.items()}
        for a in data['annotations']:
            if a.get('iscrowd',0):continue
            k=ids[a['image_id']]; x,y,w,h=a['bbox']; W,H=wc[k]['width'],wc[k]['height']
            b=np.clip([x/W,y/H,(x+w)/W,(y+h)/H],0,1).tolist()
            if b[2]>b[0] and b[3]>b[1]:g[k].append([*b,a['category_id']])
    return wc,g

def hosts(root):
    rr,fa,w=roots(root)
    sys.path[:0]=[str(rr/'rf2-a-to-f-20261216a/src'),str(root),str(rr/'r22-kiro-20261215'),str(fa/'src')]
    return rr,fa,w

def to_a(root,names):
    import clusters as c
    rr,fa,w=roots(root)
    pp=[rr/'r19-lf-e0-20261215a/inputs/A.json',rr/'r20-lgf-20261215a/R/A.json.gz',rr/'r20-lgf-20261215a/D/A.json.gz']
    bank={k:[] for k in names}; hashes={}
    nset=set(names)
    for i,p in enumerate(pp):
        hashes[p.name+':'+str(i)]=sha(p)
        assert hashes[p.name+':'+str(i)]==RAW_A[i], p
        d=read(p)
        if i==0:d=d['rows']
        assert len(d)==700 and nset<=d.keys()
        for k in names:
            rows=[Box(int(c0),(x,y,w,h),s) for c0,x,y,w,h,s in d[k] if s>=.001]
            assert all(valid_box(b) for b in rows)
            bank[k].append(c.nms(rows,.70))
        del d
    result={}
    for k,streams in bank.items():
        p=c.trace(streams,(2,4,4),verify=True)[0][:100]
        result[k]=(np.asarray([a.xyxy for a in p],np.float64).reshape(-1,4),np.asarray([a.category for a in p],np.int64))
    return result,hashes

def parent(root,dev):
    import torch
    rr,fa,w=hosts(root)
    for n,s in SOURCES.items():assert sha(fa/'src'/n)==s
    p=fa/'fa/final.pth'; assert sha(p)==CKSHA
    cfgpath=fa/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml';assert sha(cfgpath)==CFG
    import quality as q
    cfg=q.cfg(); net=cfg.model
    ch=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    assert ch['last_epoch']==49 and ch['ema']['updates']==17500
    net.load_state_dict(ch['ema']['module'],strict=True); del ch
    bb=net.backbone.to(dev).eval().requires_grad_(False)
    return bb

def image(root,f,dev):
    import torch
    p=root/'datasets/Train2000/visible'/f['file_name']
    assert Path(f['file_name']).name==f['file_name']
    with Image.open(p) as im:
        assert im.size==(f['width'],f['height']) and im.getexif().get(274,1)==1
        x=np.array(im.convert('RGB').resize((1280,1280),Image.Resampling.BILINEAR),copy=True)
    a=torch.as_tensor(x,device=dev).permute(2,0,1)[None].float()/255.
    return (a-a.new_tensor([.485,.456,.406]).view(1,3,1,1))/a.new_tensor([.229,.224,.225]).view(1,3,1,1)

def feature(bb,x,dev):
    import torch
    # no_grad, not inference_mode, so this tensor may be saved by trained heads
    with torch.no_grad(),torch.autocast('cuda',enabled=dev=='cuda',dtype=torch.bfloat16):
        out=bb(x)[0]
    assert out.shape==(1,256,160,160)
    return out.detach()

def select_input(p,f,dev):
    import torch
    import refiner as r
    xy,c=p
    w,h=f['width'],f['height']
    keep=np.all((xy[:r.SEATS,2:]-xy[:r.SEATS,:2])*np.array([w,h])>=r.MIN_SIDE,axis=1)
    ix=np.flatnonzero(keep)
    return torch.as_tensor(xy[ix],dtype=torch.float32,device=dev),torch.as_tensor(c[ix],dtype=torch.long,device=dev),ix

def init(device):
    import refiner as r
    import torch
    torch.manual_seed(r.SEED); t=r.Cascade(True).to(device)
    v=r.Cascade(False).to(device);v.load_state_dict(t.state_dict(),strict=True)
    return t,v
def gt(items,dev):
    import torch
    d=np.asarray(items,np.float32).reshape(-1,5)
    return torch.as_tensor(d[:,:4],dtype=torch.float32,device=dev),torch.as_tensor(d[:,4],dtype=torch.long,device=dev)
def one(head,p3,b,c,gbox,glabel,opt):
    import torch
    import refiner as r
    opt.zero_grad(set_to_none=True)
    z=head(p3,b)
    val,ns=r.objective(z,b,c,gbox,glabel)
    assert bool(torch.isfinite(val))
    val.backward()
    n=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(val.detach()),grad=float(n),positive=ns)

def smoke(root,out):
    t=time.monotonic()
    import torch,refiner as r
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.get_num_threads()==1
    r.synthetic()
    f,anns=splits(root,'A'); names=sorted(f)[:1]
    with np.load(out/'smoke-a.npz',allow_pickle=False) as z:
        assert z['stems'].tolist()==names
        bank={k:(z['boxes'][i],z['classes'][i]) for i,k in enumerate(names)}
    d=read(out/'smoke-a.json'); assert sha(out/'smoke-a.npz')==d['output_sha']
    hashes=d['hashes']
    bb=parent(root,'cpu')
    T,V=init('cpu')
    rec=[]
    opts=[torch.optim.AdamW(x.parameters(),lr=3e-4,weight_decay=1e-4) for x in (T,V)]
    for k in names:
        b,c,ix=select_input(bank[k],f[k],'cpu')
        assert len(b)>0
        p3=feature(bb,image(root,f[k],'cpu'),'cpu')
        q=[]; gbox,cl=gt(anns[k],'cpu')
        for h,o in zip((T,V),opts):
            with torch.no_grad():
                z=h(p3,b); outb,changed=r.select(z,b)
                if not rec:assert torch.equal(outb,b) and not changed.any()
            q.append(one(h,p3,b,c,gbox,cl,o))
        rec.append(dict(real_a_frame=k,proposal_rows=len(b),prototype=q,p3_shape=list(p3.shape),spatial_std=float(p3[:,:4].std())))
    assert all(any(z['prototype'][a]['grad']>0 and min(z['prototype'][a]['positive'])>0 for z in rec) for a in (0,1))
    assert all(p.grad is None for p in bb.parameters())
    emit(out/'cpu-smoke.json',dict(status='PASS',weighted_params=sum(p.numel() for p in T.parameters()),frames=rec,
         actual_loader=True,backbone_sha256=CKSHA,proposal_source_sha256=hashes,gpu_seconds=0,wall_s=time.monotonic()-t))
    print('CPU_SMOKE_PASS',json.dumps(rec),flush=True)

def approval(p):
    # No production guard, loader or queue stage in this preparation.
    if p is None:raise ValueError('Formal train/export require a separate approved plan')
    d=read(p)
    assert d['approved'] is True and d['scope']=='CAS-R:B700-only' and 0<d['gpu_deadline']-time.monotonic()<=1800
    assert os.environ.get('CAS_R_APPROVAL') in ('Sentinel_3a1a8dbe55508191952ff3fd1884036c','Sentinel_f786f6843a508191a51baeee4c774503')
    return d

def fit(root,out,p):
    assert os.environ.get('CAS_R_APPROVAL')=='Sentinel_3a1a8dbe55508191952ff3fd1884036c'
    import torch,refiner as r
    a=approval(p)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction((6<<30)/torch.cuda.get_device_properties(0).total_memory)
    src=out/'A-proposals.npz'
    assert sha(src)==a['a_bank_sha256']
    f,anns=splits(root,'A')
    with np.load(src,allow_pickle=False) as z:
        bank={k:(z['boxes'][i],z['classes'][i]) for i,k in enumerate(z['stems'].tolist())}
    assert set(bank)==set(f)
    bb=parent(root,'cuda')
    T,V=init('cuda')
    opts=[torch.optim.AdamW(x.parameters(),lr=3e-4,weight_decay=1e-4) for x in (T,V)]
    n=0; begin=time.monotonic(); totals=np.zeros((2,2),dtype=np.int64)
    for epoch in range(r.EPOCHS):
        order=sorted(f);random.Random(r.SEED+epoch).shuffle(order)
        for k in order:
            assert time.monotonic()<a['gpu_deadline']
            p3=feature(bb,image(root,f[k],'cuda'),'cuda')
            pxy,cls,ix=select_input(bank[k],f[k],'cuda')
            if not len(pxy):raise ValueError(f'empty A proposal file: {k}')
            gbox,cl=gt(anns[k],'cuda')
            for i,(head,opt) in enumerate(zip((T,V),opts)):
                v=one(head,p3,pxy,cls,gbox,cl,opt)
                totals[i]+=v['positive']
            n+=1
            if n==1:steady=time.monotonic()
            if n==32:
                rem=1.2*(time.monotonic()-steady)/31*(700-n+700)+45
                decision=rem<a['gpu_deadline']-time.monotonic() and torch.cuda.max_memory_reserved()<=6<<30
                emit(out/'train-admission.json',dict(passed=decision,step=n,projected=rem,positives=totals.tolist()))
                assert decision and bool((totals>0).all())
            assert torch.cuda.max_memory_reserved()<=6<<30
    assert n==700 and all(p.grad is None for p in bb.parameters())
    torch.save(dict(T=T.state_dict(),V=V.state_dict(),parent=CKSHA,steps=n),out/'endpoints.pt')
    emit(out/'fit.json',dict(updates=n,relative_resource_s=time.monotonic()-begin,positives=totals.tolist(),checkpoint_sha=sha(out/'endpoints.pt')))

def smoke_a(root,out):
    import importlib.metadata
    assert np.__version__=='1.26.4' and importlib.metadata.version('ensemble-boxes')=='1.0.11'
    f,_=splits(root,'A')
    names=sorted(f)[:1]
    bank,h=to_a(root,names)
    np.savez_compressed(out/'smoke-a.npz',stems=np.array(names),boxes=np.stack([bank[k][0] for k in names]),classes=np.stack([bank[k][1] for k in names]))
    emit(out/'smoke-a.json',dict(hashes=h,output_sha=sha(out/'smoke-a.npz'),numpy=np.__version__,ensemble_boxes=importlib.metadata.version('ensemble-boxes')))

def bank_a(root,out):
    import importlib.metadata
    assert np.__version__=='1.26.4' and importlib.metadata.version('ensemble-boxes')=='1.0.11'
    f,_=splits(root,'A'); b,_=splits(root,'B')
    sc=root/'runs/val/mmd-r4a-scene-reviewed.json';assert sha(sc)==SCENE_SHA
    g=read(sc)['scene_groups']; ascenes={g[k] for k in f}; bscenes={g[k] for k in b}
    assert not (set(f)&set(b) or ascenes&bscenes) and (len(ascenes),len(bscenes))==(318,290)
    names=sorted(f); bank,hashes=to_a(root,names)
    assert all(len(bank[k][0])==100 and len(bank[k][1])==100 for k in names)
    np.savez_compressed(out/'A-proposals.npz',stems=np.array(names),boxes=np.stack([bank[k][0] for k in names]),classes=np.stack([bank[k][1] for k in names]))
    emit(out/'bank-a.json',dict(images=len(names),scenes={'A':len(ascenes),'B':len(bscenes),'overlap':0},scene_sha=SCENE_SHA,hashes=hashes,output_sha=sha(out/'A-proposals.npz')))

def inherited_w0(z):
    # Historical canonical rows are recorded as center xywh, so validate in
    # its authoritative format before deriving corners. No coordinate changes.
    raw=np.asarray(z['boxes'],dtype=np.float64).reshape(700,100,4)
    assert bool((np.isfinite(raw)&(raw>=0)&(raw<=1)).all()) and bool((raw[...,2:]>0).all())
    base=xyxy(raw)
    assert bool((base[...,2:]>base[...,:2]).all())
    bad=np.argwhere(((base<0.)|(base>1.)).any(-1))
    # The already sealed W0 has this exact right edge and no other excursion.
    assert bad.tolist()==[[2,31]]
    assert base[2,31].tolist()==[0.2446226328611374,0.14923320710659027,
                                 1.0000001192092896,0.7652571201324463]
    assert base[2,31,2]==float(np.nextafter(np.float32(1),np.float32(2)))
    return base

def apply_selected(target,ix,b,x,ok):
    import torch,refiner as r
    # This is an export guard, not a geometry repair. Changed rows remain
    # strictly in range. Unselected W0 rows never pass through FP32 writing.
    assert ok.dtype==torch.bool and tuple(ok.shape)==(len(ix),) and x.shape==b.shape==(len(ix),4)
    assert bool(r.legal(x[ok]).all()) and torch.equal(x[~ok],b[~ok])
    keep=ok.cpu().numpy()
    rows=ix[keep]
    target[rows]=x[ok].cpu().numpy()
    return len(rows)

def export_b(root,out,p):
    import torch,refiner as r
    a=approval(p)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction((6<<30)/torch.cuda.get_device_properties(0).total_memory)
    rr,fa,w=roots(root);assert sha(w)==WSHA
    assert sha(out/'endpoints.pt')==read(out/'fit.json')['checkpoint_sha']
    with np.load(w,allow_pickle=False) as z:
        base=inherited_w0(z)
        cls=np.asarray(z['cls']).reshape(700,100); names=z['stems'].tolist()
        score=z['confidence'].astype(np.float64).ravel(); dims=z['dims']
    f,_=splits(root,'B');assert set(f)==set(names) and len(names)==len(set(names))==700
    assert np.array_equal(dims,[[f[k]['width'],f[k]['height']] for k in names])
    bb=parent(root,'cuda')
    T,V=init('cuda')
    ck=torch.load(out/'endpoints.pt',weights_only=True,map_location='cpu')
    assert ck['parent']==CKSHA and ck['steps']==700
    for key,m in zip(('T','V'),(T,V)):m.load_state_dict(ck[key],strict=True);m.eval()
    pred={key:base.copy() for key in ('T','V')}
    active={key:0 for key in pred};begin=time.monotonic()
    with torch.no_grad():
        for i,k in enumerate(names):
            assert time.monotonic()<a['gpu_deadline']
            b,c,ix=select_input((base[i],cls[i]),f[k],'cuda')
            if len(b):
                h=feature(bb,image(root,f[k],'cuda'),'cuda')
                for key,m in zip(('T','V'),(T,V)):
                    x,ok=r.select(m(h,b),b)
                    active[key]+=apply_selected(pred[key][i],ix,b,x,ok)
            assert torch.cuda.max_memory_reserved()<=6<<30
    np.savez_compressed(out/'b-coords.npz',stems=np.array(names),base=base.reshape(-1,4),T=pred['T'].reshape(-1,4),V=pred['V'].reshape(-1,4),classes=cls.ravel(),scores=score)
    emit(out/'export.json',dict(images=700,updated=active,seconds=time.monotonic()-begin,output_sha=sha(out/'b-coords.npz'),checkpoint_sha=sha(out/'endpoints.pt')))

def xyxy(raw):
    a=np.asarray(raw,dtype=np.float64)
    return np.concatenate((a[...,:2]-a[...,2:]/2,a[...,:2]+a[...,2:]/2),axis=-1)

def score(root,out):
    assert np.__version__=='1.26.4' and importlib.metadata.version('ensemble-boxes')=='1.0.11'
    rr,_,w=roots(root)
    for name,digest in HISTORY.items():assert sha(rr/name)==digest,name
    assert sha(out/'b-coords.npz')==read(out/'export.json')['output_sha']
    p=rr/'r28-k-local-response-20261216';sys.path.insert(0,str(p))
    import r28 as T
    P=T.P;P.HERE=out
    assert sha(w)==WSHA and sha(p/'matches.npz')=='9e5b39ff2bd3b1840f92f4ebc85efd3b063d8ef823149cbf235f57975a2a8861'
    d=P.R.initialize();gt,gc,ix=T.gt_index(d)
    z=np.load(out/'b-coords.npz',allow_pickle=False)
    old=np.asarray([v.ref.xyxy for v in d.rows])
    assert np.array_equal(z['base'],old) and z['stems'].tolist()==d.stems
    assert np.array_equal(z['classes'],d.cls) and np.array_equal(z['scores'],d.s)
    with np.load(p/'matches.npz',allow_pickle=False) as z0: mat=z0['W0']
    assert mat.shape==(len(gt),10) and abs(d.ref_ap[0,0]-43.30130565)<1e-6
    r={'W0':d.ref_ap[:606]}; risk={}
    maps={'W0':mat};envelopes={}
    for key in ('T','V'):
        bb=z[key];assert bb.shape==old.shape
        edited=(bb!=old).any(1)
        assert P.legal(bb[edited]).all()
        a0,mp,env,audit=P.score(d,bb,gt,ix);a=a0.mean(0)
        r[key]=np.c_[a.mean(1),a]; maps[key]=mp;envelopes[key]=env
        risk[key]=dict(edited=int(edited.sum()),per_class_pp=audit['per_class'].tolist(),
            thresholds=[dict(threshold=t*5+50,rescued=int(((mat[:,t]<0)&(mp[:,t]>=0)).sum()),
               damaged=int(((mat[:,t]>=0)&(mp[:,t]<0)).sum()),baseline_hit=int((mat[:,t]>=0).sum())) for t in range(10)])
    d0=r['T']-r['W0'];dv=r['T']-r['V']
    comp={'T-W0':P.paired_summary(d0),'T-V':P.paired_summary(dv),'V-W0':P.paired_summary(r['V']-r['W0'])}
    checks=dict(T_W0_point=bool(d0[0,0]>=.20),T_V_point=bool(dv[0,0]>=.10),
                T_W0_lower=bool(comp['T-W0']['ci95'][0][0]>0),T_V_lower=bool(comp['T-V']['ci95'][0][0]>0),
                positive_folds=bool((d0[601:606,0]>0).sum()>=4))
    np.savez_compressed(out/'match-and-envelope.npz',**{'matches_'+k:v for k,v in maps.items()},**{'envelope_'+k:v for k,v in envelopes.items()})
    P.emit('result.json',dict(metric_order=['mAP50-95',*[f'AP{i}' for i in range(50,100,5)]],
              comparisons=comp,ap={k:v[0] for k,v in r.items()},checks=checks,risk=risk,passed=all(checks.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('smoke-input','smoke','prepare','train','export','score'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--approval',type=Path)
    a=p.parse_args();assert a.out.is_dir() and a.root.is_absolute() and Path.cwd()==a.root
    rr,_,_=hosts(a.root)
    if a.stage in ('smoke-input','prepare'):
        for name,digest in HISTORY.items():
            if name.startswith('rf2-'): assert sha(rr/name)==digest,name
    if a.stage in ('smoke-input','smoke','prepare','score'):
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    {'smoke-input':lambda:smoke_a(a.root,a.out),'smoke':lambda:smoke(a.root,a.out),'prepare':lambda:bank_a(a.root,a.out),'train':lambda:fit(a.root,a.out,a.approval),
     'export':lambda:export_b(a.root,a.out,a.approval),'score':lambda:score(a.root,a.out)}[a.stage]()
