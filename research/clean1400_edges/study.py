"""CPU prepare and score; optional separate, owner-approved locked GPU cache export."""
import argparse,fcntl,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from edge import PLANS, SIZE, GRID, BINS, SEED, items_B,query_rows,read_pinned,coordinates,gather,decode,digest
from placebo import placebo

PLAN='320-original-RGB-1.5x-20261219'
F='runs/research/align_next_p1_corrected_20261209/source/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035'
V='6b82b8519e2100c24f74ab8c6c8295c0772ac5ad39eb25f1aa8e17c463a1f3fc'
W='weights/pretrained/deimv2/deimv2_dinov3_x_coco.safetensors'
WH='c15e1860118e6841f8f803219507dbfb630c2aa0164ab723c339b94e554bae7f'
E='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
TRUTH=('runs/val/mmd-r9b/joint-v1/truth.json.gz','3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d')
D=384
LOCK='runs/ops/mmd-next-stage-20261209.gpu.lock'
ALLOW_READ_H_GT='NO_H600_MODEL_TUNING_FIXED_SCORE_ONLY'

def atomic(p,payload):
    z=p.with_suffix(p.suffix+'.tmp')
    with z.open('x') as f:
        json.dump(payload,f,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    z.replace(p)

def check(f,h):
    if digest(f)!=h:raise ValueError('pinned bytes differ: '+str(f))
    return f

def prep(root,out):
    t=time.monotonic()
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    b,bc=items_B(root);_,h,hc=query_rows(root)
    if {v['stem'] for v in b}&{v['stem'] for v in h}:raise ValueError('B700/H600 image overlap')
    atomic(out/'B.json',b);atomic(out/'H-query.json',h)
    atomic(out/'freeze.json',dict(protocol=PLAN,B=digest(out/'B.json'),H=digest(out/'H-query.json'),truth_unopened=True,
           input_sources=PLANS,code={p.name:digest(p) for p in (Path(__file__).resolve(),Path(__file__).with_name('edge.py'),Path(__file__).with_name('placebo.py'))},
           B_account=dict(bc),H_account=dict(hc),preparation_cpu_s=time.process_time(),wall_s=time.monotonic()-t))
    print(json.loads((out/'freeze.json').read_bytes()),flush=True)

def cache_plan(out):
    m=json.loads((out/'freeze.json').read_bytes())
    if m['protocol']!=PLAN or not m['truth_unopened'] or m['input_sources']!={k:list(v) for k,v in PLANS.items()}:
        raise ValueError('not the frozen target/slot table')
    for k in ('edge.py','study.py','placebo.py'):check(Path(__file__).resolve().parent/k,m['code'][k])
    return [json.loads(check(out/name,m[k]).read_bytes())
            for name,k in [('B.json','B'),('H-query.json','H')]]

def sealed_extract(root,out,permit):
    # No GPU entry outside the separately authorized, systemd/pinned original lock.
    fd=int(os.environ.get('MMD_GPU_LOCK_FD','-1'))
    if fd<0 or not os.environ.get('INVOCATION_ID') or os.environ.get('CUDA_VISIBLE_DEVICES')!='0':
        raise ValueError('no isolated assigned/held CUDA task')
    p=json.loads(permit.read_bytes())
    if not (p.get('scope')==PLAN and p.get('approved_gpu') is True and isinstance(p.get('owner_approval'),str)
        and p.get('freeze_sha256')==digest(out/'freeze.json') and os.path.samestat(os.fstat(fd),os.stat(root/LOCK))):
        raise ValueError('missing owner scope/manifest/GPU lock binding')
    if p['gpu_seconds']<=0 or p['gpu_seconds']>1200:raise ValueError('outside requested hard GPU envelope')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=float(os.environ['MMD_STAGE_DEADLINE_MONO'])
    if not (0<deadline-time.monotonic()<=p['gpu_seconds']):raise ValueError('GPU lock deadline not scoped')
    from PIL import Image
    import torch
    from safetensors import safe_open
    src=root/F/'engine/backbone'
    check(src/'dinov3/vision_transformer.py',V);check(root/W,WH)
    sys.path.insert(0,str(src))
    from dinov3.vision_transformer import DinoVisionTransformer
    items=[r for b in cache_plan(out) for r in b]
    with (out/'feature-started').open('x') as f:f.write(digest(permit)+'\n')
    trunk=DinoVisionTransformer(name='dinov3_vits16plus')
    prefix='backbone.dinov3.'
    with safe_open(str(root/W),framework='pt',device='cpu') as f:
        trunk.load_state_dict({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)},strict=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    trunk.eval().requires_grad_(False).cuda()
    torch.cuda.reset_peak_memory_stats()
    mean=torch.tensor([.485,.456,.406],device='cuda');std=torch.tensor([.229,.224,.225],device='cuda')
    tmp=out/'strips.partial.npy'
    z=np.lib.format.open_memmap(tmp,'w+',dtype=np.float16,shape=(len(items),4,12*D))
    source={};last=None
    raw_root=root/'datasets/Train2000/visible'
    t=time.monotonic()
    for i in range(0,len(items),4):
        if time.monotonic()+5>=deadline:raise TimeoutError('approved GPU lease')
        batch=items[i:i+4]; pix=[]
        for r in batch:
            n=r['filename'];f=raw_root/n
            if Path(n).name!=n or f.stem!=r['stem']:raise ValueError('image/row correspondence changed')
            if n!=last:
                h=source.get(n)
                if h is None:source[n]=h=digest(f)
                if r.get('rgb_sha',h)!=h:raise ValueError('wrong original source RGB')
                with Image.open(f) as im:
                    if im.size!=tuple(r['wh']):raise ValueError('wrong original source dimensions')
                    im2=im.convert('RGB')
                last=n
            pix.append(np.asarray(im2.crop(r['crop']).resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            a=torch.from_numpy(np.stack(pix)).to('cuda').float()/255
            patch=trunk.patch_embed(((a-mean)/std).permute(0,3,1,2).contiguous())
            n,gh,gw,dd=patch.shape
            if (gh,gw,dd)!=(GRID,GRID,D):raise ValueError('wrong DINO space')
            tok=torch.cat(((trunk.cls_token+0*trunk.mask_token).expand(n,-1,-1),trunk.storage_tokens.expand(n,-1,-1),patch.flatten(1,2)),dim=1)
            rope=trunk.rope_embed(H=gh,W=gw) if trunk.rope_embed is not None else None
            for block in trunk.blocks:tok=block(tok,rope)
            raw=trunk.norm(tok)[:,trunk.n_storage_tokens+1:].reshape(n,gh,gw,D).float().cpu().numpy()
        for j,r in enumerate(batch):
            uv,mask=coordinates(r['xyxy'],r['crop'])
            if mask.tolist()!=r['visible']:raise ValueError('geometry record changed')
            z[i+j]=gather(raw[j],uv,mask).astype(np.float16)
        if torch.cuda.max_memory_reserved()>4*(1<<30):raise MemoryError('authorized CUDA reserved ceiling')
        if i+4==32:
            spent=time.monotonic()-t
            admission=dict(spent_s=spent,forecast_remaining_s=1.2*spent*(len(items)-32)/32,remaining_s=deadline-time.monotonic(),
                           counted_crops=32,reserved_bytes=torch.cuda.max_memory_reserved())
            atomic(out/'gpu32.json',admission)
            if admission['forecast_remaining_s']>=admission['remaining_s'] or admission['reserved_bytes']>4*(1<<30):
                raise TimeoutError('first32 does not fit existing fixed speculation budget')
    z.flush();del z;tmp.replace(out/'strips.npy')
    with (out/'strips.npy').open('rb') as f:os.fsync(f.fileno())
    atomic(out/'feature.json',dict(exit_code=0,freeze_sha256=digest(out/'freeze.json'),descriptor_sha256=digest(out/'strips.npy'),
        rows=len(items),images=len(source),rgb_files_sha256=source,vision=V,weights=WH,representation='20x20 last norm BF16 / strip FP16',
        gpu_reserved=torch.cuda.max_memory_reserved()))

def probability(x,w):
    z=x@w[:-1]+w[-1];z-=z.max(axis=1,keepdims=True)
    e=np.exp(z);return e/e.sum(axis=1,keepdims=True)

def model(x,y,axis):
    x=x.astype('float32')/np.float32(np.sqrt(x.shape[1]));y=np.asarray(y,dtype=np.int64)
    w=np.zeros((x.shape[1]+1,9),dtype=np.float32)
    m=np.zeros_like(w);v=np.zeros_like(w)
    rng=np.random.default_rng(SEED+axis);n=0
    for _ in range(10):
        q=rng.permutation(len(y))
        for i in range(0,len(q),64):
            ix=q[i:i+64];q0=x[ix];p=probability(q0,w)
            p[np.arange(len(ix)),y[ix]]-=1
            g=np.vstack((q0.T@p,p.sum(0)))/len(ix)
            n+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
            w-=.003*(m/(1-.9**n))/(np.sqrt(v/(1-.999**n))+1e-8)
    if not np.isfinite(w).all():raise ValueError('nonfinite shared head')
    return w

def matched(boxes,truth,threshold,iou):
    hits=set()
    for s,rows in boxes.items():
        gt=truth[s];taken=set()
        for r in rows:
            ss=[(iou(r.xyxy,u.xyxy),k) for k,u in enumerate(gt) if u.category==r.category and k not in taken]
            if ss:
                v,k=max(ss,key=lambda p:(p[0],-p[1]))
                if v>=threshold:hits.add((s,k));taken.add(k)
    return hits

def score(root,out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('score/fit must be CPU only')
    check(root/'e05_competition_eval.py',E)
    from e05_competition_eval import Box,valid_box,score_competition,IOU_THRESHOLDS,iou
    import gzip
    b,h=cache_plan(out)
    f=json.loads((out/'feature.json').read_bytes())
    if (f['exit_code'] or f['freeze_sha256']!=digest(out/'freeze.json') or f['vision']!=V or f['weights']!=WH):
        raise ValueError('unproved frozen feature bank')
    arr=np.load(check(out/'strips.npy',f['descriptor_sha256']),mmap_mode='r',allow_pickle=False)
    if arr.shape!=(len(b)+len(h),4,12*D) or arr.dtype!=np.float16:raise ValueError('descriptor shape changed')
    with (out/'score-started').open('x') as marker:marker.write(f['descriptor_sha256']+'\n')
    m=np.array([r['visible'] for r in b],bool)
    y=np.array([r['buckets'] for r in b],dtype=np.int64)
    prop=np.zeros((len(h),4),dtype=np.float64);heads=[]
    for ax in (0,1):
        ids=(ax,ax+2)
        features=arr[:len(b),ids].reshape(-1,12*D)
        mask=m[:,ids].reshape(-1);labels=y[:,ids].reshape(-1)
        w=model(features[mask],labels[mask],ax);heads.append(w)
        q=arr[len(b):,ids].reshape(-1,12*D).astype(np.float32)/np.float32(np.sqrt(12*D))
        prop[:,ids]=(probability(q,w)@BINS).reshape(-1,2)
    tmp=out/'B-heads.part.npz';np.savez_compressed(tmp,heads=np.stack(heads));tmp.replace(out/'B-heads.npz')
    s0=read_pinned(root,'H')
    truth_action,placebo_action,perm=placebo(h,prop)
    if any(decode(r,a)!=decode(r,b) for r,a,b in zip(h,prop,truth_action)):
        raise ValueError('placebo helper changed actual visual arm coordinates')
    labs={}
    for name,q in [('EDGE',truth_action),('PERM',placebo_action)]:
        alt={s:[list(x) for x in rows] for s,rows in s0.items()}
        edits={}
        for r,action in zip(h,q):
            xyz=decode(r,action)
            if xyz is None:continue
            row=alt[r['stem']][r['ordinal']]
            if row[0]!=r['c']:raise ValueError('H600 row changed')
            row[1:5]=xyz
            edits.setdefault(r['stem'],[]).append(r['ordinal'])
        for k,rr in alt.items():
            if [(r[0],r[5]) for r in rr]!=[(r[0],r[5]) for r in s0[k]]:raise ValueError('class/score/seat order changed')
        dst=out/(name+'-geometry.json.gz')
        tmp=out/(name+'-geometry.partial.gz')
        with gzip.open(tmp,'wt') as fo:json.dump(alt,fo,allow_nan=False,separators=(',',':'))
        tmp.replace(dst)
        with gzip.open(dst,'rt') as fo:
            if json.load(fo)!=alt:raise ValueError('action archive round-trip')
        labs[name]=(alt,edits,digest(dst))
    if labs['EDGE'][1]!=labs['PERM'][1]:raise ValueError('placebo changed true treatment coverage')
    atomic(out/'actions.json',dict(predictions={k:v[2] for k,v in labs.items()},weights_sha=digest(out/'B-heads.npz'),
       score_control='original Clean S0',actions_rows=sum(map(len,labs['EDGE'][1].values())),
       actions_images=len(labs['EDGE'][1]),permutation=perm,no_H600_fit=True,no_test_read=True))
    # The first entry to H labels is after proposals, model and action sheets seal.
    with gzip.open(check(root/TRUTH[0],TRUTH[1]),'rt') as tf:
        gt=json.load(tf)['truth']
    if len(gt)!=600 or set(gt)!=set(s0) or sum(map(len,gt.values()))!=4028:
        raise ValueError('H600 label coverage')
    boxes=lambda bank:{k:[Box(int(r[0]),tuple(map(float,r[1:5])),float(r[5])) for r in v] for k,v in bank.items()}
    g=boxes(gt)
    banks={'REF':boxes(s0),**{k:boxes(v[0]) for k,v in labs.items()}}
    if not all(valid_box(r) for p in banks.values() for rows in p.values() for r in rows):
        raise ValueError('illegal revised box')
    s={k:score_competition(g,p) for k,p in banks.items()}
    if abs(s['REF']['mAP50-95']-.604805634701648)>1e-9:raise ValueError('REF AP parity')
    rows={}
    for th in IOU_THRESHOLDS:
        a=matched(banks['REF'],g,th,iou)
        q={k:matched(p,g,th,iou) for k,p in banks.items() if k!='REF'}
        rows[f'{th:.2f}']={k:dict(rescued=len(v-a),damaged=len(a-v)) for k,v in q.items()}
    atomic(out/'result.json',dict(exit_code=0,status='COMPLETED',scope=ALLOW_READ_H_GT,scores=s,matching=rows,
       actions_sha=digest(out/'actions.json'),training='B700 only',no_Test1000=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','extract','score'))
    p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--permit',type=Path)
    a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
    sys.path.insert(0,str(root))
    if a.mode=='extract':
        if not a.permit or not a.permit.is_file():raise SystemExit('requires separate explicit GPU authorization/lock')
        sealed_extract(root,out,a.permit)
    else:
        {'prepare':prep,'score':score}[a.mode](root,out)
