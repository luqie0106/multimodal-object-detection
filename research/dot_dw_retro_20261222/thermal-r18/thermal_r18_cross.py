"""Independent frozen R18 thermal detector vs same-weight mismatch and COCO RGB.
No camera calibration, training, GPU, H600 labels, or Test1000.
"""
import collections,gzip,hashlib,json,os,resource,sys,time
from pathlib import Path
import numpy as np
R=Path('/home/luqie/projects/mmd');H=Path(__file__).resolve().parent
MAP={'person':0,'car':6,'bicycle':5}
MODES={'T':'thermal','S':'thermal','O':'visible'}
DS=R/'datasets/Train2000'; MODE=sys.argv[1] if len(sys.argv)==2 else None; FULL=MODE in ('full','score-full'); SCORE_ONLY=MODE in ('score','score-full','score-cross'); CROSS=MODE in ('cross','score-cross')
if CROSS:MODES.update(V='thermal',I='visible')
if not SCORE_ONLY:
    import torch
    from PIL import Image
    from transformers import RTDetrForObjectDetection,RTDetrImageProcessor
assert Path.cwd()==R and os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.getenv('HF_HUB_OFFLINE')=='1' and os.getenv('TRANSFORMERS_OFFLINE')=='1'
assert MODE in ('probe','full','cold','score','score-full','cross','score-cross')
assert str(H).startswith(str(Path.home()/'.local/share/mmd-q-ssd-20261221/d-thermal-r18-20261222'))
if not SCORE_ONLY:torch.set_num_threads(2);torch.set_num_interop_threads(1)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,x,g=False):
    z=json.dumps(x,allow_nan=False,separators=(',',':')).encode()
    if g:z=gzip.compress(z,1,mtime=0)
    t=p.with_name('.'+p.name+'.pending-'+str(os.getpid()))
    with t.open('xb') as f:f.write(z);f.flush();os.fsync(f.fileno())
    os.link(t,p);t.unlink()
    return sha(p)
def build(k,pin):
    path=H/k
    assert sha(path/'model.safetensors')==pin
    p=RTDetrImageProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    m,load=RTDetrForObjectDetection.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True,output_loading_info=True)
    assert not any(load.get(x) for x in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),load
    assert m.config.num_queries==300 and m.config.model_type=='rt_detr' and not torch.cuda.is_initialized()
    labels={int(i):MAP.get(str(n).lower()) for i,n in m.config.id2label.items()}
    assert sorted([x for x in labels.values() if x is not None])==sorted(MAP.values())
    return m.eval(),p,labels
PIN_T='4a8980111e7d5fe6cf8d3d7359afd3e427b7e4a7bf805fd6996682de756c09f8'
PIN_O='fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093'
models={} if SCORE_ONLY else {'thermal':build('thermal',PIN_T),'visible':build('visible',PIN_O)}
mdata=json.loads((H/'b700-image-only.json').read_bytes());S=mdata['scenes']
imgs=sorted(mdata['images'],key=lambda x:hashlib.sha256(('46|'+str(x['file_name'])).encode()).digest())
groups=set();sample=[]
for x in imgs:
    g=str(S[Path(x['file_name']).stem])
    if g not in groups:sample.append(x);groups.add(g)
need=2 if MODE=='cold' else 96
assert len(sample)>=96 and len(imgs)==700
roster=imgs if FULL else sample[:need]
bank={k:{} for k in MODES}
o=H/('b700-cross96' if CROSS else ('b700-full' if FULL else ('b700-cold' if MODE=='cold' else 'b700-independent96')))
if SCORE_ONLY:
    raw=o/'native-noGT.json.gz'; seal=json.loads((o/'pre-label-seal.json').read_bytes()); infer_meta=json.loads((o/'inference-cpu.json').read_bytes())
    sn=sha(raw); assert seal==dict(sha=sn,rows=len(roster),labels_read=False,mode='cross' if CROSS else ('full' if FULL else 'probe'))
    assert infer_meta['native_sha']==sn and not (o/'aggregate.json').exists()
    with gzip.open(raw,'rt') as f:d=json.load(f)
    bank={k:{int(i):y for i,y in d[k].items()} for k in MODES}
    assert all(set(bank[k])=={x['id'] for x in roster} for k in MODES)
else:o.mkdir(mode=0o700,exist_ok=False)
if FULL and not SCORE_ONLY:
    old=H/'b700-independent96';raw=old/'native-noGT.json.gz'
    seal=json.loads((old/'pre-label-seal.json').read_bytes())
    assert seal['sha']==sha(raw) and seal['labels_read'] is False and seal['mode']=='probe' and seal['rows']==96
    with gzip.open(raw,'rt') as f:d=json.load(f)
    bank={k:{int(i):y for i,y in d[k].items()} for k in MODES}
    assert all(set(bank[k])=={x['id'] for x in sample[:96]} for k in MODES)
if CROSS and not SCORE_ONLY:
    base=H/'b700-independent96'; pr=base/'native-noGT.json.gz'; seal=json.loads((base/'pre-label-seal.json').read_bytes())
    assert seal==dict(sha=sha(pr),rows=96,labels_read=False,mode='probe')
    with gzip.open(pr,'rt') as f:prior=json.load(f)
    assert set(prior)=={'T','S','O'}
    for k,raw_rows in prior.items():bank[k]={int(i):v for i,v in raw_rows.items()}
    assert all(set(bank[k])=={x['id'] for x in roster} for k in prior)
fresh=('V','I') if CROSS else tuple(MODES)
todo=[x for x in roster if x['id'] not in bank[fresh[0]]]
def source(row,k):
    b=DS/('visible' if k in ('O','V') else 'infrared')/row['file_name']
    with Image.open(b) as x:
        assert x.size==(row['width'],row['height'])
        if k=='O':return x.convert('RGB')
        ir=np.asarray(x.convert('L'))
        if k=='S':ir=np.roll(ir,ir.shape[1]//2,axis=1)
        return Image.fromarray(ir).convert('RGB')
def one(k,rs):
    m,p,lab=models[MODES[k]]; im=[source(r,k) for r in rs];out=m(**p(images=im,return_tensors='pt'))
    assert out.pred_boxes.shape==(len(rs),300,4) and torch.isfinite(out.logits).all() and torch.isfinite(out.pred_boxes).all()
    res=p.post_process_object_detection(out,threshold=.001,target_sizes=torch.tensor([[r['height'],r['width']] for r in rs]))
    for r,v in zip(rs,res,strict=True):
        W,H0=r['width'],r['height'];z=[]
        for s,c,b in zip(v['scores'].tolist(),v['labels'].tolist(),v['boxes'].tolist(),strict=True):
            i=lab[int(c)]
            if i is None:continue
            a,d,e,f=b; a=max(0.,min(1.,a/W));e=max(0.,min(1.,e/W));d=max(0.,min(1.,d/H0));f=max(0.,min(1.,f/H0))
            if a<e and d<f:z.append([i,a,d,e,f,s])
        assert len(z)<=300
        bank[k][r['id']]=z
start=time.monotonic()
if not SCORE_ONLY:
    timings={k:[] for k in fresh}
    with torch.inference_mode():
        for i in range(0,len(todo),2):
            rs=todo[i:i+2]
            for k in fresh:
                t=time.monotonic();one(k,rs);timings[k].append(time.monotonic()-t)
            if i==0:print('actual CPU first pair',[(k,len(bank[k][rs[0]['id']]),timings[k][-1]) for k in fresh],flush=True)
            if (i+2)%32==0:print('CPU images',i+2,flush=True)
    assert not torch.cuda.is_initialized()
    assert all(set(bank[k])=={x['id'] for x in roster} for k in MODES)
    sn=write(o/'native-noGT.json.gz',bank,True)
    infer_meta=dict(native_sha=sn, newly_inferred_images=len(todo),per_2_images_s={k:float(np.median(v)) for k,v in timings.items()},
                   inference_seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    write(o/'inference-cpu.json',infer_meta)
    write(o/'pre-label-seal.json',dict(sha=sn,rows=len(roster),labels_read=False,mode=MODE))
    if MODE=='cold':sys.exit(0)
# Decode target annotations strictly after the native bank has been sealed.
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source'));import census,train_ledger
B=census.load('B');assert {x['id'] for x in B['images']}=={x['id'] for x in imgs}
train=json.loads(train_ledger.exact(R/'runs/data/mmd-r11-coco/train.json',train_ledger.TRAIN_SHA));le,_=train_ledger.ledger(census,train)
def key(z):return int(z['category_id']),*map(float,z['bbox'])
anno=collections.defaultdict(list)
for a in B['annotations']:
    if not a['iscrowd'] and a['category_id'] in MAP.values():anno[a['image_id']].append(a)
TH=(.5,.75,.85,.90,.95)
res=[]
for im in roster:
    no=im['id']; name=Path(im['file_name']).stem;g0=anno[no]
    if not g0:continue
    h0=le[name]; hard={key(h0['annotations'][i]) for i in h0['hard_indices']}
    b=np.asarray([z['bbox'] for z in g0],dtype='f').reshape(-1,4);b[:,2:]+=b[:,:2];b/=np.asarray([im['width'],im['height']]*2)
    ci=np.asarray([int(a['category_id']) for a in g0]);pairs={}
    for k in MODES:
        pp=np.asarray(bank[k][no],dtype='f').reshape(-1,6)
        vv=census.iou(b,pp[:,1:5]);v=np.max(vv,axis=1,initial=0);v2=np.max(vv*(ci[:,None]==pp[None,:,0]),axis=1,initial=0)
        pairs[k]=(v,v2)
    for i,r in enumerate(g0):
        s=str(S[name]);small=r['bbox'][2]*r['bbox'][3]*(1024/max(im['width'],im['height']))**2<32**2
        res.append((s,int(r['category_id']),key(r) in hard,small,{k:list(map(float,[v[0][i],v[1][i]])) for k,v in pairs.items()}))
dur=time.monotonic()-start
def sub(rows):
    metrics=dict(GT=len(rows),scenes=len({v[0] for v in rows}),thresholds={})
    for th in TH:
        m=metrics['thresholds'][str(th)]={}
        for j,kind in ((0,'any_class'),(1,'same_class')):
            k=m[kind]={a:sum(r[-1][a][j]>=th for r in rows) for a in MODES}
            only=[r for r in rows if r[-1]['T'][j]>=th and r[-1]['S'][j]<th and r[-1]['O'][j]<th]
            if CROSS:
                pop=lambda z:dict(count=len(z),scenes=len({r[0] for r in z}),by_class=dict(collections.Counter(r[1] for r in z)))
                for other in ('V','I','S','O'):
                    k['T_vs_'+other]=dict(gain=pop([r for r in rows if r[-1]['T'][j]>=th>r[-1][other][j]]),
                                         loss=pop([r for r in rows if r[-1][other][j]>=th>r[-1]['T'][j]]))
                k['T_only_vs_all']=pop([r for r in rows if r[-1]['T'][j]>=th and all(r[-1][x][j]<th for x in ('S','O','V','I'))])
            k.update(T_only_vs_both=len(only),exclusive_scene_count=len({r[0] for r in only}),
                exclusive_by_class=dict(collections.Counter(r[1] for r in only)))
    return metrics
z=dict(outcome='PUBLIC_R18_THERMAL_BLIND_B700_AUDIT',count=len(roster),newly_inferred_images=infer_meta['newly_inferred_images'],independent_scene_sample=not FULL,cross_modal_controls=CROSS,
        study_arms={'T':'thermal/true IR','S':'thermal/displaced IR','O':'optical/true RGB',**({'V':'thermal/visible grayscale','I':'optical/true IR'} if CROSS else {})},
        scenes_with_images=len({str(S[Path(x['file_name']).stem]) for x in roster}),
        models=dict(thermal=PIN_T,visible=PIN_O),cohort_filter='exact classes person/car/bicycle; any-class geometry refers only to native detections retained under this map',
        native_rows={k:sum(map(len,v.values())) for k,v in bank.items()},native_sha=sn,
        subsets={'mapped_all':sub(res),'mapped_old169':sub([r for r in res if r[2]]),'mapped_small':sub([r for r in res if r[3]])},
        per_2_images_s=infer_meta['per_2_images_s'],inference_seconds=infer_meta['inference_seconds'],phase_seconds=dur,
        inference_peak_rss_mib=infer_meta['peak_rss_mib'],phase_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cpu_only=True,test1000=False)
print('aggregate',write(o/'aggregate.json',z),flush=True)
