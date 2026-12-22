"""Read sealed thermal R18 B96 native banks on fixed rank-50 and full native budgets."""
from pathlib import Path
from collections import Counter, defaultdict
import gzip,hashlib,json,os,sys
import numpy as np
R=Path.home()/'projects/mmd'; H=Path(__file__).resolve().parent
assert R==Path.cwd() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source'))
import census,train_ledger
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
k=sys.argv[1];assert k in ('b700-cross96','b700-independent96')
p=H/k; bank_fn=p/'native-noGT.json.gz'; seal=load(p/'pre-label-seal.json')
assert seal['rows']==96 and seal['labels_read'] is False and sha(bank_fn)==seal['sha']
with gzip.open(bank_fn,'rt') as f: bank=json.load(f)
mk=tuple(bank);ids=tuple(bank['T']);assert len(ids)==96 and all(set(x)==set(ids) for x in bank.values())
base=census.load('B');S=census.load('S')['scene_groups'];M={0:'person',5:'bicycle',6:'car'}
safe=load(H/'b700-image-only.json'); I={str(i['id']):i for i in sorted(safe['images'],key=lambda x:x['id'])}
texts=base;anno=defaultdict(list)
for a in texts['annotations']:
    if not a['iscrowd'] and a['category_id'] in M:anno[str(a['image_id'])].append(a)
train=json.loads(train_ledger.exact(R/'runs/data/mmd-r11-coco/train.json',train_ledger.TRAIN_SHA))
le,_=train_ledger.ledger(census,train)
T=(.50,.75,.85,.90,.95)
res={};raw_n={};targets=[];old_all=[];old_same=[]
old={k:census.load(k) for k in 'FRD'};old['F']=old['F']['rows']
assert all(len(v)==700 and set(v)==set(old['F']) for v in old.values())
for i in ids:
    im=I[i];s=Path(im['file_name']).stem;xx=anno[i];wh=np.array([im['width'],im['height']])
    c=np.array([a['category_id'] for a in xx]);b=np.asarray([a['bbox'] for a in xx],float).reshape(-1,4);b[:,2:]+=b[:,:2];b/=np.r_[wh,wh]
    def key(a):return int(a['category_id']),*map(float,a['bbox'])
    h=le.get(s);hard={key(h['annotations'][g]) for g in h['hard_indices']} if h else set()
    geom_arr=[];same_arr=[]
    for source in old.values():
        y=np.asarray(source[s],float).reshape(-1,6);y=y[(y[:,3]>0)&(y[:,4]>0)];j0=census.iou(b,census.xy(y[:,1:5]))
        geom_arr.append(np.max(j0,axis=1,initial=0));same_arr.append(np.max(j0*(c[:,None]==y[None,:,0])*(y[None,:,5]>=.001),axis=1,initial=0))
    old_all.extend(np.max(geom_arr,axis=0).tolist());old_same.extend(np.max(same_arr,axis=0).tolist())
    for a in xx:targets.append((str(S[s]),int(a['category_id']),key(a) in hard,a['bbox'][2]*a['bbox'][3]*(1024/max(wh))**2<32**2))
    for m in mk:
        q=np.asarray(bank[m][i],float).reshape(-1,6); q=q[np.argsort(-q[:,5],kind='stable')]
        z=census.iou(b,q[:,1:5])*(c[:,None]==q[:,0])
        index=np.where(z[:,:,None]>=T,np.arange(1,len(q)+1)[None,:,None],301).min(1,initial=301)
        res.setdefault(m,[]).append(index)
        raw_n.setdefault(m,[]).append(len(q))
og=np.asarray(old_all);osame=np.asarray(old_same)
assert len(og)==len(osame)==len(targets)
raw={x:np.concatenate(v,axis=0) for x,v in res.items()}
assert len(targets) and all(z.shape==(len(targets),len(T)) for z in raw.values())
def pop(sel):
    x=[a for a,i in zip(targets,sel) if bool(i)]
    return dict(N=len(x),scenes=len({a[0] for a in x}),by_class={M[j]:sum(a[1]==j for a in x) for j in M})
out={}
for n in (50,300):
    b={m:raw[m]<=n for m in mk};n0={}
    for name,selector in [('all',np.ones(len(targets),bool)),('old169',np.asarray([a[2] for a in targets])),('small',np.asarray([a[3] for a in targets]))]:
        n0[name]={}
        for off,t in enumerate(T):
            j={m:v[:,off]&selector for m,v in b.items()}
            fresh=selector&j['T']&~np.logical_or.reduce([j[m] for m in mk if m!='T'])
            i0=j['I']&~j['O']; v0=j['V']&~j['O']; iouts=j['I']&~np.logical_or.reduce([j[m] for m in mk if m!='I'])
            n0[name][str(t)]={'oldA700_at_threshold':{'any':pop(selector&(og>=t)),'same':pop(selector&(osame>=t))},
                'I_vs_O_old_any_missing':pop(i0&(og<t)),'I_vs_O_old_same_missing':pop(i0&(osame<t)),
                'I_unique_all_old_any_missing':pop(iouts&(og<t)),'I_unique_all_old_same_missing':pop(iouts&(osame<t)),
                'I_unique_all_strict_loc_old_any_missing':pop(iouts&(t>.75)&(osame>=.75)&(og<t)),
                'I_vs_O':{'gain':pop(i0),'loss':pop(j['O']&~j['I'])},
                'I_unique_all':pop(iouts),'V_vs_O':{'gain':pop(v0),'loss':pop(j['O']&~j['V'])},'hits':{m:pop(v) for m,v in j.items()},'T_unique_all':pop(fresh),
                'T_vs_each':{m:{'gain':pop(j['T']&~j[m]),'loss':pop(j[m]&~j['T'])} for m in mk if m!='T'},
                'T_unique_rank_median':float(np.median(raw['T'][fresh,off])) if fresh.any() else None}
    out[str(n)]=n0
r=dict(outcome='SEALED_R18_FIXED_RANK_VS_THREE_A700_OOF',scope='read-only same-class IoU raw; not AP or post-fusion TP',bank_sha=seal['sha'],
       arm_mean_rows={m:float(np.mean(v)) for m,v in raw_n.items()},cohorts=out)
f=p/'rank-old-aggregate.json'
with f.open('x') as g:json.dump(r,g,separators=(',',':'),allow_nan=False)
print('R18_RANK_AGGREGATE',sha(f),flush=True)
