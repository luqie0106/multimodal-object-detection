"""Read fixed D artifacts; never generate predictions or register any task."""
from pathlib import Path
import gzip,json,hashlib,os,time,collections
import numpy as np
R=Path('/home/luqie/projects/mmd');SCR=Path.home()/'.local/share/mmd-q-ssd-20261221'
D=SCR/'D-spatial-20261221'; OUT=SCR/'d-retro-20261222'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def j(p):return json.loads(p.read_bytes())
def g(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def need(x):assert x
need(os.environ.get('CUDA_VISIBLE_DEVICES')=='')
t=time.monotonic()
truth=R/'runs/val/mmd-r9b/joint-v1/truth.json.gz'
need(sha(truth)=='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d')
gt=g(truth)['truth']; s=j(D/'score/complete.json')
need(sha(D/'score/complete.json')=='04fe590b49f5cc97a616c862c8af5eb36025d8e3c4ade759b07f47fd2b3f5a68')
P1=R/'runs/research/dot62-h2x-depth-ordinal-p1-20261221a'
p={'E10':R/'runs/research/astra-h2x-step52-e10-20261219a/h600/native.json.gz','O':P1/'O/h600/native.json.gz'}
esrec=R/'runs/research/astra-h2x-step52-e10-20261219a/h600/complete.json'
for a in ('T','S'):p[a]=D/('formal/D-'+a)/'h600/native.json.gz'
sig={a:sha(pth) for a,pth in p.items()}
need(sig['O']=='54476bc29c3b0c0f9c0b94115a03212eb41e95d092b3bee97b801ed881db1081')
for a in ('T','S'):
    x=j(D/('formal/D-'+a)/'complete.json');need(sig[a]==x['raw_sha256'] and x['labels_read'] is False)
b={k:g(x) for k,x in p.items()}
z={}
for pool in ('P2E2','P13E2'):
    z[pool]={}
    for arm in p:
        path=D/'score'/(pool+'-'+arm+'.npz')
        need(sha(path)==s['pinned_asset_arrays'][path.name])
        with np.load(path,allow_pickle=False) as f:
            st=f['stems'].tolist();z[pool][arm]=f['winners']>=0
need(set(st)==set(gt) and len(st)==600 and all(set(k)==set(st) for k in b.values()))
dims=j(R/'runs/val/mmd-r9b/joint-v1/dimensions.json')
names=['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle']
thr=[.50,.75,.85,.90,.95]
indices=[0,5,7,8,9]
def box_data(bb):return np.concatenate([bb[:,:2]-bb[:,2:4]/2,bb[:,:2]+bb[:,2:4]/2],axis=1)
def mat(g,p):
    # Scores/coords are sealed native normalized x y w h. No H600 rescore.
    q=box_data(g[:,1:5]);r=box_data(p[:,1:5])
    inter=np.maximum(0,np.minimum(q[:,None,2:],r[None,:,2:])-np.maximum(q[:,None,:2],r[None,:,:2])).prod(2)
    w=(q[:,2:]-q[:,:2]).prod(1)[:,None]+(r[:,2:]-r[:,:2]).prod(1)[None,:]-inter
    return np.divide(inter,w,out=np.zeros_like(inter),where=w>0)
m={a:{'same':[],'any':[]} for a in b};ca=[];sm=[]
for x in st:
    g0=np.asarray(gt[x],dtype=np.float64).reshape(-1,6)
    ca.extend(g0[:,0].astype(int));iw,ih=dims[x];sm.extend(g0[:,3]*g0[:,4]*iw*ih*(1024/max(iw,ih))**2<32**2)
    for a,k in b.items():
        entries=k[x];need(set(entries)=={'id','hflip'} and max(map(len,entries.values()))<=300)
        p0=np.array(entries['id']+entries['hflip'],dtype=np.float64).reshape(-1,6)
        p0=p0[(p0[:,5]>=.001)&(p0[:,3]>0)&(p0[:,4]>0)]
        if len(p0) and len(g0):
            v=mat(g0,p0); va=v.max(1);vs=(v*(g0[:,0,None]==p0[None,:,0])).max(1)
        else:va=vs=np.zeros(len(g0))
        for k,ar in [('same',vs),('any',va)]:
            m[a][k].append(ar[:,None]>=thr)
ca=np.asarray(ca);sm=np.asarray(sm)
for a in m:m[a]={k:np.concatenate(v) for k,v in m[a].items()}
masks={'all':np.ones(len(ca),bool),'small':sm,'noncar':ca!=6,'small_noncar':sm&(ca!=6)}
for t0 in (.85,.90):
    q=indices[thr.index(t0)]
    pairs=[z[p]['E10'] for p in z]
    masks[f'old_joint_strict_{t0}']=pairs[0][:,5]&pairs[1][:,5]&~(pairs[0][:,q]|pairs[1][:,q])
def counts(v,x):return v[x].sum(0).astype(int).tolist()
pairs={}
for a in ('E10','O','S'):
    k='T-'+a; pairs[k]={}
    for name,x in masks.items():
        d={}
        for kind in ('same','any'):
            nr,ol=m['T'][kind],m[a][kind]
            new,lost=nr&~ol,ol&~nr
            d[kind]=dict(T=counts(nr,x),base=counts(ol,x),new=counts(new,x),lost=counts(lost,x))
            if kind=='same':
                d[kind]['net_by_class']={names[i]:(new[x&(ca==i)].sum(0)-lost[x&(ca==i)].sum(0)).tolist() for i in range(len(names))}
                tr={}
                for po in z:
                    old,nn=z[po][a][:,indices],z[po]['T'][:,indices]
                    up=(nn&~old);dn=(old&~nn)
                    tr[po]=dict(newTP=counts(up,x),lostTP=counts(dn,x),raw_exclusive_and_newTP=counts(new&up,x),lost_raw_and_final=counts(lost&dn,x))
                d[kind]['transfer']=tr
        pairs[k][name]=d
out=dict(outcome='D_RAW_PRE_NMS_AND_ACTUAL_H600',prototype='label-free native banks unchanged; existing GT used only to audit',raw_thresholds=thr,
    axes=dict(official_GT=4028,small_definition='area <32^2 at 1024 long side',strict_definition='both old A official hit .75 and both miss target cutoff'),
    cohorts={k:int(v.sum()) for k,v in masks.items()},candidate_sha=sig,contrasts=pairs,compute_s=time.monotonic()-t,no_gpu=True,no_test1000=True)
a=OUT/'native-audit.json'
with a.open('x') as f:json.dump(out,f,allow_nan=False,indent=1);f.flush();os.fsync(f.fileno())
print(a,sha(a),flush=True)
