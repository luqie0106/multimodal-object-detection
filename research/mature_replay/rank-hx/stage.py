from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from core import *
from types import SimpleNamespace
from scipy.special import expit
from r9_cpu.util import arr,iou_matrix
from hx250 import solve
import traceback
base=R/'compression-20261217a'
b23=R/'r23-b-20261215'
def exact(p,h):
    assert C.sha(p)==h,(str(p),h)
for p,h in [(b23/'execute.py','b38eb13632aeadb77c8bf539146f2c3b23c7a9603be20210838d492fc6bd7296'),(b23/'A.json','7a7f2218dbb335f1987398e78822e21c76e6bc711c7f7dedb8845323fcae70a8'),(b23/'A_oof.npz','9309fd1218dcd787162b3e9e56eecd56e318d3cc877d95daaeb0b796b13fb525'),(base/'base.pkl','c3d5c35b8d25fec0af81001cbc4b5bc3e8ef6b62774bdc18cdccb2305755f37e'),(base/'raw.pkl','db8b3eb4d1b230cfaf87e6d7a9e31fa94db2ab08a190107e39b2f85628886611'),(R/'ap-hybrid-x-20261216a/hx_matching.py','afefaf49ebd03ef183664a03a8c439ca2f59a88d74a7410c4166b3d0f4551edf'),(R/'ap-preservation-a-20261216a/decode.py','feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c')]:
    exact(p,h)
with np.load(OUT.parent/'P2E2-REF.npz') as z:
    assert list(z['stems'])==stems
    old['P2E2']={k:z[k] for k in ('ap','winners','per_class')}
with np.load(prior/'ledger-ap.npz') as z:
    assert list(z['stems'])==stems
    old['P13E2']=dict(ap=z['ref_ap'],winners=z['ref'],per_class=np.array(P.read(prior/'result-ap.json')['ref_class']))
def witness(d, streams):
    zx=[]; xr=[]; total=np.zeros((3,2),int)
    for stem,bs in d.ref.items():
        c,xy,_=arr(bs)
        same=c[:,None]==c[None,:]
        m=iou_matrix(xy,xy)*same
        np.fill_diagonal(m,0.)
        z=np.zeros((len(bs),3,4)); raw=z.copy()
        for f,stream in enumerate(streams):
            ns=sorted(stream[stem],key=lambda b:-b.confidence)
            if not ns:continue
            k,y,p=arr(ns)
            u=iou_matrix(xy,y)*(c[:,None]==k[None,:])
            j=u.argmax(1)
            q=u[np.arange(len(bs)),j]
            ok=q>=.5
            ind=j[ok]; q=q[ok]
            shares=(np.bincount(ind,minlength=len(ns))[ind]>=2)
            rank=1/np.log2(ind+2.)
            z[ok,f]=np.column_stack([q,rank,q*rank,shares])
            raw[ok,f]=np.column_stack([q,p[ind],q*p[ind],shares])
            total[f]+=[len(ind),shares.sum()]
        extra=np.column_stack([(z[:,:,0]>0).sum(1),np.log(xy[:,2:]-xy[:,:2]),m.max(1)])
        def combine(a):
            return np.column_stack([a.sum(1), np.ptp(a,axis=1), np.sort(a,axis=1)[:,1,:], extra])
        zx.append(combine(z));xr.append(combine(raw))
    return np.vstack(zx),np.vstack(xr),total

def judge(name,tag,preds,extra):
    seal=save(preds,name+'-'+tag)
    result=dict(source=C.sha(Path(__file__)),protocol=C.sha(OUT/'PROTOCOL.md'),seal=seal,details=extra,arms={})
    for k,p in preds.items():
        assert set(p)==set(stems) and max(map(len,p.values()))<=100
        a=evaluate(p,name+'-'+k)
        d=delta(a,old[name]);result['arms'][k]=dict(**stat(a),**d)
        note('RESULT',name,k,a['ap'][0,0],d['delta'][0],d['ci95'][:,0],d['fold'])
        result['cpu_s']=time.process_time()
        publish(name+'-'+tag+'.json',result)
def restore():
    with (base/'base.pkl').open('rb') as f: w=pickle.load(f)
    with (base/'raw.pkl').open('rb') as f: raw=pickle.load(f)
    vv=[{s:nms([r for r in raw[k][s] if r.confidence>=.001],.7) for s in w} for k in 'FRD']
    del raw
    xx,yy,counts=witness(SimpleNamespace(ref=w),vv)
    rolls=P.read(b23/'A.json')
    assert np.array_equal(counts,rolls['witness'])
    pars={}
    with np.load(b23/'A_oof.npz') as z:
        assert np.array_equal(z['W0'],[b.confidence for s in w for b in w[s]])
        for label,field,d in [('A','A',xx),('A-raw','A_raw',yy)]:
            pars[label]=[]; out=np.zeros(len(d))
            for m in rolls['fit'][label]:
                mask=z['fold']!=m['fold']
                cols=m['columns'];coef=np.asarray(m['coeff'])
                assert np.array_equal(np.flatnonzero(np.ptp(d[mask],axis=0)>0),cols)
                mu=d[mask].mean(0)[cols];sigma=d[mask][:,cols].std(0)
                pars[label].append((cols,mu,sigma,coef))
                out[~mask]=(((d[:,cols]-mu)/sigma)[~mask]@coef)
            err=np.max(abs(out-z[field]));note('B700_OOF',label,len(out),err)
            assert err<1e-10
    return pars
def rank():
    pars=restore();gc.collect()
    vv=[{s:[v for v in streams[ix[k]][1][s] if v.confidence>=.001] for s in stems} for k in ('ECDet','RF','XFinal')]
    for name in ('P13E2','P2E2'):
        row={s:refs[name][s] for s in stems}
        xx,yy,counts=witness(SimpleNamespace(ref=row),vv)
        glog=np.log([b.confidence for s in stems for b in row[s]])
        data={};extra=dict(witness=counts,capped={})
        for label,d in [('A',xx),('A-raw',yy)]:
            res=np.mean([((d[:,cols]-mu)/sigma)@coef for cols,mu,sigma,coef in pars[label]],axis=0)
            extra['capped'][label]=int((abs(res)>np.log(2.)).sum())
            sc=iter(expit(glog+np.clip(res,-np.log(2.),np.log(2.))))
            data[label]={s:sorted([replace(b,confidence=float(next(sc))) for b in row[s]],key=lambda v:-v.confidence) for s in stems}
        judge(name,'rank',data,extra)
def graphprep():
    sys.path.insert(0,str(R/'ap-preservation-a-20261216a'))
    import decode
    decode.sparse(np.zeros((1,5)),np.zeros((1,8)),decode.TS)
    return decode
def shortlist(s,h):
    pp=[g[s] for _,g,_ in streams]
    fused,clusters=trace(pp,.75)
    eligible=[(b,m) for b,m in zip(fused,clusters) if b.confidence>CUTOFF and valid_box(b)][:200]
    # Read native scores exactly from source boxes, not weight-normalized products.
    right={}
    for f,src0 in enumerate(pp):
        for b in src0:
            if b.confidence<.001:continue
            a,b0,c,d=[min(1.,max(0.,v)) for v in b.xyxy]
            if c<=a or d<=b0:continue
            key=(f,b.category,a,b0,c,d)
            if b.confidence>right.get(key,-1.):right[key]=b.confidence
    Y=np.asarray([(*key[1:],v,key[0],j) for j,(key,v) in enumerate(right.items())],dtype=float)
    native={};means={}
    for b,m in eligible:
        pk=0.
        for row in m:
            k=(int(row[0]),*row[4:]); v=right[(int(row[3]),*k)]
            native[k]=max(native.get(k,-1.),v)
            pk=max(pk,v)
        k=(b.category,*b.xyxy)
        if k not in means or pk>means[k][0]:means[k]=(pk,b)
    allx={k:v for k,(v,_) in means.items()};allx.update(native)
    L=sorted(allx,key=lambda k:(-allx[k],*k))
    X=np.asarray(L,dtype=float).reshape(-1,5)
    weights=[int(w*2**60) for w in ww]
    assert all((i/2**60)==w for i,w in zip(weights,ww))
    vals=[int(v*2**62)*weights[k[0]] for k,v in right.items()]
    denom=10*sum(weights)*2**62
    near=h.sparse(X,Y,h.TS)
    e=[{} for _ in L];yidx=Y[:,6].astype(int)*10
    for i,j,nb in near:
        g=int(yidx[j])
        for m in range(g,g+nb):
            e[i].setdefault(m,[]).append(j)
    for col in e:
        for js in col.values():js.sort(key=lambda j:-vals[j])
    count=Counter(Y=len(Y),W=len(means),X=len(L),pairs=len(near))
    outputs={}
    for key in ('HX','W-only'):
        if key=='HX':order=list(range(len(L)))
        else:order=sorted((i for i,k in enumerate(L) if k in means),key=lambda i:(-means[L[i]][0],*L[i]))
        # The saved solver has only hard-coded graph count changed.
        sel,gains,*_=solve([e[i] for i in order],vals,cap=200)
        proposals=[]
        for idx,g in zip(sel,gains):
            k=L[order[idx]];score=g/denom
            if key=='HX' and k in native:
                b=h.C.box_at(Box(int(k[0]),(),score),k[1:])
            else:b=replace(means[k][1],confidence=score)
            proposals.append(b)
        pool,kinds=make_pool(proposals,c4[s],best[s],sum(ww),cfg['best_weight'])
        rc=np.clip(heads[fold[s]].predict(pool_features(pool,pp[ix['R6']],pp[ix['R7']],kinds,'TransferExpanded')),.001,1.)
        ranked=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,rc)]
        outputs[key]=submit(nms(ranked,.9),0)
        count[key+'_eligible']=int((kinds==0).sum())
    return outputs,count
def hx():
    h=graphprep()
    pilot=set(sorted(stems,key=lambda s:hashlib.sha256(s.encode()).digest())[:32])
    order=[s for s in stems if s in pilot]+[s for s in stems if s not in pilot]
    limit=float(os.environ['CPU_LIMIT'])-30
    for pos,name in enumerate(('P13E2','P2E2')):
        switch(name);data={'W-only':{},'HX':{}};counts=Counter();t=time.process_time()
        for i,s in enumerate(order,1):
            if i%20==0:
                memcheck()
                if time.process_time()>limit-15:
                    note('STOP_COST',name,i,time.process_time(),limit);return
            z,c=shortlist(s,h);counts.update(c)
            for k,v in z.items():data[k][s]=v
            if i==32:
                forecast=1.2*(time.process_time()-t)*568/32+10
                note('PILOT',name,i,forecast,'remaining',limit-time.process_time(),dict(counts))
                if forecast>limit-time.process_time():return
            if i%100==0:note('RUNNING',name,i)
        preds={k:{s:z[s] for s in stems} for k,z in data.items()}
        judge(name,'HX',preds,dict(counts));gc.collect()
for stage in (rank,hx):
    try:
        note('BEGIN',stage.__name__)
        stage()
    except Exception:
        traceback.print_exc();note('BLOCKED',stage.__name__)
note('FINISHED',time.process_time())
