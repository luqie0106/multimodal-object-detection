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
from math import log
from collections import Counter
import traceback
BAK=R/'mature-backend-20261217a'
HOME=OUT.parent
rankdir=HOME/'rank-hx'
def load_bound(p,h):
    exact(p,h)
    with p.open('rb') as f:return pickle.load(f)
def matrix(path,key='ap'):
    with np.load(path,allow_pickle=False) as z:
        assert list(z['stems'])==stems
        a=z[key].copy();assert a.shape==(606,12)
        return a
def pair(name):
    with np.load(BAK/(name+'-side-ledger.npz'),allow_pickle=False) as d:
        assert list(d['stems'])==stems and np.array_equal(old[name]['ap'],d['REF_ap'])
    sig={'P2E2':'148665b6b57e0282fbdd7cd5363f9795e74b957cb0d000f9682f2cdc8dc0476b','P13E2':'f2d7ab378b7e61f2058fdfea20e684696168dd09da0dedf8e490b0241d7ba2d2'}[name]
    assert P.read(BAK/(name+'-side-manifest.json'))['seal']==sig
    ss=load_bound(BAK/(name+'-side.pkl'),sig)
    assert ss['REF']==refs[name]
    pp=load_bound(HOME/(name+'-P200.pkl'),P.read(HOME/(name+'-P200.json'))['seal'])
    key=name+'-FD05'
    if name=='P13E2':u,ap=admit,matrix(prior/'ledger-ap.npz','arm_ap')
    else:u,ap=load_bound(HOME/(key+'.pkl'),P.read(HOME/(key+'.json'))['seal'])['FD05'],matrix(HOME/(key+'.npz'))
    return {'FD05':(u,ap),'P200':(pp['P200'],matrix(HOME/(name+'-P200.npz'))),'E1400':(ss['E1400'],matrix(BAK/(name+'-side-ledger.npz'),'E1400_ap'))}
def overlap(x,y):
    def count(bs):return Counter((b.category,*b.xywh) for b in bs)
    common=sum(sum((count(x[s])&count(y[s])).values()) for s in stems)
    m,n=sum(map(len,x.values())),sum(map(len,y.values()))
    return dict(shared_geometry=common,lost=m-common,added=n-common,old_total=m,new_total=n)
def compact(d):
    return dict(delta=d[0,0],ci95=np.quantile(d[1:601,0],(.025,.975)),fold=d[601:,0])
def combine():
    pars=restore()['A-raw'];gc.collect()
    vv=[{s:[v for v in streams[ix[k]][1][s] if v.confidence>=.001] for s in stems} for k in ('ECDet','RF','XFinal')]
    for name in ('P13E2','P2E2'):
        preds={};extra={};rows=pair(name)
        ref=old[name]['ap']; pa=matrix(rankdir/(name+'-A-raw.npz'))
        for k,(bank,a) in rows.items():
            memcheck()
            row={s:bank[s] for s in stems}
            _,d,counts=witness(SimpleNamespace(ref=row),vv)
            glog=np.log([b.confidence for s in stems for b in row[s]])
            res=np.mean([((d[:,cols]-mu)/sigma)@coef for cols,mu,sigma,coef in pars],axis=0)
            sc=iter(expit(glog+np.clip(res,-np.log(2.),np.log(2.))))
            key=k+'-Araw'
            preds[key]={s:sorted([replace(b,confidence=float(next(sc))) for b in row[s]],key=lambda v:-v.confidence) for s in stems}
            assert overlap(preds[key],row)['lost']==0 and sum(map(len,row.values()))==len(res)
            extra[key]=dict(witness=counts,capped=int((abs(res)>np.log(2.)).sum()),geometry=overlap(refs[name],row))
        judge(name,'joint',preds,extra)
        summary={}
        for k,(bank,a) in rows.items():
            key=k+'-Araw';b=matrix(OUT/(name+'-'+key+'.npz'))
            summary[k]=dict(J=b[0,0],upstream=a[0,0],Araw=pa[0,0],REF=ref[0,0],vs_upstream=compact(b-a),vs_Araw=compact(b-pa),I=compact(b-a-pa+ref),delta=compact(b-ref))
            note('COMBO',name,k,'J-REF / J-up / J-Araw / I',float(b[0,0]-ref[0,0]),float(b[0,0]-a[0,0]),float(b[0,0]-pa[0,0]),float(b[0,0]-a[0,0]-pa[0,0]+ref[0,0]))
        publish(name+'-effects.json',summary)
        del rows,preds;gc.collect()
def share():
    stop=float(os.environ['CPU_LIMIT'])-10
    for name in ('P13E2','P2E2'):
        switch(name)
        if time.process_time()+92.>stop:note('LIMIT',name,'share unrun',stop);return
        alpha=sum(ww[i] for i in sorted(trio))/sum(ww)
        assert sum(ww[i] for i in trio)==10.
        fdbank,fdap=pair(name)['FD05']
        tag=name+'-share';z={};count=Counter()
        note('BEGIN',tag,alpha);t=time.process_time()
        for i,s in enumerate(stems,1):
            if i%20==0:
                memcheck()
                if time.process_time()>stop-5:note('LIMIT',tag,i);return
            pp=[g[s] for _,g,_ in streams]
            per=pp.copy()
            for q in (ix['ECDet'],ix['XFinal']):per[q]=[b for b in pp[q] if b.confidence>=.05]
            fused,cl=trace(per,.75)
            pool,kinds=make_pool(fused,c4[s],best[s],sum(ww),cfg['best_weight'])
            rc=np.clip(heads[fold[s]].predict(pool_features(pool,pp[ix['R6']],pp[ix['R7']],kinds,'TransferExpanded')),.001,1.)
            def post(c):return submit(nms([replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(pool,c)],.9),0)
            assert post(rc)==fdbank[s],(tag,s)
            byid={id(b):j for j,b in enumerate(fused)}
            new=rc.copy()
            for j in np.flatnonzero(kinds==0):
                marks=[r for r in cl[byid[id(pool[j])]] if int(r[3]) in trio]
                if not marks:continue
                u=len(set(int(r[3]) for r in marks))
                v=max(r[1]/r[2] for r in marks)*math.sqrt(u/3)
                new[j]=(rc[j]**(1.-alpha))*(v**alpha)
                count[u]+=1
            z[s]=post(new)
            if i%100==0:note('RUNNING',tag,i)
        details=dict(alpha=alpha,count=dict(count),geometry=overlap(refs[name],z))
        judge(name,'share',{'FDshare':z},details)
        arm=matrix(OUT/(name+'-FDshare.npz'))
        publish(tag+'-comparator.json',compact(arm-fdap))
        del z;gc.collect()
for stage in (combine,share):
    try:
        note('BEGIN',stage.__name__);stage()
    except Exception:
        traceback.print_exc();note('BLOCKED',stage.__name__)
exec(compile((OUT/'geometry.py').read_bytes(),'geometry.py','exec'))
note('FINISHED',time.process_time())

