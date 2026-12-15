"""H600 evaluation only: E0 P13E2/credit heads, R20 native D3, HG1 evidence."""
from ledger import *
from types import SimpleNamespace
import gc, multiprocessing as mp, pickle, warnings
from itertools import combinations
from scipy.stats import spearmanr
sys.path[:0]=[str(OUT.parent/'round18-e0-20261214b'),str(OUT.parent/'kiro-hedge-hg1-20261213-01/research/kiro/hedge')]
import e0 as E, hedge as HG
from postproc_eval import fuse,CUTOFF
from r9_cpu.util import same_class_iou
from r9_cpu.d2_rt_duplicates_lib import nms
from r15_score import read
from r38_r39_evaluate import unpack
warnings.filterwarnings('ignore',message='Zero area box skipped.*')
slots={'F':['ECDet'],'R':['RF-native-Final'],'D':['XFinal'],'C4':['C4'],'LT':['R45Final','R45Best'],
       'R6':['R6'],'R7':['R7'],'DL':['DEIM-Native-Final']}
G1=OUT.parent/'sam-geometry-20261212'
bank=OUT.parent/'kiro-sam-n/scores/P13E2.json.gz'
root=Path.cwd()

def reference(s):
    per=[x[s] for _,x,w in streams]
    boxes,m,_=C.trace(per,ww,False)
    ix={id(b):z for b,z in zip(boxes,m)}
    pool,kinds=E.F.make_pool(boxes,st['c4'][s],st['best'][s],sum(ww),st['best_weight'])
    x=E.F.pool_features(pool,per[st['r6']],per[st['r7']],kinds,st['method'])
    u=np.clip(st['heads'][st['fold'][s]].predict(x),.001,1.)
    scored=[replace(b,confidence=float(np.sqrt(b.confidence*t))) for b,t in zip(pool,u)]
    idx={id(b):i for i,b in enumerate(scored)}
    eligible=sorted((b for b in nms(scored,.9) if valid_box(b) and b.confidence>CUTOFF),key=lambda b:-b.confidence)
    assert eligible[:100]==ref[s],s
    raw=[];tr=[]
    for b in eligible:
        j=idx[id(b)];k=kinds[j];o=pool[j]
        raw.append((b,o.confidence))
        if k==0:tr.append(ix[id(o)])
        else:tr.append(np.array([[b.category,0.,0.,names.index('C4' if k==1 else 'Best'),*b.xyxy]]))
    return raw,tr

def full(s,drop):
    # Recompute every operation including native supplements and witnesses.
    ids=[i for i in range(len(ww)) if i not in drop]
    w=[ww[j] for j in ids]
    a=fuse([streams[j][1][s] for j in ids],.75,w)
    pool,k=E.F.make_pool(a,st['c4'][s] if names.index('C4') in ids else [],st['best'][s],sum(w),st['best_weight'])
    witness=[streams[j][1][s] if j in ids else [] for j in [st['r6'],st['r7']]]
    return E.F.rerank_pool(pool,*witness,k,st['heads'][st['fold'][s]],st['method'])

def best(p):
    out=[]
    for s in d.stems:
        gt=d.gt[s]
        if not gt:continue
        m=same_class_iou(gt,p[s])
        for i,v in enumerate(gt):
            if not len(m) or m[:,i].max()<.5:out.append([np.nan]*4)
            else:out.append((np.asarray(p[s][m[:,i].argmax()].xyxy)-v.xyxy)/np.tile(v.xywh[2:],2))
    return np.asarray(out)

def moments(x,ii,clip=False,center=False):
    # N x 4 x members, GT units. Recompute clipping on each resample.
    result=[]
    for w in d.w[:601]:
        y=np.repeat(x,w[ii],axis=0)
        if clip:y=clip95(y)
        y=y.reshape(-1,x.shape[-1])
        if center:y=y-y.mean(0)
        result.append(y.T@y/len(y))
    c=np.asarray(result);sd=np.sqrt(c.diagonal(axis1=1,axis2=2))
    return c,c/(sd[:,:,None]*sd[:,None,:])

def profile(x,y):
    v=np.stack([x,y],2)
    a=np.isfinite(v).all((1,2))
    res=dict(common_GT=int(a.sum()),columns=['member','leave_one_pool'])
    for clip in (False,True):
        c,r=moments(v[a],image[a],clip)
        res['clip' if clip else 'raw']=dict(S=stat(c),rho=stat(r[:,0,1]))
    c,r=moments(v[a],image[a],center=True)
    var=c[:,0,0]+c[:,1,1]-2*c[:,0,1];cov=c[:,1,1]-c[:,0,1]
    alpha=cov/var
    res['POLI']=dict(weight=stat(alpha),delta=stat(np.where((alpha>0)&(alpha<=1),cov**2/var,0.)))
    return res

def witness(s):
    # No GT: squared displacements among slot representatives on final shared WBF rows.
    raw,m=traces[s]
    w=np.zeros((len(slots),2))
    for (b,_),t in zip(raw[:100],m):
        reps={}
        for r in t:
            k=membership.get(int(r[3]))
            if k is not None and (k not in reps or reps[k][1]<r[1]):reps[k]=r
        for i,j in combinations(reps,2):
            loss=np.square((reps[i][4:]-reps[j][4:])/np.tile(b.xywh[2:],2)).mean()
            w[[i,j]]+=[-loss,1.]
    return w

def rescue(prim,spares,final):
    def quality(rows):
        return np.concatenate([same_class_iou(d.gt[s],rows[s]).max(0,initial=0.) for s in d.stems])
    p,h,f=map(quality,(prim,spares,final));out={}
    for t in [.75,.90]:
        o=out[str(t)]={}
        for name,a in groups.items():
            at=a&(p<t);gain=at&(h>=t)
            pn=d.w[:601]@np.bincount(image[at],minlength=600)
            gn=d.w[:601]@np.bincount(image[gain],minlength=600)
            o[name]=dict(n=int(a.sum()),miss=int(at.sum()),rescued=int(gain.sum()),
                lost=int((a&(p>=t)&(f<t)).sum()),rate=stat(gn/np.maximum(1,pn)))
    return out

def member(k):
    path=OUT/('slot_'+k+'.json')
    if path.is_file():return k
    drop=indices[k]
    doc={'streams':slots[k],'single':{}};cnt=Counter()
    rr={z:{} for z in ('GEO','SCORE','RECALL','SET')};ex={}
    for s in d.stems:
        pred,c,ex[s]=rows(*traces[s],ww,drop);cnt+=c
        for name in rr:rr[name][s]=pred[name]
    doc['counts']=cnt
    for name,p in rr.items():record(d,name,p,doc,baseline,1 if name=='SET' else -1)
    doc['rescue']=rescue(ref,ex,rr['SET'])
    del rr,ex,p
    for j in sorted(drop):record(d,names[j],streams[j][1],doc['single'])
    minus={s:full(s,drop) for s in d.stems}
    clean,hit=record(d,'FULL',minus,doc,baseline,-1)
    doc['profile']=profile(slotbox[k],best(minus))
    save('slot_'+k,doc)
    R.info('slot archived',k)
    return k

def natural():
    paths=[C.FA['H'],C.DIR/'R/H.json.gz',C.DIR/'D/H.json.gz',C.EH,C.RFH,C.XH]
    labels=['F_A','R_A','D_A','F1400','R1400_e50Best','D1400']
    err=[];assets={}
    for name,p in zip(labels,paths):
        rec=read(p)
        err.append(best(unpack(rec.get('rows',rec))))
        assets[name]=[str(p),C.sha(p)]
        del rec
    x=np.stack(err,2);a=np.isfinite(x).all((1,2))
    same=[(i,i+3) for i in range(3)]
    diff=[*combinations(range(3),2),*combinations(range(3,6),2)]
    o=dict(order=labels,assets=assets,n=int(a.sum()),scenes=len(set(d.groups[d.stems[i]] for i in image[a])),
           support_per_model=np.sum(np.isfinite(x[:,0,:]),0))
    for name,b in zip(['S','rho'],moments(x[a],image[a],center=True)):
        avg=lambda ix:np.mean([b[:,i,j] for i,j in ix],0)
        first,other=avg(same),avg(diff)
        o[name]=dict(matrix=stat(b),same_arch=stat(first),different_arch=stat(other),delta=stat(first-other))
    return o

def sam():
    G,_,L,B=HG.setup(str(G1/'src/research/sam_geometry_20261212'))
    conf=G.load_protocol()
    _,_,_,dims,_,_=G.h600(root,conf)
    ecd=G.load_source(root,conf['sources']['ECDet'],d.stems)
    alt={};geometry={}
    for s in d.stems:
        ev=G.read_evidence(G1/'evidence',s,{'P13E2':ref},dims[s])['P13E2']
        alt[s]=HG.sam_alt(ev)
        geometry[s]=L.apply_rows(ref[s],ev,dims[s],{'intensity':.33,'groups':'global'})[0]
    maps,basis=B.score_maps(geometry,ref,unpack(read(bank)),d.stems)
    assert basis=='REF'
    prim=B.rescore(geometry,maps)
    out={'bank':str(bank),'bank_sha':C.sha(bank)}
    # The only SAM ledger intervention is with P13E2. HG1 historical HS/HE below are rescue strata only.
    for k in ('SET','HS','HE'):
        p=ref if k=='SET' else prim
        pred={};extras={};proposed=0
        for s in d.stems:
            a=HG.ecdet_alt(p[s],ecd[s],dims[s],.5) if k=='HE' else alt[s]
            extra=HG.hedges(p[s],a,dims[s],.03,.5,.995)
            proposed+=len(extra)
            pred[s],flags=HG.assemble(p[s],extra)
            extras[s]=[b for b,j in zip(pred[s],flags) if j]
        if k=='SET':record(d,k,pred,out,baseline)
        else:out[k]={}
        out[k].update(rescue=rescue(p,extras,pred),entered=sum(map(len,extras.values())),proposed=proposed,
                      displaced=sum(len(p[s])+len(extras[s])-len(pred[s]) for s in d.stems))
    return out

def main():
    global d,st,ref,streams,ww,names,indices,traces,baseline,slotbox,groups,image,membership
    E.out=OUT
    E.setup()
    st=E.C.STATE
    tag=E.pools['P13E2'];old=E.old[tag]
    stems=E.stems
    _,scenes,draws,masks=C.partition(stems,E.gt,'H')
    d=SimpleNamespace(gt=E.gt,stems=stems,draws=draws,masks=masks,groups=scenes)
    image=np.repeat(np.arange(len(stems)),[len(d.gt[s]) for s in stems])
    streams=st['streams']+[(n,st['candidates'][n],w) for n,w in old['job']['r45']]+[('ECDet',E.ec,2.)]
    names=[n for n,_,_ in streams];ww=[w for _,_,w in streams]
    indices={k:{names.index(n) for n in ns} for k,ns in slots.items()}
    membership={j:i for i,k in enumerate(slots) for j in indices[k]}
    saved=unpack(read(E.historical/tag/'predictions.json.gz'))
    ref={s:saved[s] for s in stems}
    doc=base(d)
    doc.update(streams=list(zip(names,ww)),refsha=old['prediction_sha256'],slots=slots)
    f=OUT/'traces.pkl'
    if f.exists():
        with f.open('rb') as h:traces=pickle.load(h)
    else:
        traces={s:reference(s) for s in stems}
        with f.with_suffix('.tmp').open('wb') as h:pickle.dump(traces,h,protocol=5)
        f.with_suffix('.tmp').replace(f)
    doc['parity']=0
    baseline=record(d,'REF',ref,doc)
    save('b_ref',doc)
    slotbox={}
    for k,js in indices.items():slotbox[k]=best({s:[b for j in sorted(js) for b in streams[j][1][s]] for s in stems})
    x=np.stack(list(slotbox.values()),axis=2)
    ok=np.isfinite(x[:,0]).sum(1)>=2
    diff=np.full(len(image),np.nan)
    diff[ok]=np.nanmax(np.nanmax(x[ok],2)-np.nanmin(x[ok],2),1)
    median=np.nanmedian(diff)
    groups={'low':diff<median,'high':diff>=median,'unsupported':~ok}
    doc['range_median']=median
    gc.collect();gc.freeze()
    # Shared read-only native cache; no BLAS nesting.
    with mp.get_context('fork').Pool(3,maxtasksperchild=1) as pool:
        for k in pool.imap_unordered(member,slots):R.info('done',k)
    doc['ledger']={k:R.read(OUT/f'slot_{k}.json') for k in slots}
    q=np.asarray([witness(s) for s in stems])
    score=d.w[:601]@q[:,:,0]/(d.w[:601]@q[:,:,1])
    out=doc['ledger']
    for i,k in enumerate(slots):
        out[k]['consensus']=stat(score[:,i]);out[k]['pairs']=int(q[:,i,1].sum())
    doc['spearman']={lab:float(spearmanr(score[0],[out[k]['FULL']['value_pp']['point'][j] for k in slots]).statistic) for j,lab in enumerate(['mAP12','mAP10'])}
    doc['sam']=sam();save('b1',doc)
    doc['b2']=natural()
    save('b',doc)

if __name__=='__main__':main()
