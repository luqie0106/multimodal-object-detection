"""Is a SAM correction stationary under +/-5% boundary perturbations? Actual additional HS TP and one fixed abstention."""
from audit import *
def mad(p,cc,s):
    boxes=[]
    for rows in members:
        r=rows[s]
        a=C.to_pixel(r,dims[s])
        if not r:
            boxes.append(np.full_like(p,np.nan));continue
        q=H.pairwise_iou(p,a)
        q[cc[:,None]!=np.array([b.category for b in r])[None,:]]=0
        boxes.append(np.where((q.max(1)>=.5)[:,None],a[q.argmax(1)],np.nan))
    a=np.stack(boxes,axis=1)
    return (np.median(np.abs(a-np.median(a,axis=1,keepdims=True)),axis=1)/L.extent(p)).mean(1)
def conditional(x,y,key):
    groups=defaultdict(list)
    for i,t in enumerate(key):groups[t].append(i)
    votes=pairs=pos=neg=0
    for idx in groups.values():
        good=x[idx][y[idx]]; bad=np.sort(x[idx][~y[idx]])
        if not len(good)*len(bad):continue
        pos+=len(good);neg+=len(bad);pairs+=len(good)*len(bad)
        votes+=len(good)*len(bad)-.5*(np.searchsorted(bad,good).sum()+np.searchsorted(bad,good,side='right').sum())
    return dict(auc=votes/pairs if pairs else None,pairs=pairs,positive=pos,negative=neg)
def quant(x):
    return np.where(np.isfinite(x),np.searchsorted(np.nanquantile(x,[.25,.5,.75]),x),-1)
def auc(rows,ids):
    # Positive = a newly covered GT via an actual admitted hedge TP. Strata defined without labels.
    x,cls,extent,scores,mads,overlaps,dim,folds,which=map(np.asarray,zip(*rows))
    y=np.isin(which,list(ids))
    grp=list(zip(cls,np.searchsorted([32,96],extent),quant(scores),quant(mads),dim))
    tight=list(zip(grp,quant(overlaps)))
    lo=x<=.5
    return dict(n=len(x),tp=int(y.sum()),lower_n=int(lo.sum()),lower_tp=int(y[lo].sum()),raw=conditional(x,y,[0]*len(x)),
               controlled=conditional(x,y,grp),plus_move=conditional(x,y,tight),by_fold=[conditional(x[folds==f],y[folds==f],[g for g,z in zip(grp,folds) if z==f]) for f in range(5)])
def probe(name):
    prim,ev=reference(name); ref,rhits,met,table=baseline(name,prim)
    alt=hgroup(prim,ev)
    origpred,flags,counts=build(prim,alt)
    hsmet,hstable,_=V.score_table(truth,dims,stems,origpred,weights)
    assert hsmet['mAP50-95']==prev['sources'][name]['arms']['HS']['metrics']['mAP50-95']
    hits=H.accounting(truth,origpred,flags,stems)
    rows=[];discard=0;different=0;absent=0
    for s in stems:
        w,h=dims[s];prompt=ev[s]['prompt'];p=C.to_pixel(prim[s],dims[s])
        with np.load(C.evidence_path(run/'evidence-v2',s)) as z:
            assert list(z['labels'][:3])==['full|orig','full|exp','full|shr']
            assert np.array_equal(z[name+'__prompt'],prompt)
            est=z[name+'__est'][:,:3]; ok=(z[name+'__est_status'][:,:3]==0).all(1)
        jitter=L.extent(prompt)*np.array([-.05,-.05,.05,.05])
        lim=[w,h,w,h]
        span=np.abs(np.clip(prompt+jitter,0,lim)-np.clip(prompt-jitter,0,lim))
        good=ok & (span>0).all(1) & np.isfinite(est).all((1,2))
        slope=np.full(len(prim[s]),np.nan)
        slope[good]=(np.abs(est[good,1]-est[good,2])/span[good]).mean(1)
        mismatch=(np.abs(alt[s]-est[:,0])>1e-4).any(1)
        overlaps=H.pairwise_iou(p,np.clip(alt[s],0,lim)).diagonal()
        ix=np.flatnonzero((overlaps>=.50)&(overlaps<.995))
        selected=sorted(ix,key=lambda i:-prim[s][i].confidence)[:sum(flags[s])]
        hedges=[b for b,k in zip(origpred[s],flags[s]) if k]
        assert len(selected)==len(hedges) and np.allclose(C.to_pixel(hedges,dims[s]),np.clip(alt[s][selected],0,lim),rtol=0,atol=1e-6)
        cc=np.array([b.category for b in prim[s]])
        disp=mad(prompt,cc,s)
        for i,b in zip(selected,hedges):
            assert b.category==cc[i] and b.confidence==.03*prim[s][i].confidence
            if not good[i]:absent+=1;continue
            different+=int(mismatch[i]);x1,y1,x2,y2=prompt[i]
            rows.append((slope[i],cc[i],np.sqrt((x2-x1)*(y2-y1)),prim[s][i].confidence,disp[i],overlaps[i],w*h,fold[s],id(b)))
        discard+=int((slope[ix]>.5).sum())
        alt[s][slope>.5]=np.nan
    out=dict(hs_counts=counts,unusable_retained=absent,g1_v2_base_diff_retained_valid=different,removed_before_cap=discard,measurement={})
    assert len(rows)+absent==counts['hedges_in_top100']
    for thr,x,z in zip(IOU_THRESHOLDS,rhits,hits):
        if thr in (.75,.90,.95):
            ids={z[k] for k in z.keys()-x.keys()}
            out['measurement'][str(thr)]=auc(rows,ids)
    d,pred,_,_,t=arm(prim,alt,ref,rhits,met,table)
    d['vs_HS']=V.paired(t,hstable)
    d['fold_vs_HS_pp']=B.fold_deltas(E,truth,stems,fold,pred,origpred)
    out['abstention']=d
    print(name,out['measurement'],d['vs_HS'],d['fold_vs_HS_pp'],flush=True)
    return out
members=[bank(n) for n in ('C3','C4','ECDet')]
out={'formula':'mean across edges of abs(N2 full expanded-shrunk SAM mask boxes)/(abs(expanded-shrunk prompts) after clipping), +/- .05 size, full orig+exp+shr valid only; denominator positive. Keep original G1 as hedge, no N2 replacement. Single gate: remove response >0.5; abstain on missing, then stable top 100. No calibration.',
     'definition':'Unchanged HS top 100 hedge with actual new GT match vs REF labels positive. AUC for LOW response. Strata within same category, S0 sqrt area band 32/96, main Agree20 score quartile, C3/C4/ECDet proxy MAD quartile (missing separate), image pixel count. plus_move also conditions on IoU(REF,hedge) quartile. Pair-weighted descriptive diagnostic, not OOF or causal. MAD: mean per-edge median absolute deviation of 3 nearest same-class NMS70 Top100 rows matched to S0 (>=.5) divided by corresponding S0 extent, not WBF assignments.',
     'n2_stage_sha':C.sha(run/'evidence-v2/stage-full.json'),'pools':{}}
for name in names:
    out['pools'][name]=probe(name)
    C.write_json(O/'response.json',out)
