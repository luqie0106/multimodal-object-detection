"""Single label-free pre-registration proposal for B/C; no fit or score evaluation."""
from collections import defaultdict
from math import exp,isfinite,log,log2
from bridge import require,strictzip

SIGNAL_SCORE_DELTA=.10

def signed_margin(x):
    return max(-1.,min(1.,x))

def odds(s,d):
    require(0.<=s<=1. and abs(d)<=3*SIGNAL_SCORE_DELTA+1e-12,'one fixed score policy')
    if s in (0.,1.):return s
    v=log(s)-log(1-s)+d
    return 1/(1+exp(-v))

def groups(records):
    z=defaultdict(list)
    for i,q in enumerate(records):
        a=float(q['row'][3])*float(q['row'][4])
        require(a>0 and isfinite(a),'real fixed row')
        z[int(q['row'][0]),int(log2(a)//1),min(9,int(q['row'][5]*10)),bool(q['metrics']['stability_known'])].append(
               (str(q['scene']),str(q['stem']),int(q['position']),i))
    out=list(range(len(records)))
    for v in z.values():
        v.sort();n=len(v)
        bins={a[0] for a in v}
        if len(bins)<2:continue
        freq=defaultdict(int)
        for a in v:freq[a[0]]+=1
        step=max(freq.values())
        if 2*step>n:continue  # No valid all-row cross-scene rotation; leave the bin intact.
        for j,a in enumerate(v):
            b=v[(j+step)%n]
            require(a[0]!=b[0],'never reassign within scene')
            out[a[3]]=b[3]
    require(len(set(out))==len(out),
            'invalid scope mapping')
    return out

def pure_rank(records):
    """Proposal: eta=.10 log-odds per bound; no use before owner preregisters."""
    perm=groups(records)
    out={k:[] for k in ('REF','C','C_PERM','D','C_D','C_D_U','C_D_U_PERM')}
    for i,q in enumerate(records):
        b=q['row'];r=q['metrics'];v=records[perm[i]]['metrics']
        require(r['stability_known']==v['stability_known'],'true/U perm same support mask')
        def C(a):return signed_margin(min(a['cls_margin_bg'],a['cls_margin_other']))
        def D(a):return -max(0.,min(1.,a['D'])) if a['stability_known'] else 0.
        def U(a):return -max(0.,min(1.,a['U'])) if a['stability_known'] else 0.
        ds=(0.,C(r),C(v),D(r),C(r)+D(r),C(r)+D(r)+U(r),C(r)+D(r)+U(v))
        for k,d in strictzip(out,ds):out[k].append([*b[:5],odds(b[5],SIGNAL_SCORE_DELTA*d)])
    return out,dict(mismatched=sum(i!=j for i,j in enumerate(perm)),
                    cross_scene=sum(records[i]['scene']!=records[j]['scene'] for i,j in enumerate(perm)),n=len(perm))

def cross_fixed_order(reference,amended):
    """Within each image/category retain REF identity order, use alternative score multiset."""
    require(len(reference)==len(amended),'same frozen row count')
    by=defaultdict(list)
    for i,(a,b) in enumerate(strictzip(reference,amended)):
        require(a[:5]==b[:5],'no positional/class change')
        by[a[0]].append(i)
    y=[list(v) for v in reference]
    for ix in by.values():
        old=sorted(ix,key=lambda i:(-reference[i][5],i))
        s=sorted((amended[i][5] for i in ix),reverse=True)
        for i,w in strictzip(old,s):y[i][5]=w
    return y
