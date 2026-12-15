"""B700 only. K1 SET plus Q2-F. GT used only for diagnosis."""
from shared import *
from itertools import groupby
sys.path.insert(0,str(S0))
from replay import menu

def layers(d):
    rg=np.full(len(d.g),np.nan)
    for j,(gt,c,i) in enumerate(zip(d.g,d.gcls,d.gim)):
        member=[]
        for fam in d.streams[i]:
            ov,b=max(((iou(gt,r.xyxy),r.xyxy) for r in fam if r.category==c),key=lambda v:v[0],default=(0,None))
            if ov>=.5:member.append(b)
        if len(member)>=2:rg[j]=(np.ptp(member,axis=0)/np.tile(gt[2:]-gt[:2],2)).max()
    def split(z):
        m=np.nanmedian(z)
        return m,dict(low=z<m,high=z>=m,unsupported=~np.isfinite(z))
    m,r=split(rg)
    ans={'range':r};cuts={'range':m}
    count=np.array([len(row.a) for row in d.rows])
    for k in np.unique(count):
        idx=np.flatnonzero(count==k)
        x=np.stack([d.rows[i].a[:,4:] for i in idx])
        z=np.full(len(d.rows),np.nan)
        z[idx]=(np.median(abs(x-np.median(x,axis=1,keepdims=True)),axis=1)/d.side[idx]).max(1)
        cut,part=split(z)
        name=f'MAD{k}'
        cuts[name]=cut
        ans[name]={a:u[d.best]&(d.best>=0) for a,u in part.items() if a!='unsupported'}
    return ans,cuts

def weighted(d,x,ims):
    n=np.bincount(ims,minlength=700)
    z=np.zeros((700,)+x.shape[1:]);np.add.at(z,ims,x)
    num=d.w@z
    den=(d.w@n).reshape((-1,)+(1,)*(x.ndim-1))
    return stat(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))

def kitagawa(gr,miss,keys,y):
    rows=[]
    for a in ('low','high'):
        v=miss&gr[a]; rows.append((np.bincount(keys[v],minlength=576),np.bincount(keys[v&y],minlength=576)))
    (n,l),(m,h)=rows
    keep=(n*m)>0
    doc=dict(supported=[n[keep].sum(),m[keep].sum()],total=[n.sum(),m.sum()],cells=keep.sum())
    if not keep.any():return doc
    n,l,m,h=[v[keep] for v in [n,l,m,h]]
    lo,hi=l.sum()/n.sum(),h.sum()/m.sum()
    adj=((h/m)*n).sum()/n.sum()
    doc.update(low=lo,high=hi,adjusted_high=adj,explained=(adj-hi)/(lo-hi) if lo!=hi else None)
    return doc

def describe(d,ids,h,sel,after):
    v=(h-d.p[ids])/d.side[ids]
    # Alignment in original .5 matched proposals
    pidx=np.full(len(d.rows),-1,int);pidx[ids]=np.arange(len(ids))
    f=d.orig[:,0];ok=(f>=0)&(pidx[f]>=0)
    e=(d.g[ok]-d.p[f[ok]])/d.side[f[ok]]
    a=v[pidx[f[ok]]]
    doc=dict(aligned_n=ok.sum(),dot_and_norm2=weighted(d,np.c_[(e*a).sum(1),(a*a).sum(1)],d.gim[ok]))
    entered=np.zeros(len(ids),bool);entered[sel]=True
    b=d.best
    prop=(b>=0)&(pidx[b]>=0)
    admitted=prop&entered[pidx[b]]
    linked=align_iou(h[pidx[b]],d.g)*admitted
    anyhit=np.zeros(len(d.g))
    for j in sel:
        i=ids[j]
        for k in d.truth[d.stems[d.im[i]]].get(d.cls[i],()):
            anyhit[k]=max(anyhit[k],iou(h[j],d.g[k]))
    disp=tert(np.linalg.norm(v,axis=1))[pidx[b]]
    disp[~prop]=3
    error=(d.g-d.p[b])/d.side[b]
    for t,k in ((.75,5),(.9,8)):
        miss=d.giou<t;raw=miss&(anyhit>=t);gain=miss&(linked>=t)
        formal=gain&(after[:,k]==b+70000)
        # [t-.01,t), ..., [t-.10,t-.09), [t-.20,t-.10), below.
        gap=np.searchsorted([round(t-j*.01,2) for j in [20,10,*range(9,0,-1)]],d.giou,side='right')
        key=((gap*4+disp)*3+d.garea)*3+tert(d.s)[b]
        td=doc[str(t)]={}
        for name,gr in d.layers.items():
            o=td[name]={}
            for lab,mask in gr.items():
                m=miss&mask
                n=np.array([m.sum(),(m&prop).sum(),(m&admitted).sum(),(m&gain).sum(),(m&formal).sum(),(m&raw).sum()])
                o[lab]=dict(counts=n,p=np.divide(n[1:4],n[:3],out=np.full(3,np.nan),where=n[:3]>0))
            o['mix']=kitagawa(gr,miss,key,gain)
            o['bias']={}
            for c in range(12):
                z=miss&gr['low']&(d.gcls==c)&(b>=0)
                if z.sum()<50:continue
                g=z&gain
                x=weighted(d,error[z],d.gim[z])
                shifts=v[pidx[b[g]]]
                signs=np.sign(x['point'])*np.sign(shifts)
                agrees=(signs>0).sum(0)
                yes=(np.abs(x['point'])>=.01)&(x['ci95'].prod(0)>0)&(g.sum()>0)&(agrees>=.7*g.sum())
                o['bias'][R.CLASSES[c]]=dict(n=z.sum(),rescue=g.sum(),signed_required=x,
                        signs_toward_mean=agrees,signs_toward_own=((shifts*error[g])>0).sum(0),gate=yes)
    return doc

def proposals(d):
    out={k:{} for k in ['SET-F','SET-R','SET-D','Q2-F']}
    for i,r in enumerate(d.rows):
        used=None
        for j,name in enumerate(['SET-F','SET-R','SET-D']):
            z=r.a[:,3]==j
            if z.all() or not z.any():continue
            rep=max(r.a[z],key=lambda row:row[1])
            if .5<=iou(rep[4:],r.ref.xyxy)<.995:
                out[name][i]=rep[4:]
                if j==0:used=(tuple(rep[4:]),rep[1]/rep[2])
        for b in d.streams[i//100][0]:
            if b.category!=r.ref.category:continue
            q=tuple(min(1.,max(0.,x)) for x in b.xyxy)
            if used is not None and (q,b.confidence)==used:
                used=None
                continue
            if .5<=iou(q,r.ref.xyxy)<.995:
                out['Q2-F'][i]=q
                break
    return out

def main():
    d,out=init(True)
    d.layers,out['split']=layers(d)
    k1=R.read(K1/'a.json')
    ledger=out['ledger']
    cache={}
    if (HERE/'mh0_partial.json').exists():ledger.update(R.read(HERE/'mh0_partial.json')['ledger'])
    for src,p in proposals(d).items():
        ids=np.asarray(list(p));h=np.stack(list(p.values()))
        b=d.p[ids];w=d.side[ids];v=(h-b)/w
        g=np.random.default_rng(20261216).standard_normal(v.shape)
        rand=g*(np.linalg.norm(v,axis=1)/np.linalg.norm(g,axis=1))[:,None]
        perm=cycle(d,ids)
        variants={'REAL':h,'MIRROR':2*b-h,'RAND':b+rand*w,'PERM':b+v[perm]*w}
        if src in ledger:
            R.info('reuse',src)
            # Rebuild only the missing reusable proposal cache, not the score.
            bad=np.logical_or.reduce([~legality(x) for x in variants.values()])
            for x in variants.values():x[bad]=h[bad]
            chosen=[]
            for i in range(700):
                jj=np.flatnonzero(ids//100==i)
                order=np.argsort(-np.r_[d.s[100*i:100*i+100],d.s[ids[jj]]*.03],kind='stable')[:100]
                chosen.extend(jj[order[order>=100]-100])
            assert len(chosen)==ledger[src]['seats']
            cache[src+'_parents']=ids;cache[src+'_entered']=np.array(chosen);cache[src+'_versions']=np.stack(list(variants.values()))
            continue
        doc,a,sel=seats(d,ids,variants)
        doc.update(singletons=(perm==np.arange(len(ids))).sum(),
                   contrasts={k:compare(a,'REAL',k) for k in [*list(variants)[1:],'NONE']},
                   diagnosis=describe(d,ids,h,sel,a['REAL'][1]))
        if src.startswith('SET'):
            old=k1['ledger'][src[-1]]['SET']['actual']['point']
            doc['K1_error']=np.max(np.abs(a['REAL'][0][0]-old))
        m=doc['contrasts']['MIRROR']
        point=m['delta']['point'][:2];lo,hi=m['delta']['ci95'][:,:2];wins,loss,pval=m['mc']['strict']
        dv=doc['contrasts']['PERM']['delta']['point'][:2]
        doc['gate']=dict(direction=(point[1]>=.03 and lo[1]>0 and point[0]>=0 and wins>loss and pval<.0025 and (dv>0).all()),
            lottery=((abs(point)<.03).all() and pval>=.0025),mirror=((point<=-.03)&(hi<0)))
        ledger[src]=doc
        R.info(src,point,lo,hi,wins,loss,pval,doc['gate'])
        cache[src+'_parents']=ids;cache[src+'_entered']=sel;cache[src+'_versions']=np.stack(list(variants.values()))
        L.save('mh0_partial',out)
    # S0: only admissions were saved. Restore all legal proposals, use saved coins for every admitted one.
    x=np.load(S0/'menu.npz')
    draws={i*100+j:k for (i,j),k in zip(x['parent'],x['uniform'])}
    sel0={}
    for i,s in enumerate(d.stems):
        seen=set()
        for j,b in enumerate(d.ref[s]):
            if b.category in seen:continue
            seen.add(b.category)
            choices=menu(b);idx=i*100+j
            if choices:sel0[idx]=choices[draws.get(idx,next(iter(choices)))].xyxy
    ids=np.array(list(sel0))
    d0,a,sel=seats(d,ids,dict(uniform=np.asarray(list(sel0.values()))))
    assert set(ids[sel])==set(draws)
    d0['ref_err']=abs(a['uniform'][0][0,0]-R.read(S0/'S0.json')['arms']['uniform']['ap'][0])
    out['S0']=d0
    out.update(direction=[k for k,r in ledger.items() if r['gate']['direction']],lottery=all(r['gate']['lottery'] for r in ledger.values()))
    np.savez(HERE/'mh0_seats.npz',**cache)
    L.save('mh0',out)

if __name__=='__main__':main()
