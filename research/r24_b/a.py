from ledger import *
from itertools import combinations

def error(z):
    C=z.reshape(-1,3)
    g=C.T@C/len(C)
    diag=np.diag(g)
    pair=np.asarray([diag[i]+diag[j]-2*g[i,j] for i,j in combinations(range(3),2)])
    v=pair.sum()/2-pair[::-1]
    b=diag-v
    solve=np.linalg.solve(g,np.ones(3))
    common=b.mean()
    h=1/(1/v).sum()
    return dict(C=g,v=v,delta_RD=b[1:]-b[0],label_opt=solve/solve.sum(),trihat=h/v,common=common,share=common/(common+h))

def structure(d):
    sel=[];im=[];strict=[]
    for c in d.train:
        if len(set(c.a[:,3]))!=3:continue
        p=np.array([max((r for r in c.a if r[3]==j),key=lambda r:r[1])[4:] for j in range(3)])
        sel.append(((p-c.gt)/np.tile(c.ref.xywh[2:],2)).T)
        im.append(d.index[c.stem]);strict.append(min(iou(p[i],p[j]) for i,j in combinations(range(3),2))>=.75)
    out={}
    for label,m in [('M',np.ones(len(im),bool)),('M75',np.array(strict))]:
        sub=out[label]=dict(n=int(sum(m)))
        x=np.array(sel)[m]
        a=[];t=[]
        for w in d.w[:601]:
            z=np.repeat(x,w[np.array(im)[m]],axis=0)
            a.append(error(z));t.append(error(clip95(z)))
        for k,r in [('raw',a),('clip',t)]:
            sub[k]={f:stat([v[f] for v in r]) for f in a[0]}
    return out

def main():
    # Capture the pre-Top100 traces during R22's single native replay, no second W0.
    orig=C.trace; rec=[]
    def trace(per,ww,verify=True):
        p,m,v=orig(per,ww,False)
        rec.append((per,list(zip([(b,None) for b in p],m))))
        return p,m,v
    C.trace=trace
    d=R.initialize()
    C.trace=orig
    out=base(d);out['assets']=d.info
    out['parity']=float(abs(d.ref_ap[0]-R.read(C.RESULT/'D1_W0.json')['ap']).max())
    assert out['parity']<1e-8
    out['structure']=structure(d); save('a1',out)
    base0=record(d,'W0',d.ref,out)
    ww=[2.,4.,4.]
    for j,label in enumerate('FRD'):
        keep=[k for k in range(3) if k!=j]
        doc=out['ledger'][label]={}
        pred={arm:{} for arm in ('FULL','GEO','SCORE','RECALL','SET')};counts=Counter()
        for s,(per,tr) in zip(d.stems,rec):
            pred['FULL'][s]=orig([per[k] for k in keep],[ww[k] for k in keep],False)[0][:100]
            r,c,_=rows(*zip(*tr),ww,{j});counts+=c
            for k in r:pred[k][s]=r[k]
        doc['counts']=counts
        for k,p in pred.items():record(d,k,p,doc,base0,1 if k=='SET' else -1)
        save('a_progress',out)
    save('a',out)

if __name__=='__main__':main()
