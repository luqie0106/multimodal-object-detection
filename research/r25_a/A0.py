"""R25-A A0: lock menus without labels, then aggregate E05, capacity and slot envelope on H."""
from pathlib import Path
import os, sys, pickle, gc
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
out=Path(__file__).resolve().parent
k1=out.parent/'r24-b-k1-20261215'
sys.path[:0]=[str(k1),str(out.parent/'round18-e0-20261214b')]
from ledger import R,C,valid_box,base,stat
import e0 as E
from r9_cpu.util import arr,iou_matrix
from e05_competition_eval import score_competition,ap101
from postproc_eval import CUTOFF
T=R.T
root=Path.cwd()
A,R45=R.A,E.Ev
spec=R.read(root/'mmd_r38_r39_v16.json')
four=['ECDet-raw','RF-native-Final','C4-90','R7']

def pack(rows,strict=False):
    return np.array([[b.category,*b.xyxy,b.confidence,j] for j,b in enumerate(rows)
        if valid_box(b) and (b.confidence>CUTOFF if strict else b.confidence>=.001)],float).reshape(-1,7)

def similarity(x,z):
    return iou_matrix(x[:,1:5],z[:,1:5])*(x[:,0,None]==z[None,:,0])

def inputs():
    # E0.setup loader subset; no labels, heads, prior scoring or reranking here.
    tag=E.pools['P13E2']
    stems=[p.stem for p in R45.validation_images(R45.checked(root,spec['manifest']),root)]
    path=E.historical/tag/'predictions.json.gz'
    kref=R.read(k1/'b_ref.json')
    assert C.sha(path)==kref['refsha']
    saved=E.E.unpack(E.P.read(path))
    ref={s:saved[s] for s in stems}
    with (k1/'traces.pkl').open('rb') as h: trace=pickle.load(h)
    assert all([b for b,_ in trace[s][0][:100]]==ref[s] for s in stems)
    tail={s:pack([b for b,_ in trace[s][0][100:]]) for s in stems}
    del trace
    u={}
    load=lambda bank:{s:pack(bank[s]) for s in stems}
    for r in R45.source_records(root,spec)[0]:
        u[r['name']]=load(R45.load_bank(root,r,stems))
    source=E.P.read(root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')['inputs']
    cfg=E.P.read(root/'research/r44_production/recipes.json')['contexts'][E.C.CTX['V38'][0]]
    for n in cfg['additions']:
        bank=R45.load_bank(root,source[n],stems)
        inp={s:E.nms(bank[s],cfg['c4_nms'] if n=='C4' else .7) for s in stems}
        u[n]=load(inp)
        if n=='Best':best={s:pack(inp[s],True) for s in stems}
        if n=='C4':c4={s:pack(E.nms(bank[s],.9),True) for s in stems}
        del bank,inp
    for n in ('R45Final','R45Best'):
        p=root/f'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared/{n}-nms70.json.gz'
        assert C.sha(p)==source[n]['cache_sha256']
        u[n]=load(E.E.unpack(E.P.read(p)))
    assert C.sha(C.EH)==R.read(k1/'inputs.json')['ecdet_raw_sha']
    raw=E.E.unpack(E.P.read(C.EH)['rows'])
    ec={};dropped={};sup={};u['ECDet']={}
    for s in stems:
        x=ec[s]=pack(raw[s])
        idx={id(b):j for j,b in enumerate(raw[s])}
        keep=E.nms([b for b in raw[s] if b.confidence>=.001],.7)
        keepids=[idx[id(b)] for b in keep if valid_box(b)]
        z=u['ECDet'][s]=x[np.isin(x[:,6],keepids)]
        diff=dropped[s]=x[~np.isin(x[:,6],keepids)]
        byrow={int(r[6]):r for r in z}
        if len(diff):
            ranked=np.stack([byrow[i] for i in keepids])
            hits=similarity(diff,ranked)>.7
            assert hits.any(1).all()
            sup[s]=np.c_[diff[:,6],ranked[hits.argmax(1),6]].astype(int)
        else:sup[s]=np.empty((0,2),int)
    assert len(u)==25 and list(u)==[n for n,w in kref['streams']]
    # Same native row can be visible through both the WBF and supplemental path.
    # Deduplicate identical source rows; across distinct streams preserve identity.
    for s in stems:
        seen={tuple(r[:6]) for r in u['C4'][s]}
        u['C4'][s]=np.vstack([u['C4'][s],np.asarray([r for r in c4[s] if tuple(r[:6]) not in seen]).reshape(-1,7)])
        assert {tuple(r[:6]) for r in best[s]}<={tuple(r[:6]) for r in u['Best'][s]}
    return stems,ref,tail,u,dropped,[ec,u['RF-native-Final'],c4,u['R7']],sup,kref

def menu(stems,ref,orig,sup):
    acts={};blocked={};store={};counts=Counter()
    for s in stems:
        f=pack(ref[s]);p=f[:99] if len(f)==100 else f
        assert len(f)==len(ref[s])
        src=[bank[s] for bank in orig]
        sig={tuple(r[:5]) for r in f}
        rows=np.vstack(src); ids=np.repeat(np.arange(4),list(map(len,src)))
        support=np.column_stack([(similarity(rows,w)>=.5).any(1) for w in src])
        multiple=support.sum(1)>=2
        novel=np.array([tuple(r[:5]) not in sig for r in rows],bool)
        near=(similarity(rows,p)>=.5).any(1)
        ok=multiple & novel & ~near
        acts[s]=rows[ok];blocked[s]=rows[multiple & novel & near]
        counts.update({n:int(np.sum(ok&(ids==i))) for i,n in enumerate(four)})
        store[s]=(np.c_[ids[ok],rows[ok,6]].astype(int),sup[s])
    with (out/'unlabelled.pkl').open('wb') as h:pickle.dump(dict(order=four,menu_and_raw_suppression=store),h,protocol=5)
    R.info('unlabelled menu locked',counts)
    return acts,blocked,counts

def maxmatch(m,t):
    edges=m>=t
    if not edges.any():return 0
    if edges.sum(1).max()<=1:return int(edges.any(0).sum())
    return int((maximum_bipartite_matching(csr_matrix(edges),perm_type='column')>=0).sum())

def boundap(d,seq,nc):
    # Optional slots with no TP are *omitted* at this class/threshold, not counted as FPs.
    aps=np.zeros((len(d.w),12,10))
    for c,records in enumerate(seq):
        records.sort(key=lambda x:-x[0])
        im=np.array([i for _,i,bits in records],int)
        bits=np.array([bits for _,i,bits in records])
        n=d.w@nc[:,c]
        for t,b in enumerate(bits.T):
            seen=b>=0
            flag=b[seen]>0
            ids=np.flatnonzero(flag)
            aps[:,c,t]=R.paired(d.w,n,im[seen],ids,np.r_[0,np.full(10,len(ids),int)])[:,0]
            assert abs(aps[0,c,t]-100*ap101(flag,int(n[0])))<1e-8
    return aps

def evaluate(stems,ref,tail,u,dropped,acts,blocked,counts,kref):
    gt,_=E.E.truth_inputs(root,spec,stems)
    _,sc,draws,masks=C.partition(stems,gt,'H')
    d=SimpleNamespace(gt=gt,groups=sc,stems=stems,draws=draws,masks=masks)
    doc=base(d)
    doc.update(source_ref=kref['refsha'],streams=kref['streams'],thresholds=T,actions_by_source=counts,
               action_images=sum(bool(len(a)) for a in acts.values()),native_rows={k:sum(map(len,v.values())) for k,v in u.items()},
               suppressed=sum(map(len,dropped.values())),output_count_hist=dict(Counter(map(len,ref.values()))))
    doc.pop('metrics');doc.pop('ledger')
    nc=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    F=[[] for _ in range(12)];U=[[] for _ in range(12)]
    gaps=defaultdict(Counter);scenes=defaultdict(set);images=Counter();cap=np.zeros((3,5),int)
    cols=['F_greedy','F_max','FU_max','FUplus_max','same_edge_GT']
    def register(name,filt):
        if filt.any():
            scenes[name].add(sc[s]);images[name]+=1
            for group in ('all','shared' if masks['shared'][i] else 'new'):
                gaps[group][name]+=int(filt.sum())
    for i,s in enumerate(stems):
        rows=ref[s];a=acts[s];full=len(rows)==100
        q=len(rows)-int(full and len(a)>0)
        conf=rows[-1].confidence if rows else float(np.nextafter(np.float32(CUTOFF),np.float32(np.inf)))
        c,g,_=arr(gt[s]);f=pack(rows)
        v=np.vstack([b[s] for b in u.values()])
        # Distinct output rows and native-source rows; union is not a deployable seat count.
        z=np.vstack([f,v,dropped[s]])
        allov=iou_matrix(z[:,1:5],g)
        same=allov*(z[:,0,None]==c)
        fm=same[:len(f)];fu=same[:len(f)+len(v)]
        # Stable E05 per-image assignment; E05 per-class score parity checked below.
        tab=[tuple(sorted(enumerate(r),key=lambda kv:-kv[1])) for r in fm]
        assigned=np.stack([A.assign(tab,t,len(g)) for t in T],1)
        for j,b in enumerate(rows):
            record=(b.confidence,i,(assigned[j]>=0).astype(int))
            F[b.category].append(record)
            if j<q:U[b.category].append(record)
        for l,h in enumerate((0,5,8)):
            t=T[h]
            cap[l]+=[(assigned[:,h]>=0).sum(),maxmatch(fm,t),maxmatch(fu,t),maxmatch(same,t),(same>=t).any(0).sum()]
        idx=np.arange(len(g))
        miss=~np.isin(idx,assigned[:,0])
        ef=(fm>=.5).any(0);eu=(fu>=.5).any(0);ep=(same>=.5).any(0)
        other=(allov>=.5).any(0)
        def edge(w):
            return ((iou_matrix(w[:,1:5],g)>=.5)&(w[:,0,None]==c)).any(0)
        register('miss',miss);register('F_edge',miss&ef)
        register('extra',miss&~ef&ep);register('D_only',miss&~eu&ep)
        register('extra_tail101',miss&~ef&ep&edge(tail[s]))
        register('no_same_other',miss&~ep&other);register('no_any',miss&~other)
        register('near_blocked',miss&edge(blocked[s]));register('near_blocked_only',miss&edge(blocked[s])&~edge(a))
        register('legal_edge',miss&edge(a))
        if not len(a):continue
        # Unmatched by the immutable prefix, including an evicted GT if applicable.
        options=np.vstack([f[q:],a])
        m=iou_matrix(options[:,1:5],g)*(options[:,0,None]==c)
        possible=np.zeros((12,10),bool)
        for h,t in enumerate(T):
            free=~np.isin(idx,assigned[:q,h])
            hit=(m[:,free]>=t).any(1)
            possible[options[hit,0].astype(int),h]=True
            if h==0 and (assigned[q:,0]<0).all() and hit.any():
                register('net_plus_one_reachable',miss&edge(a))
        for k in np.flatnonzero(possible.any(1)):
            U[k].append((conf,i,np.where(possible[k],1,-1)))
    ref_ap=boundap(d,F,nc);upper=boundap(d,U,nc)
    true=100*A.read_ap(score_competition(gt,ref))
    assert abs(true-ref_ap[0]).max()<1e-8 and (upper>=ref_ap-1e-8).all()
    assert abs(true.mean()-60.36018883734948)<1e-8 and cap[0,0]==3899
    def metric(a):
        return np.c_[a.mean((1,2)),a[:,d.keep].mean((1,2)),a.mean(1)]
    diff=metric(upper-ref_ap)
    benefit=diff[0,0]>=.10;support=len(scenes['net_plus_one_reachable'])>=10
    space=gaps['all']['no_any']>=12 and len(scenes['no_any'])>=8
    doc.update(capacity_columns=cols,capacity=cap,capacity_at=[.5,.75,.90],
        counts=gaps,images=images,scenes={k:len(v) for k,v in scenes.items()},
        metrics=['mAP12','mAP10']+C.METRICS[1:],REF=stat(metric(ref_ap)),upper=stat(metric(upper)),
        REF_by_class=true,upper_by_class=upper[0],delta=stat(diff),
        delta97_5=np.quantile(diff[1:601],[.0125,.9875],axis=0),
        exclude_best2_mean=np.sort((upper[0]-true).mean(1))[:-2].mean(),
        A1_gate=dict(benefit=bool(benefit),support=support,passed=bool(benefit and support)),C_gate=space)
    R.compact(out/'A0.json',doc)
    R.info('A0',diff[0,:2],doc['A1_gate'],space)

if __name__=='__main__':
    stems,ref,tail,u,dropped,orig,sup,kref=inputs()
    acts,blocked,counts=menu(stems,ref,orig,sup)
    del orig,sup
    gc.collect()
    evaluate(stems,ref,tail,u,dropped,acts,blocked,counts,kref)
