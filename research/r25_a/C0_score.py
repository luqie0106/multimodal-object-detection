"""C0 only: lock all unlabelled choices, then measure the frozen H600 opportunity gate."""
import gzip,json,os,pickle,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'r25-a-20261215'))
import A0 as X
from e05_competition_eval import Box, valid_box
from r9_cpu.d2_rt_duplicates_lib import nms

ARMS=('Tq','Tc','N','D32','C32')
SP=('N','D32','C32')

def box(row):
    c,x,y,w,h,p,_=row
    l,t,r,b=np.clip([x-w/2,y-h/2,x+w/2,y+h/2],0,1)
    q=Box(int(c),(float((l+r)/2),float((t+b)/2),float(r-l),float(b-t)),float(p))
    return q if valid_box(q) else None

def masks(raw,t=.50):
    z=raw>=t
    if not z.any():return np.zeros(z.shape[1],dtype=bool)
    return maximum_bipartite_matching(csr_matrix(z),perm_type='row')>=0

def match(gt,rows):
    m=X.similarity(X.pack(rows,False) if all(b.confidence>=.001 for b in rows) else
        np.array([[b.category,*b.xyxy,b.confidence,j] for j,b in enumerate(rows)]).reshape(-1,7),
        np.array([[b.category,*b.xyxy,b.confidence,j] for j,b in enumerate(gt)]).reshape(-1,7))
    q=X.A.assign([tuple(sorted(enumerate(r),key=lambda kv:-kv[1])) for r in m],.5,len(gt))
    return np.isin(np.arange(len(gt)),q),q

def choice(cand,ref):
    prefix=ref[:99] if len(ref)==100 else ref
    sig={(b.category,b.xywh) for b in ref}
    allowed=[b for b in cand if (b.category,b.xywh) not in sig and
              all(o.category!=b.category or X.A.iou(o.xyxy,b.xyxy)<.5 for o in prefix)]
    if not allowed:return ref,False
    alt=allowed[0]
    conf=ref[-1].confidence if ref else float(np.nextafter(np.float32(X.CUTOFF),np.float32(np.inf)))
    return prefix+[Box(alt.category,alt.xywh,conf)],True

def run():
    receipt=X.R.read(OUT/'capture.json')
    p=OUT/receipt['cache']
    assert X.C.sha(p)==receipt['cache_sha'] and receipt['n']==600
    stems,ref,tail,u,dropped,orig,sup,kref=X.inputs()
    del tail,orig,sup
    cand={};seats={};action={};counts={a:Counter() for a in ARMS}
    scales=defaultdict(list);union=[];availability=[]
    with p.open() as f:
        for ln in f:
            r=json.loads(ln);s=r['stem']
            assert s in ref and s not in cand
            cand[s]={};seats[s]={};action[s]={}
            availability.append(r['availability'])
            union.append(r['union_n'])
            for a in ARMS:
                v=r['arms'][a]
                scales[a].extend([(row[4]-row[2])*(row[5]-row[3]) for row in r['seeds'].get(a,[])])
                valid=[(box(row),int(row[6])) for row in v]
                good=[(b,j) for b,j in valid if b is not None]
                before=[(b,j) for b,j in good if b.confidence>=.001]
                order={id(b):j for b,j in before}
                # Index first so native NMS uses the locked input-row tie break.
                arr=[b for b,j in sorted(before,key=lambda t:t[1])]
                after=sorted(nms(arr,.7),key=lambda b:(-b.confidence,order[id(b)]))
                cand[s][a]=after
                counts[a].update(pre=len(v),legal=len(good),below_floor=sum(float(r[5])<.001 for r in v),
                                 above_floor=len(before),NMS=len(after))
                seats[s][a],action[s][a]=choice(after,ref[s])
            seats[s]['clear']=ref[s][:99] if action[s]['C32'] and len(ref[s])==100 else ref[s]
            action[s]['clear']=action[s]['C32'] and len(ref[s])==100
    assert len(cand)==600
    locked=OUT/'locked_unlabelled_seats.pkl.gz'
    with gzip.open(locked,'wb') as f:pickle.dump((seats,action),f,protocol=5)
    locked_sha=X.C.sha(locked)
    # Only now read annotations. No label-derived identities or geometry stored.
    gt,_=X.E.E.truth_inputs(X.root,X.spec,stems)
    _,scene,_,folds=X.C.partition(stems,gt,'H')
    found=defaultdict(Counter); strata=defaultdict(Counter)
    sc=defaultdict(set); ims=defaultdict(set); totals=Counter()
    def remember(k,t,z,s):
        if z:
            found[k][t]+=z
            (sc[f'{k}/{t}']).add(scene[s]);ims[f'{k}/{t}'].add(s)
    before_counts=Counter()
    for ii,s in enumerate(stems):
        old,assignment=match(gt[s],ref[s])
        f=X.pack(ref[s])
        c,g,_=X.arr(gt[s])
        orig=np.vstack([f,*(v[s] for v in u.values()),dropped[s]])
        ov=X.iou_matrix(orig[:,1:5],g)
        have_any=ov.max(0,initial=0)
        hist=(ov*(orig[:,0,None]==c)).max(0,initial=0)
        gap=(~old)&(have_any<.5)
        before_counts.update(F_hit=int(old.sum()),GT=len(gt[s]),Z=int(gap.sum()))
        if gap.any():ims['Z_universe'].add(s);sc['Z_universe'].add(scene[s])
        common=min(len(cand[s][a]) for a in SP)
        totals['equal_count_rows_per_arm']+=common
        totals['images_unequal_space_count']+=int(len({len(cand[s][a]) for a in SP})>1)
        for a in ARMS:
            alt=X.pack(cand[s][a])
            sim=X.iou_matrix(alt[:,1:5],g)*(alt[:,0,None]==c)
            d=~old
            ma=masks(sim[:,d])
            remember(a,'augmentation',int(ma.sum()),s)
            for slug,eligible in [('Z',gap),('class_only',d&(have_any>=.5)&(hist<.5)),('old_same_edge',d&(hist>=.5))]:
                n=int(masks(sim[:,eligible]).sum())
                remember(a,slug,n,s)
                if n:
                    strata[a][('shared' if folds['shared'][ii] else 'new')+'_'+slug]+=n
            for t in (.75,.90,.95):
                remember(a,f'old_position_cross_{t}',int(masks(sim[:,(hist>=.50)&(hist<t)],t).sum()),s)
            if a in SP:
                n=int(masks(sim[:common,gap]).sum());remember(a,'equal_len_Z',n,s)
                remember(a,'equal_len_augmentation',int(masks(sim[:common,d]).sum()),s)
        for a in [*ARMS,'clear']:
            if not action[s][a]:continue
            now,alloc=match(gt[s],seats[s][a])
            new=now&~old; lost=old&~now
            found[a].update(action=1,slot_net_TP=int(new.sum()-lost.sum()))
            remember(a,'slot_gain',int(new.sum()),s);remember(a,'slot_loss',int(lost.sum()),s)
            remember(a,'slot_Z_gain',int((new&gap).sum()),s)
            remember(a,'slot_new_greedy_after_prefix',int(alloc[-1]>=0 and a!='clear'),s)
    assert before_counts==dict(F_hit=3899,GT=4028,Z=12) and len(sc['Z_universe'])==10 and len(ims['Z_universe'])==11
    z=found['C32']['Z']
    gate=dict(Z_at_least_5=z>=5,scenes_at_least_4=len(sc['C32/Z'])>=4,
        two_more_than_N=z-found['N']['Z']>=2,two_more_than_D32=z-found['D32']['Z']>=2,
        exceeds_Tq=z>found['Tq']['Z'],exceeds_Tc=z>found['Tc']['Z'])
    summary={a:{k:int(found[a][k]) for k in ('augmentation','Z','class_only','old_same_edge','equal_len_Z',
        'equal_len_augmentation','old_position_cross_0.75','old_position_cross_0.9','old_position_cross_0.95',
        'action','slot_net_TP','slot_gain','slot_loss','slot_Z_gain')} for a in [*ARMS,'clear']}
    # "clear" has no candidate source, and equal-length applies only to space controls.
    summary['clear']={k:v for k,v in summary['clear'].items() if k.startswith('slot') or k=='action'}
    for a in ('Tq','Tc'):
        for key in ('equal_len_Z','equal_len_augmentation'):summary[a].pop(key)
    av=np.asarray(availability)
    doc=dict(source=os.environ['SRC'],capture_sha=receipt['cache_sha'],locked_sha=locked_sha,ref_sha=kref['refsha'],
        protocol='c8a8633c1524fa77b2533b7abc0b02bdf5bb12e0',cohort=dict(images=600,scenes=len(set(scene.values())),**before_counts),
        stage_counts=counts,availability=dict(fields=['u','Tq_available','Tc_available'],sum=av.sum(0),min=av.min(0),
        quantiles=np.quantile(av,[.25,.5,.75],axis=0),max=av.max(0)),
        seed_area_quantiles={a:np.quantile(v,[0,.25,.5,.75,1]) for a,v in scales.items() if v},
        union_quantiles=np.quantile(union,[0,.25,.5,.75,1]),queries_overlap=receipt['queries_overlap'],controls=summary,
        support_scenes={k:len(v) for k,v in sc.items()},support_images={k:len(v) for k,v in ims.items()},
        subgroup_counts=strata,equal_length=totals,gate=gate,passed=all(gate.values()),C1_executed=False)
    X.R.compact(OUT/'C0.json',doc)
    print(gate,summary,flush=True)

if __name__=='__main__':run()
