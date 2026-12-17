import sys,os,time,json,gzip
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'kiro-hg1-next-20261213a'))
from shared import *
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and os.sched_getaffinity(0)=={7}
NAME='P13E2'
HG1=H
T=SimpleNamespace(E=E)
H1=SimpleNamespace(CLASSES=CLASSES)
SCORE=run/'scores'/(NAME+'.json.gz')
G1=orig.parent
ARMS=('REF','M','N','D','V-only')
h3=out.parent/'r22-r-h3-screen-20261215/source/h3_screen/run.py'
assert C.sha(h3)=='0314ec04da5d32ece89df9826e1012485b92194ef30609d38b0277a26aa35927'
def fixed_seats(G,prim,ev,size):
    alt=HG1.sam_alt(ev)
    # Reuse HG1 hypothesis builder; reproduce its vector validity mask solely to retain parent ordinals.
    w,h=size
    a=np.array(alt,float)
    a=np.stack([np.clip(a[:,0],0,w),np.clip(a[:,1],0,h),np.clip(a[:,2],0,w),np.clip(a[:,3],0,h)],1)
    ok=np.isfinite(a).all(1)&np.asarray([G.valid_box(b) for b in prim])
    ok&=(a[:,2]>a[:,0])&(a[:,3]>a[:,1])
    overlap=np.zeros(len(prim)); pixels=G.to_pixel(prim,size)
    if ok.any():overlap[ok]=HG1.pairwise_iou(pixels[ok],a[ok]).diagonal()
    idx=np.flatnonzero(ok&(overlap>=.5)&(overlap<.995))
    extra=HG1.hedges(prim,alt,size,.03,.5,.995)
    assert len(idx)==len(extra)
    parent={id(b):i for i,b in enumerate(prim)}
    for j,b in zip(idx,extra):
        assert b.category==prim[j].category and b.confidence==prim[j].confidence*.03
        assert b.xywh==G.to_box(a[j],size,prim[j]).xywh
        parent[id(b)]=int(j)
    seats,flags=HG1.assemble(prim,extra)
    return seats,flags,[parent[id(b)] for b in seats],len(extra)

def make_hs(G,L,B,d,dims,before,score,why):
    ev={s:G.read_evidence(G1/'evidence',s,{NAME:before},dims[s])[NAME] for s in d.stems}
    geometry={s:L.apply_rows(before[s],ev[s],dims[s],{'intensity':.33,'groups':'global'})[0] for s in d.stems}
    maps,basis=B.score_maps(geometry,before,T.E.unpack(P.read(SCORE)),d.stems)
    assert basis=='REF'
    prim=B.rescore(geometry,maps)
    arms={k:{} for k in ARMS}; counts=Counter(); affected=Counter(); classes={k:Counter() for k in H1.CLASSES}; changes=Counter(); drift=0.
    for s in d.stems:
        evidence=ev[s]
        q=G.iou_pairs(evidence['prompt'],evidence['sam'])
        q[evidence['area']==0]=1.
        q=np.clip(q,0.,1.)
        def agree(z):return z-.20*np.maximum(z-.001,0.)*(1-q)
        drift=max(drift,float(abs(agree(score[s][0])-maps[s]).max()))
        assert drift<1e-9,(s,drift)
        base,flag,idx,n=fixed_seats(G,prim[s],evidence,dims[s])
        counts.update(hedges_built=n,hedges_in_top100=sum(flag),primaries_displaced=len(prim[s])-len(base)+sum(flag),
                      primaries=len(prim[s]),rows_post_cap=len(base))
        arms['REF'][s]=base
        for j,b,f in zip(idx,base,flag):
            label=('HS:' if f else 'primary:')+why[s][j]
            affected[label]+=1;classes[H1.CLASSES[b.category]][label]+=1
        for k,z in zip(ARMS[1:],score[s][1:]):
            a=agree(z)
            out=[replace(b,confidence=float(a[j]*(.03 if f else 1.))) if why[s][j]=='eligible' else b for b,f,j in zip(base,flag,idx)]
            arms[k][s]=out
            changes[k]+=sum(old.confidence!=new.confidence for old,new in zip(base,out))
    return arms,dict(counts=counts,final_seat_reasons=affected,seat_class_reasons=classes,
                     changed_scores=changes,agree_max_drift=drift)

src=out.parent/'r25-a-b1t-20261215'
ref=C.load_source(R,cfg['sources'][NAME],stems)
doc=P.read(src/'result.json')
s0=src/'scores_locked.npz'
assert C.sha(s0)==doc['frozen']['pred_sha']=='42de9f0a82abeb7cd556b34b18fd6299d7a3ccd96ff4bdc7f434774a5ddd1410'
assert C.sha(SCORE)==prev['reference']['score_bank_sha256'][NAME]
score={};why={}
with np.load(s0) as z:
 assert list(z['arms'])==list(ARMS)
 keys=z['stems'].tolist();off=z['offsets'];scores=z['score'];cls=z['class_ids'];xy=z['xywh']
 assert len(keys)==len(set(keys))==600 and set(keys)==set(stems) and scores.shape==(59968,5)
 for i,s in enumerate(keys):
  sl=slice(off[i],off[i+1]);rr=ref[s]
  assert np.array_equal(cls[sl],[b.category for b in rr])
  assert np.array_equal(xy[sl],[b.xywh for b in rr])
  assert np.array_equal(scores[sl,0],[b.confidence for b in rr])
  score[s]=[a.copy() for a in scores[sl].T]
  why[s]=['eligible']*len(rr)
assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1
arms,diag=make_hs(C,L,B,SimpleNamespace(stems=stems),dims,ref,score,why)
old=prev['sources'][NAME]['arms']['HS']
diag["counts"]["max_per_image"]=max(map(len,arms["REF"].values()))
for k,n in old['counts'].items():assert n==diag['counts'][k]
for k,pred in arms.items():
 for s in stems:assert [(b.category,b.xywh) for b in pred[s]]==[(b.category,b.xywh) for b in arms['REF'][s]]
fp=out/'P13E2-rgbhs.npz'
np.savez_compressed(fp,stems=stems,offsets=np.r_[0,np.cumsum([len(arms['REF'][s]) for s in stems])],
 xywh=[b.xywh for s in stems for b in arms['REF'][s]],classes=[b.category for s in stems for b in arms['REF'][s]],
 scores=np.array([[b.confidence for s in stems for b in arms[k][s]] for k in ARMS]).T,arms=ARMS)
print('Aligned all S0 parents, original SAM/Agree/HS, fixed memberships',diag['counts'],time.process_time(),flush=True)
weights=C.scene_draws(stems,scene,600,20261207)
result={'pool':NAME,'parent':'RGB ECDet, not IRX','source_score_sha':C.sha(s0),'H3_replay_sha':C.sha(h3),'Agree_sha':C.sha(SCORE),'seal':C.sha(fp),'diagnostics':diag,'arms':{}}
for k,pred in arms.items():
 pred={s:top_predictions(pred[s]) for s in stems}
 m,table,_=V.score_table(truth,dims,stems,pred,weights)
 if k=='REF':
  assert all(m[t]==old['metrics'][t] for t in H.KEYS+('by_iou',))
  base,ht=pred,table
 result['arms'][k]=dict(mAP_S0=doc['arms'][k]['AP'][0],mAP_HS=m['mAP50-95']*100,metrics={t:m[t] for t in (*H.KEYS,'by_iou','per_class')},paired_vs_HS=V.paired(table,ht),fold_delta_pp=B.fold_deltas(E,truth,stems,fold,pred,base) if k!='REF' else None)
 print(k,result['arms'][k]['mAP_HS'],result['arms'][k]['paired_vs_HS']['mAP50-95'],time.process_time(),flush=True)
C.write_json(out/'P13E2-rgbhs.json',result)
