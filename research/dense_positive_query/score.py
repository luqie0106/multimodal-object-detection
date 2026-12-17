"""Borrow original Dense/R20 exact B700 matcher and fixed 2:4:4 pool scorer."""
from pathlib import Path
import os, sys
from collections import Counter
import numpy as np
import json

ROOT=Path.cwd()
JOB=Path(__file__).resolve().parent.parent
RUN=ROOT/'runs/research'
REUSE=RUN/'ap-preservation-a-20261216a'
DENSE=RUN/'ecdet-dense-a700-20261216a-mosaiclog'
sys.path.insert(0,str(REUSE))
import assess as S
from decode import FILES
from assess import C, TS, ledger
from e05_competition_eval import top_predictions

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for f in ('assess.py','decode.py','matching.py'):
        assert C.sha(REUSE/f)==dict((v,k) for k,v in (line.split() for line in (REUSE/'frozen.sha256').read_text().splitlines()))[f]
    assert (REUSE/'source').read_text().strip()=='3ba14d256df4f42c2d770028578d1e72d3bb87ab'
    assert C.sha(C.SPLITS['B'])=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    st=[C.read(JOB/arm/'train.json') for arm in ('C','P')]
    assert st[0]['order']==st[1]['order'] and st[0]['sample_payload_sha256']==st[1]['sample_payload_sha256']
    assert st[0]['updates']==st[0]['ema_updates']==st[1]['updates']==st[1]['ema_updates']==700
    assert st[0]['added_queries']==0<st[1]['added_queries']
    settings=[C.read(JOB/arm/'settings.json') for arm in ('C','P')]
    assert {k:v for k,v in settings[0].items() if k!='arm'}=={k:v for k,v in settings[1].items() if k!='arm'}
    stems,gt,_=C.annotation('B')
    _,groups,boot,masks=C.partition(stems,gt,'B')
    scenes=sorted(set(groups.values())); g=np.array([groups[s] for s in stems])
    weights=np.vstack([np.ones(700,int),boot,*masks.values(),*[g!=x for x in scenes]])
    assert weights.shape==(896,700)
    counts=np.asarray([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    assert counts.sum()==5296
    def native(path,sha):
        assert C.sha(path)==sha
        return C.candidates(path,stems)
    keys={(s,k):i for i,(s,k) in enumerate((s,k) for s in stems for k in range(len(gt[s])))}
    srcs={k:native(*FILES[k]) for k in 'RD'}
    srcs['Dense']=native(DENSE/'B-native.json',C.read(DENSE/'export.json')['native_sha256'])
    for a in ('C','P'):
        srcs[a]=native(JOB/a/'B-native.json',C.read(JOB/a/'native.json')['native_sha256'])
    ledger.Counter=Counter
    r={};covers={}
    for arm in ('Dense','C','P'):
        alone={}; pool={}; cover=[]
        for s in stems:
            alone[s]=top_predictions(srcs[arm][s])
            boxes,_,_=C.trace([srcs[k][s] for k in (arm,'R','D')],(2,4,4),verify=False)
            pool[s]=top_predictions(boxes)
            gg=np.array([[b.category,*b.xyxy] for b in gt[s]]).reshape(-1,5)
            cover.append([S.overlap(np.array([[b.category,*b.xyxy] for b in srcs[k][s]]).reshape(-1,5),gg)
                                  .max(0,initial=0) for k in (arm,'R','D')])
        for suffix,items in (('native',alone),('pool',pool)):
            k=arm+'_'+suffix
            r[k]=S.assess_arm(items,gt,stems,weights,counts,keys,None,k)
        covers[arm]=np.concatenate(cover,axis=1)[...,None]>=TS
    sealed=np.load(DENSE/'B-ledger.npz')
    assert np.array_equal(sealed['AUX_ap'],r['Dense_pool']['ap']) and np.array_equal(sealed['Fplus_ap'],r['Dense_native']['ap'])
    contrasts={f'{a}-{b}_{k}':S.summary(r[f'{a}_{k}']['ap']-r[f'{b}_{k}']['ap'],scenes)
               for a,b in (('P','C'),('P','Dense'),('C','Dense')) for k in ('pool','native')}
    ap=r['P_pool']['ap']-r['C_pool']['ap']
    parent_delta=float(r['P_pool']['ap'][0,0]-r['Dense_pool']['ap'][0,0])
    ci=np.quantile(ap[1:601,0],[.025,.975])
    gate='REVIEW_ONLY' if ap[0,0]>0 and parent_delta>0 and ci[0]>0 else 'UNCONFIRMED_POSITIVE' if ap[0,0]>0 else 'STOP'
    hp=r['P_pool']['winners']>=0
    hc=r['C_pool']['winners']>=0
    pc,old=covers['P'],covers['C']
    novel=pc[0]&~old.any(0)
    ledger_doc=dict(new_correct_native_hypotheses=novel.sum(0).tolist(),
        new_converted_pool_matches=(novel&hp&~hc).sum(0).tolist(),rescued=(hp&~hc).sum(0).tolist(),
        damaged=(hc&~hp).sum(0).tolist(),damage_collateral_other_family=(hc&~hp&old[1:].any(0)).sum(0).tolist())
    np.savez_compressed(JOB/'arrays.npz',**{k+'_'+v:x for k,q in r.items() for v,x in q.items()},**covers)
    data=dict(decision=gate,domain='B700',contrasts=contrasts,ledger=ledger_doc,thresholds=TS,
              folds=(ap[601:606,0]>0).tolist(),total_delta=float(ap[0,0]),parent_delta=parent_delta,CI95=ci,
              arms={k:dict(ap=S.summary(v['ap'],scenes),classes=v['per_class']) for k,v in r.items()})
    with (JOB/'report.tmp').open('x') as f:json.dump(data,f,default=lambda x:x.tolist(),allow_nan=False,indent=2)
    (JOB/'report.tmp').replace(JOB/'report.json')
if __name__=='__main__':main()
