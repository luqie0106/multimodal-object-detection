"""Read only: run on TX from the MMD checkout; emit aggregate JSON to stdout.
No model inference, candidate editing, publication, bootstrap or fusion.
"""
import ast
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

D = Path(os.environ["MMD_BOXES_REVIEW_ROOT"]).resolve()
R = D / "out/regions"
P = R / "pool"
sys.path.insert(0, str(D / "src"))
from box_score import ground, baseline
import e05_competition_eval as E

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def loadgz(p):
    with gzip.open(p,"rt") as f:
        return json.load(f)
def tt(m):
    return m.sum(0).tolist()
def equal(a,b):
    np.testing.assert_array_equal(a,b)
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
def geo(g,rows):
    target=np.array([b.xyxy for b in g]).reshape(-1,4)
    target_cls=np.array([b.category for b in g])
    preds=np.asarray(rows,dtype=float).reshape(-1,6)
    xy,wh=preds[:,1:3],preds[:,3:5]
    b=np.column_stack([xy-wh/2,xy+wh/2])
    inter=np.maximum(0,np.minimum(target[:,None,2:],b[:,2:])-np.maximum(target[:,None,:2],b[:,:2])).prod(-1)
    union=(target[:,2:]-target[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)-inter
    v=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    v*=target_cls[:,None]==preds[:,0]
    return v
def match(g,rows):
    v=geo(g,rows)
    w=np.full((len(g),10),-1)
    for j in sorted(range(len(rows)),key=lambda j:-rows[j][-1]):
        gg=np.flatnonzero(v[:,j]>=.50)
        for i in gg[np.argsort(-v[gg,j],kind="stable")]:
            # Once an earlier best available GT took this prediction at a threshold, skip that threshold.
            can=(v[i,j]>=th)&(w[i]<0)&~(w[gg]==j).any(0)
            w[i,can]=j
    return w
seal=read(P/"before-labels.json")
summary=read(P/"summary.json")
audit=read(R/"audit-pools.json")
assert not seal['labels_read'] and seal['export']==read(R/'sealed.json') and seal['append_weight']==2
assert len(seal['assets'])==len(list(P.glob('*.npz')))==len(list(P.glob('*-noGT.json.gz')))==15
_,stems,gt,_,_,novel=ground(np,E)
th=np.array(E.IOU_THRESHOLDS)
assert len(stems)==600 and len(novel)==145 and len(E.CLASSES)==12
ledger_path=Path.home()/'projects/mmd/runs/research/dot62-blank-search-20261221/mature-ledger.json'
assert digest(ledger_path)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
ledger=read(ledger_path)
order=[(s,i,b) for s in stems for i,b in enumerate(gt[s])]
assert len(order)==4028==len(ledger)
for (s,i,b),r in zip(order,ledger):
    assert (s,i,E.CLASSES[b.category])==(r['s'],r['i'],r['c'])
    close(b.xywh,r['bbox'])
h={}; metrics={}; outcome={}; outcome['cells']=metrics
for k,row in seal['export']['arms'].items():
    p=R/(k+'.json.gz')
    assert digest(p)==row['sha256']
    raw=loadgz(p)
    assert set(raw)==set(stems) and sum(map(len,raw.values()))==row['rows']
    h[k]=np.concatenate([(geo(gt[s],raw[s]).max(1,initial=0)[:,None]>=th) for s in stems if gt[s]])
    equal(tt(h[k]),audit['arms'][k]['same'])
wins={}
for key, expected in seal['assets'].items():
    dom,k=key.split('-')
    p=P/(key+'-noGT.json.gz')
    assert digest(p)==expected
    rows=loadgz(p); assert set(rows)==set(stems)
    preds={s:[E.Box(int(r[0]),tuple(r[1:5]),r[5]) for r in rows[s]] for s in stems}
    assert all(len(v)<=100 and all(map(E.valid_box,v)) for v in preds.values())
    official=E.score_competition(gt,preds)
    official_n=E.score_competition({s:gt[s] for s in stems if s in novel},{s:preds[s] for s in stems if s in novel})
    ap=100*official['mAP50-95']; grid=100*np.array([list(official['per_class'][c]['by_iou'].values()) for c in E.CLASSES])
    with np.load(P/(key+'.npz'),allow_pickle=False) as a:
        assert a['original_e05_verified'] and a['stems'].tolist()==stems
        close(a['per_class'],grid); close(a['ap'][0,0],ap); close(a['ap'][606,0],100*official_n['mAP50-95']); close(summary['scores'][key]['pct'][0],ap)
        rebuilt=np.concatenate([match(gt[s],rows[s]) for s in stems if gt[s]])
        equal(a['winners'],rebuilt)
        wins[key]=rebuilt>=0
    metrics[key]={'mAP_pct':ap,'novel145_mAP_pct':100*official_n['mAP50-95'],'npz_sha256':digest(P/(key+'.npz')),'candidate_sha256':expected}
for dom in ('P2E2','P13E2'):
    old=baseline(np,stems,dom+'-A')['winners']>=0
    equal(old,np.array([r[dom]['wins'] for r in ledger])>0)
    strict=np.array([r[dom]['any'] for r in ledger])[:,None]<th
    for k in h:
        y=wins[dom+'-'+k]; plus=y&~old; minus=old&~y
        d=audit[dom][k]
        for a,b in [(plus,'gained'),(minus,'lost'),(h[k]&strict,'strict'),(plus&h[k]&strict,'strict_gain')]:
            equal(tt(a),d[b])
    for n,o in [('GT','GS'),('GT','F'),('CT','CS'),('CT','F')]:
        y=wins[dom+'-'+n]; x=wins[dom+'-'+o]
        d=audit['pairs'][n+'-'+o][dom]
        equal(tt((h[n]&~h[o])&y&~x),d['new_same_and_gain'])
        equal(tt(old&x&~y),d['broke_parent']);equal(tt(old&~x&y),d['saved_parent'])
        equal(tt(~old&~x&y),d['additional_gain']);equal(tt(~old&x&~y),d['forfeit_gain'])
# Swin: validate original readout without a new fit/model forward.
import torch
sw=D/'out/swin'; swj=read(sw/'result.json')
record=ast.literal_eval((D/'swin-check.log').read_text().strip().splitlines()[-1])
assert record==swj['results']
err=[[],[]]; scen=set(); ng=nr=0
for i,dg in enumerate(swj['input_digests']):
    p=sw/f'{i}.pt';assert digest(p)==dg
    a=torch.load(p,map_location='cpu',weights_only=True)
    assert a['scene'] not in scen;scen.add(a['scene'])
    ids=torch.where(a['overlap']>=.5)[0]
    err[i%2].append((a['delta'][ids,a['cat'][ids]].double()-a['target'][ids].double()).abs())
    ng+=len(a['gt']);nr+=len(a['proposal'])
for i,z in enumerate(record):
    u=torch.cat(err[i]);assert len(u)==z['held_rows'];close(u.mean().item(),z['native_mae'])
assert (len(scen),ng,nr)==(24,143,6144)
outcome.update(verified_target_rows=4028,ious=th.tolist(),classes=list(E.CLASSES),cells_verified=15,
    exact_winner_cells=15*4028*10,official_class_iou_cells=15*12*10,original_log_sha256=digest(D/'region-pool-r1.log'),
    epoch_files={s:len(list((D/'out'/s).glob('epoch-*.pt'))) for s in ('regions','vote','split','landing','transfer','direct')},
    swin={'extraction_sha256':digest(sw/'extract.json'),'results_sha256':digest(sw/'result.json'),'result':record,
          'cache_digests_matched':24,'ground_truths':ng,'proposal_rows':nr,'new_network_forwards':0,'new_ridge_fits':0})
print(json.dumps(outcome,ensure_ascii=False,indent=2,allow_nan=False))
