"""Tabulate intersecting events, check accounting, and restrict last losses to native opportunities."""
import json,gzip,sys
import numpy as np
from pathlib import Path
from collections import Counter

root=Path(sys.argv[1])
def read(k):
    return json.loads((root/(k+'.json')).read_bytes())
def packed(k):
    return json.loads(gzip.decompress((root/(k+'.json.gz')).read_bytes()))
r=read('results');dev=read('development');details=read('rf_flow')
ledger=packed('gt_ledger')
a={k:np.asarray(v)[:,None]>np.arange(10) for k,v in ledger['coverage'].items()}
a['match']=(np.asarray(ledger['matched_bits']['O0'])[:,None]&(1<<np.arange(10)))>0
loss=a['cache']&~a['match']
final={}
for k,mask in reversed(list(a.items())[1:]):
    prev=a[list(a)[list(a).index(k)-1]]
    last=loss&~mask&prev
    loss &= ~last
    final[k]=last.sum(0).tolist()
assert not loss.any() and np.array_equal(np.sum(list(final.values()),0),r['unused'])
r['native_last_loss']=dict(reversed(list(final.items())))
r['threshold_counting']='Counts are GT x threshold events, deduplicated within each threshold.'
r['end_to_end']={}
for src,dst in [('Agree20','O0'),('S0','O0'),('S0','SAM33'),('SAM33','Agree20')]:
    x,y=[(np.asarray(ledger['matched_bits'][k])[:,None]&(1<<np.arange(10)))>0 for k in (src,dst)]
    r['end_to_end'][src+'_'+dst]=dict(gain=(y&~x).sum(0).tolist(),loss=(x&~y).sum(0).tolist())
rf=packed('rf_events')
w=[dict(zip(rf['fields'],row)) for row in rf['rows']]
joined={}
for tag,cols in [('image',['image']),('image_iou',['image','threshold']),('gt',['image','gt'])]:
    def keys(x):return tuple(x[k] for k in cols)
    add=Counter(keys(x) for x in w if x['outcome']=='realized_same')
    damaged=Counter(keys(x) for x in w if x['kind']=='damage')
    joined[tag]=dict(groups_gained=len(add),groups_damaged=len(damaged),both=len(add.keys()&damaged.keys()),
        gains_with_damage=sum(n for k,n in add.items() if k in damaged),
        damage_with_gain=sum(n for k,n in damaged.items() if k in add))
r['RF2']=dict(paired=joined,partition=details['counts'],total_gain=int(sum(dev['seed_add']['pool']['gained'])),
    total_damage=int(sum(dev['seed_add']['pool']['lost'])),opportunities=458,realized=148,not_realized=310)
r['RF2']['strata']={}
for name,low,high in [('50_70',50,70),('75_85',75,85),('90_95',90,95)]:
    r['RF2']['strata'][name]=Counter(x['kind']+'/'+x['outcome'] for x in w if low<=x['threshold']<=high)
r['RF2']['distinct_gt']={k:len({(x['image'],x['gt']) for x in w if x['kind']==k}) for k in ['gain','damage']}
r['RF2']['realized_distinct_gt']=len({(x['image'],x['gt']) for x in w if x['outcome']=='realized_same'})
assert r['RF2']['total_gain']==685 and r['RF2']['total_damage']==527
for k in ('O3','O4'):
    assert read('oracle_ap')[k]==r['relaxed_bounds'][k]
for k in ('O1','O3','O4'):
    for c,q in read('oracle_ap')[k]['per_class'].items():
        assert all(v<=r['relaxed_bounds'][k]['per_class'][c]['by_iou'][t]+1e-12 for t,v in q['by_iou'].items())
prior=read('prior')['geo']['trace']
for t,v in prior.items():
    i=r['thresholds'].index(float(t))
    for k,h in [('admit','cluster_inputs'),('WBF','WBF'),('valid_cut','valid'),('pre200','top200'),
                ('expanded','supplement'),('minus_confirmed_nms','NMS90'),('eligible','cut'),('S0','top100')]:
        assert int(a[k][:,i].sum())==v['covered'][h]
assert sum(1 for _ in gzip.open(root/'lineage.csv.gz'))-1==read('stages')['summary']['raw_pairs']
(root/'results.json').write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')
print(r['RF2'])
print({k:sum(v) for k,v in r['native_last_loss'].items()})
print(r['end_to_end'])
