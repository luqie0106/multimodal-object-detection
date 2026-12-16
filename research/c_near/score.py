"""Reuse frozen C/F0 arrays and exact E05 machinery, score only C350 and MID."""
import gzip
import json
import os
import pickle
import time
from collections import Counter
from types import SimpleNamespace
import numpy as np
from common import OLD, JOB, ASSETS, BSHA, checked, read, write, import_old

assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
t0=time.monotonic()
o=import_old('score')
c,s,ledger=o.c,o.s,o.ledger
checked(c.B,BSHA)
p=read(OLD/'inputs.json')
checked(c.SCENES,p['scenes_sha256'])
oldbase=o.OLD/'base.pkl'
checked(oldbase,p['base_pickle_sha256'])
for _,(path,digest) in o.PRIOR.items():
    checked(path,digest)
with oldbase.open('rb') as f:
    bank,_,_=pickle.load(f)
del _
sealed=OLD/'C/score-internal.pkl'
checked(sealed,ASSETS['C/score-internal.pkl'])
with sealed.open('rb') as f:
    result=pickle.load(f)
assert set(result)=={'F0','C'}
result['C700']=result.pop('C')
for a,known in {'F0':(42.072802,43.301306),'C700':(42.746858,43.308498)}.items():
    assert all(abs(float(result[a]['score'][k][0,0,0])-v)<1e-6 for k,v in zip(('single','pool'),known)),a
names,gt,_=c.annotation('B')
_,group,draws,masks=c.partition(names,gt,'B')
assert len(names)==700 and len(set(group.values()))==290 and len(draws)==600
weights=np.vstack([np.ones(len(names),dtype=int),draws,*[masks['fold'+str(i)] for i in range(5)],
                  *[np.array([int(group[s]!=g) for s in names]) for g in sorted(set(group.values()))]])
view=SimpleNamespace(c=SimpleNamespace(trace=lambda per,ww:c.trace(per,ww,verify=False)),top_predictions=o.top_predictions)
for arm in ('C350','MID'):
    run=JOB/arm
    receipt=read(run/'export.json')
    assert receipt['images']==700 and read(run/'admission.json')['passed']
    checked(run/'native.json.gz',receipt['native_sha'])
    checked(run/'grid.npz',receipt['grid_sha'])
    with gzip.open(run/'native.json.gz','rt') as f:
        d=json.load(f)
    with np.load(run/'grid.npz',allow_pickle=False) as z:
        grid=z['grid']
    assert d['stems']==names and grid.shape==(700,300)
    raw,pre,single,pool,origins={},{},{},{},{}
    poolview={}; singlesource={}
    for i,n in enumerate(names):
        assert len(set(grid[i]))==300
        a=o.tagged(d['raw'][i],arm)
        assert len(a)==len(d['flat'][i])
        raw[n]=o.only(a)
        f=o.nms(a)
        pre[n]=o.only(f)
        ids={id(b):d['flat'][i][tid[0][1]] for b,tid in f}
        single[n]=o.top_predictions(pre[n])
        singlesource[n]=[int(grid[i,ids[id(b)]//12]) for b in single[n]]
        pool[n],mm,_=s.pool(view,(f,bank['R0'][n],bank['D'][n]))
        origins[n]=[s.sig(z) for z in mm]
        poolview[n]=grid[i].tolist()
    predictions={'single':single,'pool':pool}
    led={k:ledger.eval_exact(gt,predictions[k]) for k in predictions}
    metrics={k:v['metrics'] for k,v in led.items()}
    arrays={}; by_class={}
    for k,x in predictions.items():
        arrays[k],by_class[k]=o.exact_arrays(x,gt,names,weights)
        assert abs(arrays[k][0,0,0]-100*float(metrics[k]['mAP50-95']))<1e-7
    cover={}; cap={}
    for k,x in dict(raw=raw,pre=pre,**predictions).items():
        cover[k],cap[k]=o.threshold_coverage(x,gt,names)
    result[arm]=dict(preds=predictions, led=led, metrics=metrics, score=arrays, by_class=by_class,
                     rawpre=cover, capacities=cap, origins=origins, grid=poolview, single_grid=singlesource)
    del raw,pre,d
    print(arm,float(arrays['single'][0,0,0]),float(arrays['pool'][0,0,0]),flush=True)

refs=('F0','C350','C700')
strict=o.STRICT
rd={}
for a in ('R0','D'):
    rd[a],_=o.threshold_coverage({n:o.only(bank[a][n]) for n in names},gt,names)
del bank
m=result['MID']
checks={}; strict_details={}; deltas={}; shorts={}
def saved(p,v):
    with gzip.open(JOB/(p+'.json.gz'),'wt',compresslevel=1) as f:
        json.dump(v,f,separators=(',',':'),ensure_ascii=False,allow_nan=False)

for k in ('single','pool'):
    a=np.stack([result[n]['score'][k] for n in refs])
    choose=np.argmax(a[:,0,:,0],axis=0)
    best=np.stack([a[j,:,i,:] for i,j in enumerate(choose)],axis=1)
    deltas[k]={n:o.delta_summary(m['score'][k]-result[n]['score'][k]) for n in refs}
    deltas[k]['strongest']=o.delta_summary(m['score'][k]-best)
    for n in refs:
        by=m['by_class'][k]-result[n]['by_class'][k]
        drop=np.argsort(-by,kind='stable')[:2]
        deltas[k][n].update(without_two_largest_gain=float(np.delete(by,drop).mean()),drop_classes=[o.CLASSES[i] for i in drop])

for ref in refs:
    b=result[ref]
    ps,pb=m['preds']['pool'],b['preds']['pool']
    count={n:min(len(ps[n]),len(pb[n])) for n in names}
    shorts[ref]=100*float(c.E.metrics(gt,{n:ps[n][:count[n]] for n in names})['mAP50-95']-
          c.E.metrics(gt,{n:pb[n][:count[n]] for n in names})['mAP50-95'])
    gain=[];loss=[]; thr={}; net=0
    for t in strict:
        mid_w=m['led']['pool']['winner'][t]
        ref_w=b['led']['pool']['winner'][t]
        mw=m['rawpre']['pre'][t]; bw=b['rawpre']['pre'][t]; other=rd['R0'][t]|rd['D'][t]
        gained=mid_w.keys()-ref_w.keys(); lost=ref_w.keys()-mid_w.keys()
        a=(gained&mw)-(bw|other);d=(lost&bw)-(mw|other)
        gain.extend((n,i,t,any(z[0]=='MID' for z in m['origins'][n][mid_w[n,i]])) for n,i in sorted(a))
        loss.extend((n,i,t) for n,i in sorted(d))
        s_m=m['led']['single']['winner'][t].keys(); s_b=b['led']['single']['winner'][t].keys()
        enter=len(s_m-s_b); leave=len(s_b-s_m); net+=enter-leave
        thr[str(t)]=dict(new_single=enter,lost_single=leave,new_pool=len(gained),lost_pool=len(lost),
                        new_native_no_pool_win=len((mw-(bw|other))-mid_w.keys()),
                        existing_edge_wins=len(gained-a), lost_old_tp_remaining_box=len(lost&m['rawpre']['pool'][t]),
                        new_independent=len(a), lost_independent=len(d))
    def sizes(x):
        z=Counter()
        for n,i,*_ in x:
            x=1024*min(gt[n][i].xywh[2:])
            z['<16' if x<16 else '16-32' if x<32 else '>=32']+=1
        return dict(z)
    strict_details[ref]=dict(gains=len(gain),losses=len(loss),new_scenes=len({group[n] for n,_,*r in gain}),
          unique_gt_gain=len({(n,i) for n,i,*r in gain}),unique_gt_loss=len({(n,i) for n,i,*r in loss}),
          from_mid_cluster=sum(v[3] for v in gain),other_cluster_gain=sum(not v[3] for v in gain),
          gain_size=sizes(gain), loss_size=sizes(loss),thresholds=thr,single_net_strict=net)
    saved('ledger_MID_vs_'+ref,dict(new=gain,lost=loss))
    v=strict_details[ref]
    w=deltas['pool'][ref];ss=deltas['single'][ref]
    checks[ref]=dict(single=ss['point'][0]>0 and ss['point'][9]+ss['point'][10]>=0,
              pool=w['point'][0]>=.10 and w['ci95'][0][0]>0 and sum(y>0 for y in w['folds'][0])>=4,
              risk=w['mAP10']>0 and w['point'][1]>=-.10 and w['point'][9]+w['point'][10]>=0 and shorts[ref]>0,
              independent=net>0 and v['gains']>v['losses'] and v['new_scenes']>=5)

w=deltas['pool']['strongest']
checks['joint_strongest_pool']=w['point'][0]>=.10 and w['ci95'][0][0]>0 and sum(y>0 for y in w['folds'][0])>=4
decision='REVIEW_ONLY' if checks['joint_strongest_pool'] and all(all(checks[n].values()) for n in refs) else 'STOP'
np.savez(JOB/'ap_arrays.npz',**{f'{a}_{k}':q for a,v in result.items() for k,q in v['score'].items()})
saved('new_formal_predictions',{a:{k:{n:[s.row(b) for b in seq] for n,seq in x.items()}
           for k,x in result[a]['preds'].items()} for a in ('C350','MID')})
saved('new_formal_lineage',{a:dict(origins=result[a]['origins'],grid=result[a]['grid'],single_grid=result[a]['single_grid'],
            wins={k:{str(t):[[n,i,j] for (n,i),j in wins.items()] for t,wins in v['winner'].items()}
                  for k,v in result[a]['led'].items()}) for a in ('C350','MID')})
write(JOB/'report.json',dict(decision=decision,development_only=True,checks=checks,deltas=deltas,common_length_pool_delta_pp=shorts,
      metrics={a:v['metrics'] for a,v in result.items()},strict_evidence=strict_details,
      coverage={a:{k:{str(t):len(v) for t,v in h.items()} for k,h in v['rawpre'].items()} for a,v in result.items()},
      capacity={a:{k:{str(t):int(v) for t,v in h.items()} for k,h in v['capacities'].items()} for a,v in result.items()},
      no_old_same_class50_scenes={n:len({group[i] for i,_ in m['rawpre']['pre'][.50]-result[n]['rawpre']['pre'][.50]}) for n in refs},
      score_seconds=time.monotonic()-t0))
print(decision, checks, flush=True)
