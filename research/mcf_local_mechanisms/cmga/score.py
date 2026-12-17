"""Only B700. Reuse official E05, traced R20 W0, R22 exact paired arrays."""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from contract import contrasts

ROOT=Path.cwd().resolve()
JOB=Path(__file__).resolve().parents[1]
RR=ROOT/'runs/research'
CORE=RR/'rf2-a-to-f-20261216a'
sys.path[:0]=[str(CORE/'src'),str(ROOT),str(RR/'r22-kiro-20261215')]
import clusters as c
import r22 as r
import w3_coverage_ablation as ledger
from e05_competition_eval import CLASSES, IOU_THRESHOLDS as T, iou, top_predictions
ledger.Counter=Counter
assert os.environ['CUDA_VISIBLE_DEVICES']==''
PRIOR={
    'F0':(RR/'r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
    'RF':(RR/'r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
    'DEIM':(RR/'r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0'),
}
MNAMES=('mAP50-95',)+tuple(f'AP{round(t*100)}' for t in T)
TH=(.50,.75,.90,.95)

def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def zipput(p,v):
    tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',compresslevel=1) as f:json.dump(v,f,allow_nan=False,separators=(',',':'))
    tmp.replace(p)

def series(weights,names,gt,pred):
    prep=r.A.Prepared(pred,gt,names)
    each=[]
    for k in range(12):
        sort=np.argsort(-prep.conf[k],kind='stable')
        m=np.asarray(prep.flag[k])[:,sort]
        each.append(r.paired(weights,weights@prep.gt[:,k],prep.img[k][sort],np.nonzero(m)[1],np.r_[0,m.sum(1).cumsum()]))
    by=np.array(each)
    all_=by.mean(0)
    extra=by[[i for i in range(12) if i not in (7,11)]].mean(0)
    return np.c_[all_.mean(1),all_],np.c_[extra.mean(1),extra],by[:,0]

def area(g,d):
    wh=np.array(g.xywh[2:])*np.array(d)
    a=float(np.sqrt(wh.prod()))
    return '<16' if a<16 else '16–32' if a<32 else '>=32'

def precision_events(a,b,truth,dims):
    obj={}
    for x in T:
        aa=set(a['winner'][x]);bb=set(b['winner'][x])
        events={}
        for k,l in [('rescue',bb-aa),('damage',aa-bb)]:
            c0=Counter();sz=Counter()
            for i,j in l:
                g=truth[i][j]
                c0[CLASSES[g.category]]+=1;sz[area(g,dims[i])]+=1
            events[k]=dict(count=len(l),by_class=c0,by_size=sz)
        obj[str(x)]=dict(base_true_positive=len(aa),arm_true_positive=len(bb),
                         old_TP_damage_fraction=(len(aa-bb)/len(aa) if aa else None),**events)
    return obj

def support(raw,truth,names):
    out={x:set() for x in TH}
    for s in names:
        by=defaultdict(list)
        for b in raw[s]:by[b.category].append(b)
        for j,g in enumerate(truth[s]):
            hit=max((iou(v.xyxy,g.xyxy) for v in by[g.category]),default=0.)
            for t in TH:
                if hit>=t:out[t].add((s,j))
    return out

def main():
    from importlib.metadata import version
    import ensemble_boxes.ensemble_boxes_wbf as wbf
    anchor=RR/'mcf-dcr-score-recovery-20261216a/anchor.json'
    assert c.sha(anchor)=='c7ac56df23782124bff8922c178aed2112e2a8e43f2e2eeacb10a9c010c205fa'
    ar=c.read(anchor)
    assert np.__version__==ar['numpy'] and version('ensemble-boxes')==ar['ensemble_boxes']
    assert c.sha(Path(wbf.__file__))==ar['wbf_sha']
    assert c.sha(Path(c.__file__))=='8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f'
    assert c.sha(c.B)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    fa_rec=c.read(RR/'c3r-20261214a/fa/run_receipt.json')
    assert fa_rec['attempts'][-1]['final_checkpoint_sha256']=='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
    names,gt,dims=c.annotation('B')
    fold,gr,_,_=c.partition(names,gt,'B')
    assert len(names)==700 and len(set(gr.values()))==290
    groups=sorted(set(gr.values())); ix={g:i for i,g in enumerate(groups)}
    sid=np.array([ix[gr[s]] for s in names])
    draws=np.random.default_rng(20261216).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2400)
    weights=np.vstack([np.ones(700,dtype=np.int64),draws[:,sid],*[np.array([int(fold[s]==k) for s in names]) for k in range(5)]])
    paths=dict(PRIOR)
    for k in ('I','R','C','shiftQ','donor'):
        a=('I' if k in ('shiftQ','donor') else k)
        m=c.read(JOB/a/(k+'-complete.json')); t=c.read(JOB/a/'train.json')
        assert m['images']==700 and m['checkpoint_sha']==t['sha'] and t['updates']==t['ema']==700 and m['exit_code']==0
        assert t['arm']==a and t['sha']==c.sha(JOB/a/'final-ema.pth')
        paths[k]=(JOB/a/(k+'-native.json.gz'),m['sha'])
    log={}
    for k,(p,d) in paths.items():
        assert c.sha(p)==d,(k,p)
        log[k]=d
    assert len({c.read(JOB/a/'train.json')['input_label_digest'] for a in 'IRC'})==1
    aux=[c.candidates(paths[k][0],names) for k in ('RF','DEIM')]
    sx=[support(v,gt,names) for v in aux]
    seaux={t:sx[0][t]|sx[1][t] for t in TH}
    arms={}
    for k in ('F0','I','R','C','shiftQ','donor'):
        here=c.candidates(paths[k][0],names)
        ch={n:top_predictions(here[n]) for n in names}
        pool={};direct={}
        for s in names:
            box,mem,_=c.trace([here[s],aux[0][s],aux[1][s]],(2,4,4),verify=(k=='F0'))
            pool[s]=top_predictions(box)
            # Preserve row-ordinal ancestry, not post-NMS rank used as native row identity.
            index={id(b):j for j,b in enumerate(box)}
            direct[s]=[sorted(set(int(m) for m in mem[index[id(b)]][:,3])) for b in pool[s]]
        arrays={};metrics={};ledgers={}
        for key,pred in [('single',ch),('pool',pool)]:
            le=ledger.eval_exact(gt,pred)
            main,ten,cp=series(weights,names,gt,pred)
            observed=[le['metrics']['mAP50-95']]+list(le['metrics']['by_iou'].values())
            assert np.max(abs(main[0]-100*np.array(observed)))<1e-7
            arrays[key]=(main,ten,cp)
            metrics[key]=le['metrics'];ledgers[key]=le
            print('B700',k,key,main[0,0],flush=True)
        if k=='F0':
            assert abs(arrays['single'][0][0,0]-42.0728)<.000055
            assert abs(arrays['pool'][0][0,0]-43.30130565)<1e-7
        cover=support(here,gt,names)
        arms[k]=dict(arrays=arrays,ledgers=ledgers,metrics=metrics,source=cover,direct=direct)
        zipput(JOB/(k+'-final.json.gz'),dict(single={s:[[b.category,*b.xywh,b.confidence] for b in ch[s]] for s in names},
               pool={s:[[b.category,*b.xywh,b.confidence] for b in pool[s]] for s in names},pool_source_slots=direct))
    ret=dict(metrics={k:v['metrics'] for k,v in arms.items()},input_hashes=log,
             seed=20261216,bootstrap_draws=2400,metric_names=MNAMES,comparisons={},checks={},risk={})
    stash={}
    for k,v in arms.items():
        for entry,z in v['arrays'].items():
            for tag,zs in zip(('map12','map10','by_class'),z): stash['_'.join((k,entry,tag))]=zs
    np.savez_compressed(JOB/'ap-arrays.npz',**stash)
    zipput(JOB/'matching-ledger.json.gz',{k:{tag:{str(t):[list(key)+[j] for key,j in vl['winner'][t].items()] for t in T}
                                        for tag,vl in arm['ledgers'].items()} for k,arm in arms.items()})
    for base in ('F0','R','C','shiftQ','donor'):
        a=arms[base];b=arms['I']
        for key in ('single','pool'):
            ma,aa,cl=a['arrays'][key];mb,bb,dl=b['arrays'][key]
            d=mb-ma
            lo,hi=np.quantile(d[1:2401],[1/120,119/120],axis=0)
            ret['comparisons'][key+':I-'+base]=dict(delta_pp=d[0].tolist(),ci_98_333=np.stack([lo,hi],axis=-1).tolist(),
                     fold_deltas_pp=d[2401:].tolist(),map10_pp=(bb-aa)[0].tolist(),class_pp=(dl-cl).tolist())
            ret['risk'][key+':I-'+base]=precision_events(a['ledgers'][key],b['ledgers'][key],gt,dims)
        out={}
        for t in TH:
            own=(b['source'][t]-a['source'][t])-seaux[t]
            loss=(a['source'][t]-b['source'][t])-seaux[t]
            bb=b['ledgers']['pool']['winner'][t];aa=a['ledgers']['pool']['winner'][t]
            rows=[]
            for st,g in sorted(own):
                j=bb.get((st,g))
                rows.append([st,g,j,(j is not None and 0 in b['direct'][st][j]),(st,g) in aa])
            lost=[]
            for st,g in sorted(loss):
                j=aa.get((st,g))
                lost.append([st,g,j,(j is not None and 0 in a['direct'][st][j]),(st,g) in bb])
            out[str(t)]=dict(exclusive_new=len(own),exclusive_old_lost=len(loss),
                            new_final_hits=sum(x[2] is not None for x in rows),
                            new_winner_has_ECDet=sum(x[3] for x in rows),
                            new_formal_rescue=sum(x[2] is not None and not x[4] for x in rows),
                            old_formal_damage=sum(x[2] is not None and not x[4] for x in lost),
                            new_rows=rows,lost_rows=lost)
        zipput(JOB/('I-vs-'+base+'-exclusive.json.gz'),out)
        ret['risk']['exclusive:I-'+base]={t:{k:v for k,v in q.items() if not k.endswith('_rows')} for t,q in out.items()}
    ret['checks'],passed=contrasts({key:v['arrays']['pool'][0] for key,v in arms.items()})
    ret['verdict']='REQUEST_INDEPENDENT_CONFIRMATION' if passed else 'STOP'
    ret['primary']='mAP50-95 only; high-IoU damage is descriptive'
    write(JOB/'result.json',ret)
    print(ret['verdict'],ret['checks'],flush=True)
if __name__=='__main__':main()
