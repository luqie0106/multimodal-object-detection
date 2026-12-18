"""Locked score: compare three equal-dose windows against unchanged historical WBF."""
from pathlib import Path
import json,os,sys,time
import numpy as np
from collections import defaultdict,Counter
from e05_competition_eval import Box,score_competition,top_predictions,iou,valid_box
import bind_inputs as B
from run_head import approved,ARMS

def unpack(x):
    return [Box(int(v[0]),tuple(v[1:5]),float(v[5])) for v in x]

def gt():
    p=B.ROOT/next(iter(B.PINS))
    B.check(next(iter(B.PINS.values())),p)
    d=B.read(p)
    imgs={im['id']:im for im in d['images']}
    truth={Path(im['file_name']).stem:[] for im in d['images']}
    for v in d['annotations']:
        m=imgs[v['image_id']];x,y,w,h=v['bbox'];W,H=m['width'],m['height']
        truth[Path(m['file_name']).stem].append(Box(int(v['category_id']),((x+w/2)/W,(y+h/2)/H,w/W,h/H)))
    assert sum(len(v) for v in truth.values())==5296
    return truth

def matched(truth,pred,thresh):
    found=set()
    for k,p in pred.items():
        targets=truth[k]
        group=defaultdict(list)
        for g,box in enumerate(targets):group[box.category].append((g,box))
        taken=set()
        for b in top_predictions(p):
            eligible=group[b.category]
            choices=sorted(((g,iou(b.xyxy,old.xyxy)) for g,old in eligible),key=lambda x:-x[1])
            j=next((g for g,score in choices if g not in taken and score>=thresh),None)
            if j is not None:
                taken.add(j);found.add((k,j))
    return found

def disc(permit, old):
    return dict(TP=len(permit),rescued=len(permit-old),damaged=len(old-permit),baseline=len(old))

def fixed_ref(out,verify_only=False):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    approved(out,False)
    receipt=B.read(out/'bind.json')
    B.check(receipt['reference_sha'],out/'reference.json')
    baseline=B.read(out/'reference.json');names=list(baseline)
    truth=gt(); assert set(truth)==set(baseline) and len(baseline)==700
    ref={k:unpack(v) for k,v in baseline.items()}
    if verify_only:
        result=score_competition(truth,ref)
        assert abs(result['mAP50-95']*100-44.15393304671048)<1e-8,'historical REF drift'
        B.freeze_write(out/'ref-before-gpu.json',dict(reference_sha=receipt['reference_sha'],metrics=result))
        return
    exact=B.read(out/'ref-before-gpu.json')
    assert exact['reference_sha']==receipt['reference_sha'] and abs(exact['metrics']['mAP50-95']*100-44.15393304671048)<1e-8
    return receipt,baseline,names,truth,ref,exact['metrics']

def score(out):
    t=time.monotonic()
    receipt,baseline,names,truth,ref,ref0=fixed_ref(out)
    strict=[.75,.90,.95]
    q0={t:matched(truth,ref,t) for t in strict}
    res={'REF':ref0}; folds=defaultdict(dict); audits={};risks={}
    # Use the stored fold assignments emitted before fitting, not model or GT feedback.
    B.check(receipt['bank_sha'],out/'fit_bank.npz')
    with np.load(out/'fit_bank.npz',allow_pickle=False) as nz:
        assert nz['stems'].tolist()==names
        fold=nz['fold']
    for f in range(5):
        hh=[k for i,k in enumerate(names) if fold[i]==f]
        folds['REF'][str(f)]=score_competition({k:truth[k] for k in hh},{k:ref[k] for k in hh})
    for arm in ARMS:
        packs=B.read(out/(arm+'-oof.json'));assert list(packs)==names
        adopted=Counter();duplicates=Counter();supports=0;active_seeds=Counter()
        for k,v in packs.items():
            a=v['audit']
            adopted['guarded_native']+=a['guarded_added'][0];adopted['guarded_generated']+=a['guarded_added'][1]
            adopted['baseline_displaced']+=a['guarded_displaced']
            adopted['unchanged_frames']+=bool(a['passthrough'])
            duplicates['guarded_veto']+=a['guarded_duplicates']
            if not a['no_common_support']:
                supports+=1
                for field,val in a['gate']['duplicates'].items():duplicates[field]+=val
                for i,h in enumerate(a['gate']['gate_allowed']):adopted['eligible_'+('native','generated')[i]]+=h
                for q,s in zip(a['kind'],a['seed']):
                    assert q in (0,1) and 0<=s<300
                    active_seeds['DER'[s//100]+'_'+('native','generated')[q]]+=1
        for k in names:assert packs[k]['guarded'][:min(len(baseline[k]),92)]==baseline[k][:92]
        audits[arm]=dict(counts=dict(adopted),duplicates=dict(duplicates),new_active_by_seed=dict(active_seeds),supported_frames=supports)
        for mode in ('active','guarded'):
            pred={k:unpack(x[mode]) for k,x in packs.items()}
            assert all(all(valid_box(b) for b in x) and len(x)<=100 for x in pred.values())
            nm=arm+'_'+mode
            res[nm]=score_competition(truth,pred)
            for f in range(5):
                hh=[k for i,k in enumerate(names) if fold[i]==f]
                folds[nm][str(f)]=score_competition({k:truth[k] for k in hh},{k:pred[k] for k in hh})
            risks[nm]={str(t):disc(matched(truth,pred,t),q0[t]) for t in strict}
    point={k:v['mAP50-95']*100 for k,v in res.items()}
    d={k:point['REAL_guarded']-point[k] for k in ('REF','GEOM_guarded','PERM_guarded')}
    B.freeze_write(out/'report.json',dict(mAP_points=point,real_guarded_delta_pp=d,research_pass=all(x>0 for x in d.values()),
       receipt=receipt,metrics=res,fold_metrics=folds,adoption=audits,formal_risk=risks,seconds=time.monotonic()-t))
if __name__=='__main__':
    p=Path(sys.argv[1]);fixed_ref(p,True) if sys.argv[2:]==['verify-ref'] else score(p)
