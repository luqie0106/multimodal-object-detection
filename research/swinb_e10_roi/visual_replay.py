"""Future separate CPU stage for the already proposed fixed-row visual B/C controls."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import bridge as B
from entry import FIX,PINS,pub,write_atomic
from visual import union_rows
from visual_scores import pure_rank,cross_fixed_order
from score_backend import guarded,backend,trusted

REFAP={'P2E2':60.3764695286062,'P13E2':60.46407914011248}
ARMS=('REF','C','C_PERM','D','C_D','C_D_U','C_D_U_PERM','C_D_U_CROSS')
COMPS=(('C','REF'),('C','C_PERM'),('D','REF'),('C_D','C'),('C_D_U','REF'),
       ('C_D_U','C_D'),('C_D_U','C_D_U_PERM'),('C_D_U_CROSS','REF'),('C_D_U','C_D_U_CROSS'))

def fixed_packets(rows,stems,group,records):
    """Group/pairing uses reviewed prior scenes only, never GT."""
    x,diag=pure_rank(records)
    out={k:{} for k in ARMS}
    i=0
    for s in stems:
        n=len(rows[s]);j=i+n
        for k,v in x.items():
            t=v[i:j]
            B.require(all(a[:5]==b[:5] for a,b in B.strictzip(t,rows[s])),'identical frozen category/box/row/seat')
            out[k][s]=t
        out['C_D_U_CROSS'][s]=cross_fixed_order(rows[s],x['C_D_U'][i:j])
        i=j
    B.require(i==len(records) and all(out['REF'][s]==rows[s] for s in stems),'exact immutable parent confidence and order')
    return out,diag

def render(bank,out,sealed,stems,group,guard):
    refs={}
    for pool,p in FIX.items():
        with gzip.open(trusted(p,PINS[pool]),'rt') as f:refs[pool]=json.load(f)
        B.require(set(refs[pool])==set(stems),'different genuine fixed-row pool')
    r={k:[] for k in refs}
    counters={k:Counter() for k in refs}
    for i,s in enumerate(stems):
        if i%16==0:guard()
        q={k:v[s] for k,v in refs.items()}
        keys,expected=union_rows(tuple(q),q)
        with np.load(trusted(bank/(s+'.npz'),sealed['sha256_by_stem'][s]),allow_pickle=False) as z:
            B.require(len(z['klass'])==len(keys) and z['klass'].tolist()==[k[0] for k in keys] and
                all(np.isfinite(z[k]).all() and z[k].shape==(len(keys),) for k in
                    ('cls_margin_bg','cls_margin_other','D','U')) and
                np.array_equal(z['stability_known'],z['perturb_count']>=2) and
                  np.array_equal(z['perturb_count'],z['perturb_present'].sum(1)),
                'shared per-image feature label/row/support binding')
            for k,rows in q.items():
                B.require(z[k].tolist()==list(expected[k]),'cannot align by rank or lookup nearby box')
                for i,(b,j) in enumerate(B.strictzip(rows,expected[k])):
                    vals={n:float(z[n][j]) for n in ('cls_margin_bg','cls_margin_other','D','U')}
                    vals['stability_known']=bool(z['stability_known'][j])
                    counters[k]['rows']+=1
                    counters[k]['U_supported']+=int(vals['stability_known'])
                    counters[k]['perturbations']+=int(z['perturb_count'][j])
                    counters[k]['clipped_perturbations']+=int(z['perturb_clip'][j].sum())
                    r[k].append(dict(row=b,scene=group[s][0],stem=s,position=i,metrics=vals))
    hashes={}
    for p,rows in refs.items():
        q,diag=fixed_packets(rows,stems,group,r.pop(p)); guard()
        # Release the heavy row material per pool and score only after both sealed.
        f=out/(p+'-frozen-fusion-no-gt.json.gz')
        write_atomic(f,gzip.compress(json.dumps(q,allow_nan=False,separators=(',',':')).encode(),compresslevel=1))
        hashes[p]=B.digest(f)
        counters[p].update(diag)
    pub(out/'visual-predictions-seal.json',dict(scope='S0_FIXED_IDENTITIES_SCORE_ONLY',hashes=hashes,
          coverage={k:dict(v) for k,v in counters.items()},no_GT=True,origins=PINS))
    return hashes

def _score(root,out,spec,stems,group,novel,hashes,guard,legacy):
    import r38_r39_evaluate as E
    from e05_competition_eval import Box,CLASSES,IOU_THRESHOLDS,valid_box
    from r9_cpu.util import iou_matrix
    B.require(json.loads((out/'visual-predictions-seal.json').read_bytes())['hashes']==hashes,
              'two complete unlabelled fixed-row panels before official truth')
    for p,h in hashes.items():trusted(out/(p+'-frozen-fusion-no-gt.json.gz'),h)
    S=legacy.actual_score_import();S.ledger.Counter=Counter
    g,_=E.truth_inputs(root,spec,stems)
    B.require(list(g)==stems and sum(map(len,g.values()))==4028,'changed E05 truth')
    scenes=sorted({a for a,b in group.values()})
    B.require(len(scenes)==364 and len(novel)==145,'fixed reviewed H600 scene structure')
    ix={s:i for i,s in enumerate(scenes)}
    ids=[ix[group[s][0]] for s in stems]
    draw=np.random.default_rng(20261207).multinomial(364,np.full(364,1/364),size=600)[:,ids]
    novel_mask=np.asarray([int(s in novel) for s in stems])
    w=np.vstack([np.ones(600,dtype=int),draw,[[int(group[s][1]==k) for s in stems] for k in range(5)],
                 novel_mask,1-novel_mask])
    count=np.asarray([np.bincount([b.category for b in g[s]],minlength=12) for s in stems])
    ids={(s,j):i for i,(s,j) in enumerate((s,i) for s in stems for i in range(len(g[s])))}
    def dup(v,a):
        d=np.zeros(10,dtype=int)
        for s in stems:
            b=v[s];t=g[s]
            if not b or not t:continue
            m=iou_matrix(np.asarray([q.xyxy for q in b]),np.asarray([q.xyxy for q in t]))
            match=(m*(np.asarray([q.category for q in b])[:,None]==[q.category for q in t])).max(1)
            z=a['winners'][[ids[s,j] for j in range(len(t))]]
            for k,y in enumerate(IOU_THRESHOLDS):
                f=np.ones(len(b),dtype=bool);k0=z[:,k];f[k0[k0>=0]]=False
                d[k]+=sum(f&(match>=y))
        return d
    def delta(q,r):
        d=q['ap']-r['ap'];a=q['winners']>=0;b=r['winners']>=0
        return dict(mAP_pp=d[0,0],iou_pp=d[0,1:11],mAP_ci95=np.quantile(d[1:601,0],[.025,.975]),
              fold_pp=d[601:606,0],novel145_pp=d[606,0],shared455_pp=d[607,0],
              per_class_iou_pp=dict(zip(CLASSES,q['per_class']-r['per_class'])),
              new=(a&~b).sum(0),lost=(b&~a).sum(0))
    report={}
    for p,h in hashes.items():
        with gzip.open(trusted(out/(p+'-frozen-fusion-no-gt.json.gz'),h),'rt') as f:q=json.load(f)
        B.require(set(q)==set(ARMS),'fixed same-dose panels')
        result={};gross={};ds={}
        for arm in ARMS:
            guard()
            v=q.pop(arm)
            pred={s:[Box(int(x[0]),tuple(x[1:5]),x[5]) for x in v[s]] for s in stems}
            B.require(all(len(z)<=100 and all(map(valid_box,z)) for z in pred.values()),'no invalid row removed (would break fixed seats)')
            a=S.assess_arm(pred,g,stems,w,count,ids,None,p+'-'+arm)
            result[arm]=a;ds[arm]=dup(pred,a)
            gross[arm]=dict(mAP_pct=a['ap'][0,0],IoU_AP_pct=a['ap'][0,1:11],tp=a['tp'],fp=a['fp'],
                           duplicate_FP_by_IoU=ds[arm],per_class=dict(zip(CLASSES,a['per_class'])))
        B.require(abs(result['REF']['ap'][0,0]-REFAP[p])<1e-8,'mature base E05 not exactly reproduced')
        B.require(np.array_equal(result['REF']['winners'],result['C_D_U_CROSS']['winners']),
                  'CROSS changed in-image class-order/matching identity')
        report[p]=dict(arms=gross,
            comparisons={a+'-'+b:dict(delta(result[a],result[b]),duplicate_FP_delta=ds[a]-ds[b]) for a,b in COMPS})
        np.savez_compressed(out/(p+'-visual-paired.npz'),stems=stems,**{
                k+'_'+n:d[n] for k,d in result.items() for n in ('winners','ap','per_class','lengths')})
    return report

def exact(root,bank,out,guard,expected,*,permit,seal):
    B.require(seal['original_pool_refs']==PINS and permit['frozen_policy']==
        {'report':B.VISUAL,'score_eta':.10,'perturb_ratio':.05,'fixed_arms':list(ARMS)},'one signed policy, must precede any H600 truth')
    out.mkdir(mode=0o700)
    try:
        A,e4=backend();spec,stems=A.canonical()
        group,novel=A.subgroup_inputs(spec,stems)
        hashes=render(bank,out,seal,stems,group,guard)
        scores=_score(root,out,spec,stems,group,novel,hashes,guard,e4)
        pub(out/'resources.json',guard())
        f=out/'complete.json'
        write_atomic(f,(json.dumps(dict(scope='ACTUAL_FROZEN_VISUAL_SCORE_ONLY',parent_sha256=B.E10_SHA,
              bank_seal_sha256=expected,paired=scores,no_training=True,test1000=False),
              allow_nan=False,indent=2,default=lambda x:x.tolist())+'\n').encode())
        return B.digest(f)
    except Exception as e:
        pub(out/'engineering-stop.json',dict(error=repr(e),candidate_bank_untouched=True,no_auto_recompute=True))
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('permit',type=Path);p.add_argument('pin')
    a=p.parse_args();print(guarded(a.permit,a.pin,'FROZEN_ROI_VISUAL_BC',exact))
