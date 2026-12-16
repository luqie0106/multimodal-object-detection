"""RF2 B700 only. No model code, fit, image opens or GPU."""
from pathlib import Path
import sys, os, collections, json, gzip, pickle
from types import SimpleNamespace
import numpy as np

JOB=Path(__file__).resolve().parent.parent
RR=Path.cwd()/'runs/research'
R20=RR/'r20-lgf-20261215a'
sys.path[:0]=list(map(str,[Path.cwd(),R20/'src',RR/'r22-kiro-20261215']))
import clusters as c
import r22 as r
import w3_coverage_ablation as l
import s_pair as p
from e05_competition_eval import top_predictions
l.Counter=collections.Counter
assert os.environ['CUDA_VISIBLE_DEVICES']==''
mode=sys.argv[1]
assert mode in ('base','final')

names,gt,_=c.annotation('B')
idx,group,draws,masks=c.partition(names,gt,'B')
scene=sorted(set(group.values()))
weights=np.vstack([np.ones(len(names),dtype=int), draws,
    *[masks['fold'+str(j)] for j in range(5)],
    *[np.array([int(group[s]!=g) for s in names]) for g in scene]])
sid=np.array([scene.index(group[s]) for s in names])
cf=SimpleNamespace(c=c,top_predictions=top_predictions,names=names,gt=gt,scenes=scene,weights=weights)
def save(name,obj):
    with gzip.open(JOB/(name+'.json.gz'),'wt') as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())
def load_model(path,digest,lab,ids=True):
    assert c.sha(path)==digest, (path,digest)
    actual=p.read(path);raw=c.E.unpack(actual.get('rows',actual))
    assert set(raw)==set(names) and all(len(v)<=300 for v in raw.values())
    out={}
    for s in names:
        byid={id(b):j for j,b in enumerate(raw[s])}
        rows=c.nms([b for b in raw[s] if b.confidence>=.001],.70)
        out[s]=[(b,((lab,byid[id(b)]),)) for b in rows]
    return out

def plain_metrics(pred):
    return c.E.metrics(gt,pred)
def close(v,d):
    assert abs(100*v['mAP50-95']-d)<=1e-5, (v['mAP50-95'],d)
def aps(pred,w):
    prep=r.A.Prepared(pred,gt,names)
    per=[]
    for k in range(12):
        order=np.argsort(-prep.conf[k],kind='stable')
        hits=np.asarray(prep.flag[k])[:,order]
        flat=np.nonzero(hits)[1]
        per.append(r.paired(w,w@prep.gt[:,k],prep.img[k][order],flat,np.r_[0,hits.sum(1).cumsum()]))
    def stack(inds):
        arr=np.array(per)[list(inds)].mean(0)
        return np.c_[arr.mean(1),arr]
    return np.stack([stack(range(12)),stack(i for i in range(12) if i not in (7,11))])
def describe(a):
    return {k:r.describe(v,scene) for k,v in zip(['mAP12','mAP10'],a)}
cf.describe=describe

if mode=='base':
    a=c.read(c.A);b=c.read(c.B)
    assert c.sha(c.A)=='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
    assert c.sha(c.B)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    gs=c.read(c.SCENES)['scene_groups']
    sa,sb=({Path(im['file_name']).stem for im in doc['images']} for doc in (a,b))
    assert len(sa)==len(sb)==700 and not sa&sb and set(names)==sb
    ga,gb=({gs[s] for s in stems} for stems in (sa,sb));assert len(ga)==318 and len(gb)==290 and not ga & gb
    cfg_a=c.read(JOB/'src/original_a.json')
    provenance=c.read(R20/'R/complete.json')
    assert provenance['sha']=='debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'
    assert c.sha(c.RF_LIB/'runtime.py')=='3b0629bc04e263f292e1881042cb693cf77c5bec5093385a13db618f513d76a7'
    assert c.sha(R20/'rfdata/B/train/_annotations.coco.json')==c.sha(c.A)
    assert c.sha(R20/'rfdata/B/valid/_annotations.coco.json')==c.sha(c.B)
    assert [d['name'] for d in sorted(a['categories'],key=lambda k:k['id'])]==[d['name'] for d in sorted(b['categories'],key=lambda k:k['id'])]==list(c.E.CLASSES)
    pack={'F':(c.FA['B'],'75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc'),
          'R0':(R20/'R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7'),
          'D':(R20/'D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0')}
    hist=c.read(R20/'R/B.json')
    assert hist['rows']==207948 and hist['sha']==pack['R0'][1]
    bank={k:load_model(*q,k) for k,q in pack.items()}
    pred,memo={},{}
    for s in names:
        pred[s],memo[s],_=p.pool(cf,(bank['F'][s],bank['R0'][s],bank['D'][s]))
    m0=plain_metrics(pred);r0=plain_metrics({s:top_predictions([v for v,_ in bank['R0'][s]]) for s in names})
    close(m0,43.301306);close(r0,35.028480)
    c.write(JOB/'base.json',dict(pool=m0,single=r0,rows=207948,sources={k:(str(q[0]),q[1]) for k,q in pack.items()}))
    with (JOB/'base.pkl').open('wb') as f:pickle.dump((bank,pred,memo),f)
    print('B700 baseline verified',100*m0['mAP50-95'],100*r0['mAP50-95'],flush=True)
    sys.exit(0)

with (JOB/'base.pkl').open('rb') as f:
    bank,p0,memo=pickle.load(f)
end=c.read(JOB/'A/complete.json')
assert end['epochs']==50 and end['counts']['accumulation_boundaries']==2200
raw=c.read(JOB/'A/B.json')
assert raw['images']==700 and 0<raw['rows']<=210000
bank['R1']=load_model(JOB/'A/B.json.gz',raw['sha'],'R1')
pred={k:{s:top_predictions([v for v,_ in bank[k][s]]) for s in names} for k in ('R0','R1')}
pred.update(P0=p0,P1={},P01={},R01={},G01={})
origins={}
label_signature={k:{} for k in ('P0','P1','P01')}
flows,pairs={},{}

def geom(s,refs,mem,displacements):
    out=[]
    for b,ms in zip(refs,mem):
        d=sum((q*displacements.get(ident[0][1],0) for src,q,x,ident in ms if src==1),start=0)
        if np.any(d!=0):
            u=np.asarray(b.xyxy)+d/sum(q for src,q,x,ident in ms)
            assert np.all(u>=-2*np.finfo(np.float32).eps) and np.all(u<=1+2*np.finfo(np.float32).eps)
            b=c.box_at(b,np.clip(u,0,1))
        out.append(b)
    assert out==top_predictions(out)
    return out

for s in names:
    R0,R1=bank['R0'][s],bank['R1'][s];F,D=bank['F'][s],bank['D'][s]
    a,b,link,_=p.link(R0,R1)
    pairs[s]=[(a[i][1],b[j][1]) for i,j in link.items()]
    R01,stat=p.fused(cf,R0,R1);flows[s]=stat
    mem={'P0':memo[s]}
    pred['P1'][s],mem['P1'],_=p.pool(cf,(F,R1,D))
    pred['P01'][s],mem['P01'],_=p.pool(cf,(F,R01,D))
    pred['R01'][s]=top_predictions([v for v,_ in R01])
    pred['G01'][s]=geom(s,p0[s],memo[s],{i:d/2 for i,d in p.donor_delta(R0,R1).items()})
    origins[s]={k:[[[src,q,ids] for src,q,_,ids in m] for m in ms] for k,ms in mem.items()}
    for k,ms in mem.items():label_signature[k][s]=[p.sig(m) for m in ms]
    flows[s]['pool']=dict(top0=len(mem['P0']),top1=len(mem['P1']),top01=len(mem['P01']))

scores={};ledger={}
for k,v in pred.items():
    ledger[k]=l.eval_exact(gt,v);scores[k]=aps(v,weights)
    close(ledger[k]['metrics'],scores[k][0,0,0])
    print('B SCORE',k,scores[k][0,0,0],flush=True)
a0,a1,a01=(scores[k] for k in ('P0','P1','P01'))
delta=a01-np.maximum(a0,a1);simple=[a01-aa for aa in (a0,a1)]
at50,at90,at95=1,9,10
checks={'point':bool(delta[0,0,0]>=.10),'two_pos_intervals': all(np.quantile(d[0,1:601,0],.025)>0 for d in simple),
        'four_folds':bool((delta[0,601:606,0]>0).sum()>=4),'mAP10':bool(delta[1,0,0]>0)}
for k,d in enumerate(simple):
    checks.update({f'AP50_safe_{k}':bool(d[0,0,at50]>=-.10),
                   f'AP95_safe_{k}':bool(d[0,0,at95]>=-.10),
                   f'Strict_sum_{k}':bool(d[0,0,at90]+d[0,0,at95]>=0)})
events=p.events(ledger,label_signature,'P01','P0','P1','R0','R1')
# For every newly lost GT, test retained origin lineage and remaining candidate coverage.
for t0 in p.T:
    t=str(t0);win0=set(ledger['P01']['winner'][t0]);cov=ledger['P01']['coverage'][t0]
    for arm in ('P0','P1'):
        ct=collections.Counter()
        for key in set(ledger[arm]['winner'][t0])-win0:
            s,i=key;j=ledger[arm]['winner'][t0][key]
            sig=set(label_signature[arm][s][j]);alts=[set(z) for z in label_signature['P01'][s]]
            ct['still_covered_unmatched']+=key in cov
            ct['full_origin_subset_any_seat']+=any(sig<=z for z in alts)
            ct['partial_origin_only']+=not any(sig<=z for z in alts) and any(sig&z for z in alts)
            ct['no_origin_survives_top100']+=not any(sig&z for z in alts)
        events[t][arm]['intersecting_lineage_flags']=dict(ct)
gg=scores['G01']-a0
strict=(gg[0,:,at90]+gg[0,:,at95])/2
gd={}
for threshold in (.9,.95):
    bef=set(ledger['P0']['winner'][threshold]); aft=set(ledger['G01']['winner'][threshold])
    gd[str(threshold)]=dict(rescued=len(aft-bef),damaged=len(bef-aft),damage_rate=len(bef-aft)/len(bef))
geo_pass=bool(gg[0,0,0]>0 and np.quantile(strict[1:601],.025)>0 and all(a['damage_rate']<=.05 for a in gd.values()))
sub=c.read(RR/'r26-a-cfmrc-20261216/H0.json')
subset={Path(im['file_name']).stem for im in sub['images']}
assert len(subset)==337 and subset<=set(names)
subw=np.array([[int(s in subset) for s in names]])
subpoints={k:float(aps(pred[k],subw)[0,0,0]) for k in ('P0','P1','P01')}
np.savez_compressed(JOB/'ap_arrays.npz', **scores)
save('unlabeled_pairs',pairs);save('cluster_origins',origins);save('flow',flows)
save('predictions',{k:{s:[p.row(v) for v in vs] for s,vs in rows.items()} for k,rows in pred.items()})
save('winning_gt',{k:{str(t):dict(winner=[(s,i,j) for (s,i),j in w.items()],
                          coverage=sorted(q['coverage'][t])) for t,w in q['winner'].items()} for k,q in ledger.items()})
def native(t):
    a,b,c0=(set(ledger[k]['winner'][t]) for k in ('R0','R1','R01'))
    return dict(left=len(a-b),right=len(b-a),both=len(a&b),neither=sum(map(len,gt.values()))-len(a|b),
                left_retained=len((a-b)&c0),right_retained=len((b-a)&c0))
report=dict(verdict='PASS' if all(checks.values()) else 'STOP', checks=checks,
            g=describe(delta), simple=[describe(d) for d in simple],
            all_ap={k:v['metrics'] for k,v in ledger.items()},resampling={k:describe(v) for k,v in scores.items()},
            events=events,native={str(t):native(t) for t in p.T},
            geometry=dict(not_an_investment_arm=True,pass_mechanism=geo_pass,score=describe(gg),events=gd),
            scope=dict(images=700,groups=290,gt=5296,H0_published_subgroup_mAP12=subpoints))
c.write(JOB/'result.json',report)
print('B700 decision',report['verdict'],checks,flush=True)
