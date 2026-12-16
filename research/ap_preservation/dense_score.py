"""Frozen B700 WBF transfer check. No M, H600 or Test1000."""
from pathlib import Path
import os, sys
import numpy as np
from collections import Counter
ROOT=Path.cwd()
RUN=ROOT/'runs/research'
OUT=Path(__file__).resolve().parent
REUSE=RUN/'ap-preservation-a-20261216a'
sys.path.insert(0,str(REUSE))
import assess as S
from decode import FILES
from assess import C, Box, TS, CLASSES, ledger
from e05_competition_eval import top_predictions, iou

def write(name,doc):
    with (OUT/name).open('x') as f:
        import json
        json.dump(doc,f,allow_nan=False,default=lambda x:x.tolist(),indent=2)
        f.write('\n')

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    import hashlib
    verify=C.read(OUT/'export.json')
    release=C.read(OUT/'train/run_receipt.json')
    assert release['status']=='passed' and verify['domain']=='B700'
    for f in ('assess.py','decode.py','matching.py'):
        assert C.sha(REUSE/f)==dict((v,k) for k,v in (line.split() for line in (REUSE/'frozen.sha256').read_text().splitlines()))[f]
    assert (REUSE/'source').read_text().strip()=='3ba14d256df4f42c2d770028578d1e72d3bb87ab'
    pnew=OUT/'B-native.json'
    assert C.sha(pnew)==verify['native_sha256']
    assert C.sha(C.SPLITS['B'])=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    for name in 'FRD':
        path,hash0=FILES[name]
        assert C.sha(path)==hash0
    stems,gt,_=C.annotation('B')
    _,groups,boot,masks=C.partition(stems,gt,'B')
    scenes=sorted(set(groups.values())); g=np.array([groups[s] for s in stems])
    weights=np.vstack([np.ones(700,int),boot,*masks.values(),*[g!=x for x in scenes]])
    assert weights.shape==(896,700)
    count=np.asarray([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    assert count.sum()==5296
    native={k:C.candidates(FILE[0],stems) for k,FILE in FILES.items() if k in 'FRD'}
    native['Fplus']=C.candidates(pnew,stems)
    orig={k:{s:top_predictions(r[s]) for s in stems} for k,r in native.items() if k in ('F','Fplus')}
    ledger.Counter=Counter
    allmax=[]; flow={k:[] for k in ('REF','AUX')}; origin={k:[] for k in flow}
    WW=(2,4,4)
    for s in stems:
        gtxy=np.array([[b.category,*b.xyxy] for b in gt[s]]).reshape(-1,5)
        allmax.append(np.array([S.overlap(np.array([[b.category,*b.xyxy] for b in native[k][s]]).reshape(-1,5),
            gtxy).max(0,initial=0.) for k in ('F','Fplus','R','D')]))
        for arm,k in (('REF','F'),('AUX','Fplus')):
            bs,mem,_=C.trace([native[x][s] for x in (k,'R','D')],WW,verify=False)
            assert top_predictions(bs)==bs[:100]
            orig.setdefault(arm,{})[s]=bs[:100]
            origin[arm].append([sorted(set(int(row[3]) for row in m)) for m in mem[:100]])
            z=S.overlap(np.array([[b.category,*b.xyxy] for b in bs]).reshape(-1,5),gtxy)
            flow[arm].append(np.stack([z.max(0,initial=0.)[:,None]>=TS,z[:100].max(0,initial=0.)[:,None]>=TS]))
    keys={(s,k):i for i,(s,k) in enumerate((s,k) for s in stems for k in range(len(gt[s])))}
    score=lambda z,k:S.assess_arm(z,gt,stems,weights,count,keys,None,k)
    r={k:score(v,k) for k,v in orig.items()}
    assert abs(r['F']['ap'][0,0]-42.07277381429581)<.00010,r['F']['ap'][0,0]
    prev=np.load(S.R20/'results/D1_W0.npz')['draws']
    assert abs(r['REF']['ap'][1:601,:11]-prev).max()<1e-8
    cut={s:min(len(orig['REF'][s]),len(orig['AUX'][s])) for s in stems}
    eq={k:r[k]['ap'] if all(len(orig[k][s])==cut[s] for s in stems) else score(
        {s:orig[k][s][:cut[s]] for s in stems},k+'_equal')['ap'] for k in ('REF','AUX')}
    d=r['AUX']['ap']-r['REF']['ap']; solo=r['Fplus']['ap']-r['F']['ap']; ed=eq['AUX']-eq['REF']
    gd=dict(solo_not_down=solo[0,0]>=0, d=d[0,0]>=.10,lower=np.quantile(d[1:601,0],.025)>0,
       folds=(d[601:606,0]>0).sum()>=4,mAP10=d[0,-1]>0,AP50=d[0,1]>=-.10,
       AP90_AP95=d[0,9:11].sum()>=0,equal_length=ed[0,0]>0)
    z=np.concatenate(allmax,axis=1)
    x= z[:,:,None]>=TS
    exclusive=x[1]&~x[[0,2,3]].any(0)
    old_exclusive=x[0]&~x[[1,2,3]].any(0)
    hit={k:v['winners']>=0 for k,v in r.items()}
    new,prev=hit['AUX'],hit['REF']; gain=new&~prev; lost=prev&~new
    both=new&prev
    change=np.zeros_like(both); by_others=np.zeros_like(both)
    for si,s in enumerate(stems):
        for j,_ in enumerate(gt[s]):
            row=keys[s,j]
            for t in np.flatnonzero(both[row]):
                a,b=r['AUX']['winners'][row,t],r['REF']['winners'][row,t]
                change[row,t]=orig['AUX'][s][a]!=orig['REF'][s][b] or origin['AUX'][si][a]!=origin['REF'][si][b]
            for t in np.flatnonzero(new[row]):
                by_others[row,t]=0 not in origin['AUX'][si][r['AUX']['winners'][row,t]]
    f={k:np.concatenate(v,axis=1) for k,v in flow.items()}
    nr={}
    for k,solo,kx in (('REF','F',0),('AUX','Fplus',1)):
        orig_cov=x[[kx,2,3]].any(0)
        avg,top=f[k]
        nr[k]=dict(native=orig_cov.sum(0),WBF_mean=avg.sum(0),top100=top.sum(0),TP=hit[k].sum(0),
           WBF_lost=(orig_cov&~avg).sum(0),WBF_created=(~orig_cov&avg).sum(0),
           top100_lost=(avg&~top).sum(0),greedy_missed=(top&~hit[k]).sum(0),
           solo_NMS70_top100_TP=hit[solo].sum(0))
    es=S.summary(ed,scenes)
    report=dict(domain='B700',spec='67e6ee7e9d257b2183d804414cc1263b84d02a82',
        review='5561d67b9cccf1826c78d80ac8e51ad6ac5fe7ee',metrics=S.META,classes=CLASSES,
        result='CANDIDATE_REVIEW_ONLY' if all(gd.values()) else 'STOP',gates=gd,
        arms={k:dict(ap=S.summary(v['ap'],scenes),class_by_iou=v['per_class']) for k,v in r.items()},
        contrasts=dict(W=S.summary(d,scenes),solo=S.summary(r['Fplus']['ap']-r['F']['ap'],scenes),equal=es),
        ledger=dict(WBF_flow=nr,rescued=gain.sum(0),damaged=lost.sum(0),changed_winner=change.sum(0),
            new_candidate_unique=exclusive.sum(0),old_candidate_unique=old_exclusive.sum(0),
            new_unique_solo_TP=(exclusive&hit['Fplus']).sum(0),
            new_unique_old_pool_already_hit=(exclusive&prev).sum(0),
            new_unique_net_rescue=(exclusive&gain).sum(0),
            unique_rescued_by_other_stream=(exclusive&gain&by_others).sum(0),
            lost_formal_TP_on_former_unique=(old_exclusive&lost).sum(0)))
    np.savez_compressed(OUT/'B-ledger.npz',stems=stems,native_max_iou=z,exclusive=exclusive,old_exclusive=old_exclusive,
        winner_changed=change,other_stream_winner=by_others, gt_key=np.array([(stems.index(s),k) for s,k in keys]),**{
        k+'_'+v:q for k,n in r.items() for v,q in n.items()})
    write('B-WBF-final.json',{k:{s:[[b.category,*b.xywh,b.confidence,origin[k][si][j]]
          for j,b in enumerate(orig[k][s])] for si,s in enumerate(stems)} for k in ('REF','AUX')})
    write('result.json',report)
    write('assets.json',{p.name:[p.stat().st_size,C.sha(p)] for p in [OUT/'B-ledger.npz',OUT/'B-native.json',
        OUT/'B-WBF-final.json',OUT/'export.json',OUT/'20-step-admission.json',OUT/'result.json']})
    print(report['result'],gd, 'W',d[0,0], 'equal',ed[0,0],flush=True)

if __name__=='__main__':
    main()
