"""Frozen B243 scene-OOF association falsification, single-CPU only."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import resource
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from instance_smoke import setup, frame, train, merge, pair_tensor, SEED
from e05_competition_eval import CLASSES, IOU_THRESHOLDS, iou, score_competition, top_predictions

ARMS=('REF','GEO','NATIVE','PERM','MATCH_NATIVE','MATCH_GEO')
COMPARE=(('NATIVE','REF'),('NATIVE','GEO'),('NATIVE','PERM'),('MATCH_NATIVE','MATCH_GEO'))
REPS=499
THRESH=(.75,.85)
CUTS=(.05,.20,.50)

def hd(value):
    return hashlib.sha256(value.encode()).hexdigest()

def gt_pairs(f, take):
    ids=f[-1]
    a,b=f[6][take],f[7][take]
    return {tuple(sorted((int(ids[i]),int(ids[j])))) for i,j in zip(a,b)}

def p_dict(f, score):
    return dict(zip(zip(f[6].tolist(),f[7].tolist()),map(float,score)))

def offer_scores(ch, event, partners, table):
    _,i,_=event
    ps=[table[min(i,j),max(i,j)] for j in partners]
    return (1-min(ps),min(ps)<=.15 and max(ps)<.50) if ch=='veto_override' else (min(ps),min(ps)>=.90)

def dose_match(f, traces, pv, pg):
    # Every selected image/class block gets exactly one action in each matched arm.
    v,g=p_dict(f,pv),p_dict(f,pg)
    byclass=defaultdict(list)
    for c,event,partners,ov in traces:
        channel,i,_=event
        key=(channel,int(f[3][i]),tuple(sorted(set(int(f[3][k]) for k in partners))),int(np.searchsorted(THRESH,ov)))
        vv,qual=offer_scores(channel,event,partners,v)
        gg,_=offer_scores(channel,event,partners,g)
        byclass[c].append((key,event,vv,gg,qual))
    left={}; right={}; record=[]
    for c, offers in byclass.items():
        eligible=[t for t in offers if t[-1]]
        if not eligible:continue
        key,ev,vv,_,_=max(eligible,key=lambda t:(t[2],-t[1][1],-t[1][2]))
        same=[t for t in offers if t[0]==key]
        _,eg,_,gg,_=max(same,key=lambda t:(t[3],-t[1][1],-t[1][2]))
        left[c],right[c]=ev,eg
        record.append((c,key,ev,eg,len(same),vv,gg))
    return left,right,record

def permuted(f, image):
    # Infer separately within each held-out image/family/class/score band.
    groups=defaultdict(list);m=np.arange(len(f[4]))
    for i,(p,c,s) in enumerate(zip(f[3],f[2][:,0],f[2][:,-1])):
        groups[int(p),int(c),int(np.searchsorted(CUTS,s))].append(i)
    for key, ids in sorted(groups.items()):
        if len(ids)>1:
            r=np.random.default_rng(int(hd(f'{SEED}:perm:{image}:{key}')[:16],16))
            order=r.permutation(ids)
            m[order]=np.roll(order,1)
    ff=list(f); ff[4]=f[4][m]
    return tuple(ff),int((m!=np.arange(len(m))).sum())

def action_evidence(owner, acts):
    out=Counter()
    for _,(kind,i,_),partners,_ in acts:
        pairs=[int(owner[i]==owner[j]) for j in partners if owner[i]>=0 and owner[j]>=0]
        if (kind=='bridges' and 0 in pairs) or (kind=='veto_override' and 1 in pairs):
            v='GT_conflicts_with_action'
        elif len(pairs)!=len(partners):
            v='insufficient_identity_label'
        else:
            v='GT_supports_action'
        out[f'{kind}:{v}']+=1
    return out

def flags_for(truth,preds,names):
    """Cache E05 matching per image; bootstrap keeps exact ties and rematch semantics."""
    out=[]
    counts=np.zeros((len(names),len(CLASSES)),dtype=np.int32)
    for j,n in enumerate(names):
        targets=defaultdict(list)
        for box in truth[n]:targets[box.category].append(box.xyxy)
        present=defaultdict(list)
        for box in top_predictions(preds[n]): present[box.category].append(box)
        row=[]
        for c in range(len(CLASSES)):
            gt=targets[c];pp=present[c];counts[j,c]=len(gt)
            score=np.array([x.confidence for x in pp],np.float64)
            match=np.full((len(pp),10),-1,np.int32)
            overlap=[sorted(((i,iou(box.xyxy,q)) for i,q in enumerate(gt)),key=lambda pair:-pair[1]) for box in pp]
            for k,threshold in enumerate(IOU_THRESHOLDS):
                used=set()
                for i,opts in enumerate(overlap):
                    t=next((t for t,o in opts if o>=threshold and t not in used),-1)
                    if t!=-1:
                        used.add(t);match[i,k]=t
            row.append((score,match))
        out.append(row)
    return list(zip(*out)),counts

def cached_score(bank, seq):
    data,ct=bank
    num=ct[seq].sum(axis=0)
    ap=0.
    samples=np.arange(101)
    for c,rows in enumerate(data):
        total=int(num[c])
        if not total: continue
        s=np.concatenate([rows[j][0] for j in seq])
        m=np.concatenate([rows[j][1] for j in seq])
        if not len(s): continue
        # A cloned image appears in normal canonical image order, so stable score sort
        # reproduces E05's deterministic source order even for cross-image ties.
        m=m[np.argsort(-s,kind='stable')]
        for i in range(10):
            ranks=np.flatnonzero(m[:,i]>=0)+1
            ov=np.arange(1,len(ranks)+1)
            envelope=np.r_[np.maximum.accumulate((ov/ranks)[::-1])[::-1],0.]
            ap+=float(np.mean(envelope[np.searchsorted(100*ov,samples*total,side='right')]))
    return ap/(12*10)

def match_counts(ref, new, names):
    out={}
    for k in (0,5,8,9):
        lost=got=tp0=tp1=0; cls={}
        for c, (a, b) in enumerate(zip(ref[0],new[0])):
            rr=nn=ll=gg=0
            for j,_ in enumerate(names):
                x={int(q) for q in a[j][1][:,k] if q>=0}
                y={int(q) for q in b[j][1][:,k] if q>=0}
                rr+=len(x);nn+=len(y);ll+=len(x-y);gg+=len(y-x)
            lost+=ll;got+=gg;tp0+=rr;tp1+=nn
            cls[CLASSES[c]]={'lost':ll,'gained':gg}
        out[str(IOU_THRESHOLDS[k])]={'ref_tp':tp0,'new_tp':tp1,'lost':lost,'gained':got,'per_class':cls}
    return out

def formal(out):
    t0=time.monotonic(); c0=time.process_time()
    docs,y,scenes=setup(full=True); names=list(scenes)
    frame_index=defaultdict(list)
    for n,s in scenes.items(): frame_index[s].append(n)
    folds=[[] for _ in range(5)]
    for s in sorted(frame_index,key=lambda v:hd(f'{SEED}:fold:{v}')):
        k=min(range(5),key=lambda j:(len(folds[j]),j))
        folds[k].extend(frame_index[s])
    f_i={n:k for k,items in enumerate(folds) for n in items}
    assert set(f_i)==set(names) and sum(len(a) for a in folds)==len(names)==243
    assert all(len({f_i[n] for n in v})==1 for v in frame_index.values())
    fs={n:frame([d[n] for d in docs],y[n],record_identity=True) for n in names}
    preds={a:{} for a in ARMS}
    events={a:Counter() for a in ARMS}; evidence={a:Counter() for a in ARMS}; fold_rows=[]; ledger={}
    for k in range(5):
        fit=[n for n in names if f_i[n]!=k]; test=[n for n in names if f_i[n]==k]
        x=pair_tensor([fs[n] for n in fit])
        gm,vm=train(x,False),train(x,True)
        pair_labels=[]; pair_scores={'GEO':[],'NATIVE':[]}
        seen_scene=set(); distinct=0; native_m=0; geom_m=0; different_m=0
        counts_fc={a:Counter() for a in ARMS}
        for n in test:
            f=fs[n]; p=pair_tensor([f],False); traces=[]
            preds['REF'][n],log=merge(f,trace=traces)
            assert not any(log.values()) or log.get('identity_ambiguous')
            ff,perm_count=permuted(f,n)
            with torch.no_grad():
                s_g=torch.sigmoid(gm(*p[:-1])).numpy()
                s_n=torch.sigmoid(vm(*p[:-1])).numpy()
                s_p=torch.sigmoid(vm(*pair_tensor([ff],False)[:-1])).numpy()
            actlog={}
            for a,s in (('GEO',s_g),('NATIVE',s_n),('PERM',s_p)):
                actlog[a]=[];preds[a][n],log=merge(f,s,audit=actlog[a])
                counts_fc[a].update(log)
            m1,m2,logs=dose_match(f,traces,s_n,s_g)
            for a,m in (('MATCH_NATIVE',m1),('MATCH_GEO',m2)):
                actlog[a]=[];preds[a][n],log=merge(f,forced=m,audit=actlog[a])
                counts_fc[a].update(log)
            for a,acts in actlog.items(): evidence[a].update(action_evidence(f[-1],acts))
            assert sorted(m1)==sorted(m2)
            negative=f[9]==0; n_d=len(gt_pairs(f,negative))
            if n_d:seen_scene.add(scenes[n])
            distinct+=n_d
            native_m+=len(m1);geom_m+=len(m2)
            different_m+=sum(q[2]!=q[3] for q in logs)
            pair_labels.extend(f[9][f[9]>=0].tolist())
            pair_scores['GEO'].extend(s_g[f[9]>=0].tolist())
            pair_scores['NATIVE'].extend(s_n[f[9]>=0].tolist())
            ledger[n]={'permuted_rows':perm_count,'rows':len(f[4]),'offers':len(traces),
                       'matched':logs,'actions':actlog,'distinct_gt_negative_pairs':n_d}
        assert {a:counts_fc['MATCH_NATIVE'][a] for a in ('veto_override','bridges')}=={a:counts_fc['MATCH_GEO'][a] for a in ('veto_override','bridges')}
        for a in ARMS:events[a].update(counts_fc[a])
        tr={n:y[n] for n in test}
        vals={a:score_competition(tr,{n:preds[a][n] for n in test})['mAP50-95'] for a in ARMS}
        fold_rows.append({'k':k,'test_images':len(test),'test_scenes':len({scenes[n] for n in test}),
                        'train_labelled':len(x[-1]),'train_negative':int((x[-1]==0).sum()),
                        'test_labelled':len(pair_labels),'test_negative':pair_labels.count(0),
                        'distinct_gt_negative_pairs':distinct,'scenes_with_distinct_gt_negative':len(seen_scene),
                        'pair_auc_descriptive':{a:roc_auc_score(pair_labels,ss) if len(set(pair_labels))==2 else None for a,ss in pair_scores.items()},
                        'actions':{a:dict(b) for a,b in counts_fc.items()},
                        'matched_actions':native_m,'matched_non_identical_choices':different_m,'scores':vals})
        print(f'fold {k} sealed, {len(test)} images',flush=True)
    data={a:{n:preds[a][n] for n in names} for a in ARMS}; truth={n:y[n] for n in names}
    banks={a:flags_for(truth,p,names) for a,p in data.items()}
    scores={a:score_competition(truth,p) for a,p in data.items()}
    canon=np.arange(len(names))
    for a,bank in banks.items():assert abs(cached_score(bank,canon)-scores[a]['mAP50-95'])<=1e-13, a
    scene_ids={s:i for i,s in enumerate(sorted(frame_index))}; scene_arr=np.array([scene_ids[scenes[n]] for n in names]); ns=len(scene_ids)
    rng=np.random.default_rng(SEED)
    bootstrap={f'{a}-{b}':[] for a,b in COMPARE}
    for rep in range(REPS):
        weights=np.bincount(rng.integers(ns,size=ns),minlength=ns)
        seq=np.repeat(canon,weights[scene_arr])
        s={a:cached_score(banks[a],seq) for a in ['REF','GEO','NATIVE','PERM','MATCH_NATIVE','MATCH_GEO']}
        if rep==0:
            # Compare each arm on one actual duplicated-scene resample, not just identity weights.
            info=dict(enumerate(y[names[i]] for i in seq))
            for a in ARMS:
                sample=dict(enumerate(data[a][names[i]] for i in seq))
                assert abs(s[a]-score_competition(info,sample)['mAP50-95'])<=1e-13, a
        for a,b in COMPARE:bootstrap[f'{a}-{b}'].append(100*(s[a]-s[b]))
        if rep%100==99: print(f'{rep+1} paired scene replicates',flush=True)
    delta={f'{a}-{b}':{'pp':100*(scores[a]['mAP50-95']-scores[b]['mAP50-95']),
                         'ci95_pp':np.quantile(bootstrap[f'{a}-{b}'],[.025,.975]).tolist(),
                         'fold_delta_pp':[100*(f['scores'][a]-f['scores'][b]) for f in fold_rows]}
           for a,b in COMPARE}
    summary={'scope':'B243 scene-grouped OOF; no H600/Test1000','images':len(names),'scenes':ns,
             'bootstrap_seed':SEED,'reps':REPS,'scores':scores,'paired_delta':delta,'folds':fold_rows,
             'actions':{a:dict(x) for a,x in events.items()},'action_GT_evidence':{a:dict(x) for a,x in evidence.items()},'matches_vs_REF':{a:match_counts(banks['REF'],banks[a],names) for a in ARMS[1:]},
             'perm_rows':sum(v['permuted_rows'] for v in ledger.values()),'pair_rows':sum(v['rows'] for v in ledger.values()),
             'changed_image_count':{a:sum(data[a][n]!=data['REF'][n] for n in names) for a in ARMS[1:]}}
    out.mkdir(mode=0o700,exist_ok=True)
    assert not (out/'summary.json').exists()
    with gzip.open(out/'private_replay.json.gz','wt',compresslevel=2) as g:
        json.dump({'fold_index':f_i,'replay':ledger,'bootstrap_deltas_pp':bootstrap,
                   'predictions':{a:{n:[[b.category,*b.xywh,b.confidence] for b in bs] for n,bs in q.items()} for a,q in data.items()}},g,separators=(',',':'))
    summary['process_usage']={'cpu_s':time.process_time()-c0,'wall_s':time.monotonic()-t0,
                              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'gpu_s':0,
                              'artifact_bytes':(out/'private_replay.json.gz').stat().st_size}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'usage':summary['process_usage'],'paired_delta':delta,'actions':summary['actions']}),flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2
    formal(Path(sys.argv[1]))
