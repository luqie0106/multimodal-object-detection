"""The authorized, frozen V0×OWL four-cell H600 S0 comparison. No training or Test1000."""
from collections import defaultdict
from pathlib import Path
from dataclasses import replace
import gzip,json,os,runpy,sys,time

from launch import ROOT,RUN,V0,OWL,RECOVERY,contract
legacy=runpy.run_path(str(V0/'vp_v0.py'))
AUTH,OWL_AUTH,V0_ROWS,manifest,read,save,sha=(legacy[k] for k in
                         ('AUTH','OWL_AUTH','V0_ROWS','manifest','read','save','sha'))
CORE=ROOT/'runs/research/mature-replay-20261217a/joint/core.py'
POLLS=('P2E2','P13E2')
ARMS=('REF','O','V','OV')

def checked_assets(variant,rc):
    assert rc['experiment_exit_code']==0 or (variant=='owl' and rc['charges']['infer']['exit_code']==0)
    p=(OWL if variant=='owl' else V0)/('native.json' if variant=='owl' else 'native-v0.json')
    assert rc['assets'][p.name]==sha(p),('seal',variant)
    return read(p)

def banks(rows):
    from e05_competition_eval import Box,valid_box
    rc=read(V0/'export-complete.json')
    owlrc=read(OWL/'complete.json')
    vr=checked_assets('v0',rc);op=checked_assets('owl',owlrc)
    assert vr['approval']==AUTH and op['approval']==OWL_AUTH and vr['images']==op['images']==600
    assert vr['variant']=='V0' and vr['labels_read'] is False and vr['test1000'] is False
    assert vr['native_nms']==op['nms']==.70 and vr['confidence_floor']==op['confidence']==.001 and vr['top300']==op['topk']==300
    assert op['manifest_sha256']==sha(OWL/'assets.json')
    spec=read(ROOT/'mmd_r38_r39_v16.json')
    for field,p in (('official_h600_manifest_sha256',spec['manifest']['path']),('h600_dimensions_sha256',spec['dimensions']['path'])):
        assert vr[field]==sha(ROOT/p)
    vp=V0/V0_ROWS; ow=OWL/'H600-native.jsonl.gz'
    assert sha(vp)==vr['candidate_sha256'] and sha(ow)==op['candidate_sha256']
    from_owl=runpy.run_path(str(OWL/'execute.py'))['transformed']
    v={};o={}
    with gzip.open(vp,'rt') as vf,gzip.open(ow,'rt') as of:
        for stem,_,dims in rows:
            vrow=json.loads(next(vf));orow=json.loads(next(of))
            assert vrow[:2]==orow[:2]==[stem,dims]
            v[stem]=[]
            for j,(idx,c,x,y,w,h,s) in enumerate(vrow[2]):
                assert idx==j and type(c) is int and 0<=c<12 and .001-1e-8<=s<=1
                b=Box(c,(x,y,w,h),s)
                assert valid_box(b),stem
                v[stem].append(b)
            assert len(v[stem])<=300 and sorted(v[stem],key=lambda z:-z.confidence)==v[stem],stem
            o[stem]=from_owl(*orow[:1],*orow[2:],dims)
        assert next(vf,None) is None and next(of,None) is None
    assert sum(map(len,v.values()))==vr['rows'] and sum(map(len,o.values()))==op['rows_kept']
    return v,o,vr,op,owlrc

def old_reuse(ns, owlrc, orec, stems, np):
    if owlrc['outcome']!='COMPLETE_REVIEW_REQUIRED':
        return {},{},'O native valid; prior scores unavailable, compose same O once'
    r=OWL/'result.json'; z=OWL/'sealed-S0.json.gz'; l=OWL/'e05-paired-ledger.npz'
    assert owlrc['assets']['result.json']==sha(r)
    j=read(r)
    assert j['approval']==OWL_AUTH and j['images']==600 and j['GT']==4028
    assert j['native_sha256']==orec['candidate_sha256'] and j['predictions_sha256']==sha(z) and j['ledger_sha256']==sha(l)
    from e05_competition_eval import Box
    with gzip.open(z,'rt') as f:
        seal=json.load(f)
    pred={};met={}
    with np.load(l,allow_pickle=False) as x:
        for pool in POLLS:
            for a,k,src in [('REF','REF','reference'),('O','OWL2','owl_plus2')]:
                tag=pool+'-'+k
                d=seal[tag]; assert set(d)==set(stems)
                p={s:[Box(c,(xx,yy,w,h),v) for c,xx,yy,w,h,v in d[s]] for s in stems}
                if a=='REF':
                    assert p==ns['refs'][pool],pool
                loaded={k:x[tag+'_'+k] for k in ('ap','winners','covered','lengths')}
                refj=j['results'][pool][src]
                assert np.array_equal(loaded['ap'][0],refj['overall'])
                assert all(loaded[k].shape==sh for k,sh in [('ap',(606,12)),('winners',(4028,10)),('covered',(4028,10)),('lengths',(600,))])
                assert np.array_equal(loaded['lengths'],[len(p[s]) for s in stems])
                loaded.update(per_class=np.array(refj['per_class']),tp=np.array(refj['tp']),fp=np.array(refj['fp']))
                pred[(pool,a)]=p;met[(pool,a)]=loaded
    return pred,met,dict(receipt=sha(r),paired_ledger=sha(l),sealed=sha(z),replayed_existing_arms=False)

def replay_gate():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CUDA is not hidden'
    assert os.environ.get('VP12_APPROVAL')==AUTH,'original authorization does not match'
    assert os.environ.get('VP12_RECOVERY_APPROVAL')==RECOVERY,'recovery authorization does not match'
    assert os.sched_getaffinity(0)=={6},('actual replay affinity',sorted(os.sched_getaffinity(0)))

def has_member(group, source):
    # CORE.trace keeps each cluster in a list; groups are not matrices.
    return any(row[3]==source for row in group)

def main():
    replay_gate()
    contract()
    print('ACTUAL_AFFINITY',sorted(os.sched_getaffinity(0)),'CUDA_VISIBLE_DEVICES_EMPTY',flush=True)
    import numpy as np
    from e05_competition_eval import CLASSES, IOU_THRESHOLDS,iou, top_predictions,valid_box
    rows,_=manifest();stems=[s for s,_,_ in rows]
    v,o,vr,orec,owlrc=banks(rows)
    assert CLASSES==tuple(vr['classes']) or list(CLASSES)==vr['classes']
    ns=runpy.run_path(str(CORE))
    assert ns['stems']==stems and len(ns['streams'])==25
    preds,met,reuse=old_reuse(ns,owlrc,orec,stems,np)
    before=dict(zip(POLLS,(38.5,42.5)))
    pass0=time.process_time();wall0=time.monotonic();deadline=float(os.environ['CPU_DEADLINE'])
    def replay(pool,a):
        ns['switch'](pool); old=ns['ww']; n0=before[pool]
        assert len(old)==25 and sum(old)==n0
        extras={'O':(o,),'V':(v,),'OV':(o,v)}[a]
        w=[*old,*([2.]*len(extras))]
        assert sum(w)==n0+2*len(extras) and len(w)==25+len(extras)
        d={}
        for i,s in enumerate(stems,1):
            pp=[x[s] for _,x,_ in ns['streams']]+[x[s] for x in extras]
            if i<=32 and a=='V':
                assert ns['compose'](pp[:25],s,'REF')['REF']==ns['refs'][pool][s],('REF exact guard',pool,s)
            z=ns['fuse'](pp,.75,w)
            if i==1 and a=='O':
                trace=ns['trace'];world=trace.__globals__
                world['ww']=np.asarray(w)
                try: traced,members=trace(pp,.75)
                finally: world['ww']=old
                assert traced==z and len(members)==len(z),('OWL trace / exact fuse',pool)
                # Original OWL bug was in diagnostics, not scores or cluster geometry.
                assert [has_member(g,25) for g in members]==[(np.asarray(g)[:,3]==25).any() for g in members]
                print('OWL_LIST_COMPAT',pool,len(members),sum(has_member(g,25) for g in members),flush=True)
            pool_rows,kinds=ns['make_pool'](z,ns['c4'][s],ns['best'][s],sum(w),ns['cfg']['best_weight'])
            rc=np.clip(ns['heads'][ns['fold'][s]].predict(ns['pool_features'](pool_rows,pp[ns['ix']['R6']],pp[ns['ix']['R7']],kinds,'TransferExpanded')),.001,1.)
            ranked=[replace(b,confidence=float(np.sqrt(b.confidence*u))) for b,u in zip(pool_rows,rc)]
            d[s]=ns['submit'](ns['nms'](ranked,.9),0)
            assert top_predictions(d[s])==d[s] and len(d[s])<=100 and all(valid_box(b) for b in d[s])
            if i==32 or i%100==0:
                assert time.monotonic()<deadline-15,('wall guard',pool,a,i)
                print(pool,a,i,'cpu',round(time.process_time()-pass0,3),flush=True)
        return d
    # No annotation read before every candidate bank is sealed on these exact 600 images.
    for pool in POLLS:
        preds.setdefault((pool,'REF'),ns['refs'][pool])
        for a in ARMS[1:]:
            if (pool,a) not in preds:
                preds[(pool,a)]=replay(pool,a)
    final=RUN/'joint-S0.json.gz'
    with gzip.open(final.with_suffix('.part'),'xt',compresslevel=3) as f:
        json.dump({pool+'-'+a:{s:[[b.category,*b.xywh,b.confidence] for b in dd] for s,dd in p.items()}
            for (pool,a),p in preds.items()},f,allow_nan=False,separators=(',',':'))
    final.with_suffix('.part').rename(final)
    final_sha=sha(final)
    scorer,gt,W,cnt,keys=ns['evaluation']()
    assert len(W)==606 and len(keys)==4028
    for pool in POLLS:
        for a in ARMS:
            key=(pool,a)
            if key not in met:
                met[key]=scorer.assess_arm(preds[key],gt,stems,W,cnt,keys,None,pool+'-'+a)
        assert abs(met[(pool,'REF')]['ap'][0,0]-ns['scope'][pool]['irx_pct']['mAP50-95'])<1e-8
    by_image_gt=defaultdict(list)
    for (s,j),idx in keys.items():by_image_gt[s].append((gt[s][j],idx))
    th=np.array(IOU_THRESHOLDS)
    strict={s:defaultdict(list) for s in stems}
    for s in stems:
        for box in v[s]+o[s]:strict[s][box.category].append(box.xyxy)
    def dups(pred,out):
        # A false seat overlapping a GT already consumed by a preceding same-class seat.
        nn=np.zeros(10,int);win=out['winners']
        for s in stems:
            by_class=defaultdict(list)
            for g,idx in by_image_gt[s]:by_class[g.category].append((g,idx))
            matched=defaultdict(set)
            for _,idx in by_image_gt[s]:
                for t,j in enumerate(win[idx]):
                    if j>=0:matched[t].add(j)
            for j,b in enumerate(pred[s]):
                for g,idx in by_class[b.category]:
                    d=iou(b.xyxy,g.xyxy)
                    if d<.5:continue
                    jj=win[idx]
                    for t in np.flatnonzero((jj>=0)&(jj<j)&(d>=th)):
                        if j not in matched[t]:matched[t].add(j);nn[t]+=1
        return nn
    def pack(x,p):
        return dict(metric_names=scorer.META,ap=x['ap'][0],per_class=x['per_class'],TP=np.array(x['tp']).reshape(-1,10).sum(0),
                    FP=np.array(x['fp']).reshape(-1,10).sum(0),duplicate_FP=dups(p,x),rows=int(x['lengths'].sum()))
    def contrast(x):
        return dict(point=x[0],ci95=np.quantile(x[1:601],(.025,.975),axis=0).T,five_folds=x[601:])
    record=dict(authorization=RECOVERY,original_authorization=AUTH, protocol='frozen VP12 V0 + OWLv2 2x2 S0; H600 is one historical domain',images=600,gt=4028,
                owl_native_sha=orec['candidate_sha256'],v0_native_sha=vr['candidate_sha256'],s0_predictions_sha=final_sha,
                reuse=reuse,results={})
    for pool in POLLS:
        q={a:met[(pool,a)] for a in ARMS}
        R,O,V,OV=(q[a]['ap'] for a in ARMS)
        deltas={'OV-REF':OV-R,'OV-O':OV-O,'OV-V':OV-V,'V-REF':V-R,'O-REF':O-R,
                'D':OV-np.maximum(np.maximum(R,O),V),'I':OV-O-V+R}
        hit={a:q[a]['winners']>=0 for a in ARMS}
        paired={}
        for a,b in [('OV','REF'),('OV','O'),('OV','V'),('O','REF'),('V','REF')]:
            gain=hit[a]&~hit[b];loss=hit[b]&~hit[a]
            novel=np.zeros(10,int)
            for (s,j),idx in keys.items():
                if not gain[idx,0:].any():continue
                g=gt[s][j]
                best=max((iou(g.xyxy,u) for u in strict[s][g.category]),default=0)
                novel+=gain[idx]&(best>=th)
            paired[a+'-'+b]=dict(new=gain.sum(0),lost=loss.sum(0),new_with_O_or_V_native_same_class_overlap=novel)
        record['results'][pool]=dict(weights=[before[pool],before[pool]+2,before[pool]+2,before[pool]+4],
              routes=[25,26,26,27],arms={a:pack(q[a],preds[(pool,a)]) for a in ARMS},
              contrasts={k:contrast(x) for k,x in deltas.items()},strict_GT=paired)
    lp=RUN/'joint-e05.npz'
    np.savez_compressed(lp,**{p+'-'+a+'_'+k:m[k] for (p,a),m in met.items() for k in ('ap','winners','covered','lengths')})
    record.update(ledger_sha=sha(lp),score_replay_cpu_s=time.process_time()-pass0,score_replay_wall_s=time.monotonic()-wall0)
    save(RUN/'joint-result.json',record)
    print('JOINT_COMPLETE',[(p,x['contrasts']['D']['point'][0]) for p,x in record['results'].items()],flush=True)

if __name__=='__main__':main()
