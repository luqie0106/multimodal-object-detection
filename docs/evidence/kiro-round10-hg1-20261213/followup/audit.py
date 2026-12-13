"""Two individual HG1 sources, no stacks. Actual AP plus displacement and nondeployable diagnostics."""
from shared import *
from collections import defaultdict
scan=P.read(O/'scan.json')
weights=C.scene_draws(stems,scene,600,20261207)
gidx=defaultdict(list); NG=Counter()
for s in stems:
    for i,x in enumerate(truth[s]):
        gidx[s,x.category].append(i);NG[x.category]+=1

def arm(prim,alt,base,rhits,met,table):
    pred,f,counts=build(prim,alt)
    assert max(map(len,pred.values()))<=100
    m,t,_=V.score_table(truth,dims,stems,pred,weights)
    turnover,net=H.accounting(truth,pred,f,stems,rhits)
    matched=H.accounting(truth,pred,f,stems)
    kept={s:[b for b,x in zip(pred[s],f[s]) if not x] for s in stems}
    lost={s:len(base[s])-len(kept[s]) for s in stems}
    drop=stats(kept)
    assert sum(lost.values())==counts['primaries_displaced']
    ranks=defaultdict(list)
    for s in stems:
        for b,h in zip(pred[s],f[s]):
            ranks[b.category].append((b.confidence,id(b),h))
    for vv in ranks.values():vv.sort(key=lambda z:-z[0])
    headroom={}; gains={}
    occ={}
    for a,z in [(0,0),(1,5),(6,10),(11,100)]:
        sub={s for s in stems if a<=lost[s]<=z}
        occ[f'{a}-{z}']=dict(images=len(sub),evicted=sum(lost[s] for s in sub),
                        gt=sum(len(truth[s]) for s in sub),
                        net_tp={f'{thr:.2f}':sum(s in sub for c,s,k in y)-sum(s in sub for c,s,k in x)
                                for thr,x,y in zip(IOU_THRESHOLDS,rhits,matched) if thr in [.50,.75,.90,.95]})
    for thr,x,y in zip(IOU_THRESHOLDS,rhits,matched):
        key=f'{thr:.2f}'
        if thr in (.75,.9,.95):
            gains[key]=inventory({(s,gidx[s,c][k]) for c,s,k in y.keys()-x.keys()})
        win=set(y.values())
        a=[ap101([r in win for _,r,h in ranks[c]],NG[c]) for c in range(12)]
        assert abs(float(np.mean(a))-m['by_iou'][key])<1e-10
        # Deliberately impossible GT oracle, without any refill; only isolates added FP ranking cost.
        b=[ap101([r in win for _,r,h in ranks[c] if not h or r in win],NG[c]) for c in range(12)]
        headroom[key]=100*float(np.mean(np.subtract(b,a)))
    r=dict(counts=counts,ap={k:m[k] for k in H.KEYS+('by_iou',)},vs_REF=V.paired(t,table),
       folds_pp=B.fold_deltas(E,truth,stems,fold,pred,base),appended_tp=turnover,turnover=net,
       drop_only_minus_REF_pp=delta(drop,met),arm_minus_drop_only_pp=delta(m,drop),
       oracle_remove_added_fp_pp={**headroom,'mAP50-95':float(np.mean(list(headroom.values())))},
       class_ap_delta_pp={k:100*(v['AP50-95']-met['per_class'][k]['AP50-95']) for k,v in m['per_class'].items()},
       cost_by_evicted_slots=occ,gt_new=gains)
    return r,pred,f,matched,t
def baseline(p,prim):
    ref={s:top_predictions(prim[s]) for s in stems}
    met,table,_=V.score_table(truth,dims,stems,ref,weights)
    assert met['mAP50-95']==prev['sources'][p]['arms']['REF']['metrics']['mAP50-95']
    return ref,H.accounting(truth,ref,{s:[False]*len(ref[s]) for s in stems},stems),met,table
def bank(n):
    if n.startswith('R45'):
        m=scan['members'][n]['id']
        assert C.sha(m['path'])==m['sha256']
        return {s:top_predictions(b) for s,b in E.unpack(P.read(m['path'])).items()}
    return E.unpack(P.read(O/(n+'.json.gz')))
if __name__=='__main__':
    candidates=scan['distinct_counts']
    def unique(n):
        return min(sum(v[n][k]['only_this'] for k in ('0.9','0.95')) for v in scan['pools'].values())
    second=max(candidates,key=unique)
    assert scan['selected']=='RGB60' and second=='R45Final'
    out={'members':[scan['selected'],second],'second_basis':'maximize weaker pool post-cap unique .90+.95 events vs all screened alternatives; exploratory selection, no search on AP',
         'protocol':'fixed Kiro HG1 member variant; SAM33 and old Agree20; alternative alone; 600 scene-multinomial draws seed 20261207',
         'identity':{'main':'509761fb45a960d0366d149575a30250ccd38f19','hg1':prev['identity']['hedge_sha256'],'hg1_report':C.sha(prior/'hg1-h600/report.json'),'scores':prev['reference']['score_bank_sha256']},'pools':{}}
    for p in names:
        prim,ev=reference(p)
        b=baseline(p,prim)
        group=out['pools'][p]={'REF':{k:b[2][k] for k in H.KEYS}}
        hs=None
        for n in ['HS','ECDet',*out['members']]:
            alt=hgroup(prim,ev,None if n=='HS' else bank(n))
            r,pred,f,hits,t=arm(prim,alt,*b)
            if n=='HS': hs=t
            else:r['vs_HS']=V.paired(t,hs)
            if n in ('ECDet','HS'):
                pre=prev['sources'][p]['arms']['HE' if n=='ECDet' else n]
                assert r['ap']==pre['metrics'] and r['turnover']==pre['tp_turnover_by_iou']
            group[n]=r
            print(p,n,r['vs_REF']['mAP50-95'],r['folds_pp'],r['drop_only_minus_REF_pp'],flush=True)
            C.write_json(O/'audit.json',out)
