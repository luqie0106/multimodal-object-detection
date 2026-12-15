"""Read-only R20 D1 attribution, exact frozen B700 candidates; zero fits, zero GPU."""
import os
from bisect import bisect_right
from collections import defaultdict
from clusters import Domain, RESULT, METRICS, E, Box, iou, np, read, sha, write
from e05_competition_eval import CLASSES, IOU_THRESHOLDS, ap101, top_predictions

T=IOU_THRESHOLDS


def eval_exact(gt, pred):
    """Match independently within each image/class, then use the official global rank DP."""
    # Official global sorting interleaves independent images; the within-image tie order
    # is preserved and each image/class's matched-GT set is independent.
    truth={}; counts=Counter(); ranked=defaultdict(list)
    winner={t:{} for t in T}; coverage={t:set() for t in T}
    for s,tgt in gt.items():
        by=defaultdict(list)
        for i,g in enumerate(tgt):by[g.category].append((i,g.xyxy))
        for c,v in by.items():
            counts[c]+=len(v)
            for i,_g in v:truth[s,i]=c
        used={t:set() for t in T}
        assert top_predictions(pred[s])==pred[s],s
        for j,b in enumerate(pred[s]):
            pairs=[(i,iou(b.xyxy,g)) for i,g in by[b.category]]
            pairs.sort(key=lambda row:-row[1])
            flags=[]
            for t in T:
                if not pairs or pairs[0][1]<t:
                    flags.append(False);continue
                options=[i for i,q in pairs if q>=t]
                coverage[t].update((s,i) for i in options)
                g=next((i for i in options if i not in used[t]),None)
                flags.append(g is not None)
                if g is not None:
                    used[t].add(g);winner[t][s,g]=j
            ranked[b.category].append((b.confidence,flags))
    actual=E.metrics(gt,pred)
    for c,name in enumerate(CLASSES):
        rows=sorted(ranked[c],key=lambda row:-row[0])
        for i,t in enumerate(T):
            got=ap101((v[1][i] for v in rows),counts[c])
            expected=actual['per_class'][name]['by_iou'][f'{t:.2f}']
            assert abs(got-expected)<1e-12,(c,t,got,expected)
    return dict(metrics=actual,winner=winner,coverage=coverage)


def score_bins(ref):
    scores=defaultdict(list)
    for rows in ref.values():
        for b in rows:scores[b.category].append(b.confidence)
    return {c:np.quantile(s,[.25,.5,.75]).tolist() for c,s in scores.items()}


def event_table(gt,ref,edges,base,arm,selected):
    # A lost GT is assigned to the original winning W0 row's score quartile;
    # an gained GT is assigned to the new winning row's *same unmodified original* score.
    # All bins are class-conditional and common across arms and IoU thresholds.
    results={}
    for t in T:
        b,a=base['winner'][t],arm['winner'][t]
        bc,ac=base['coverage'][t],arm['coverage'][t]
        cls_bin=defaultdict(Counter); summary=Counter()
        for k in b.keys()|a.keys():
            s,g=k;c=gt[s][g].category
            if k not in b:
                row=a[k]; kind='gain_with_prior_coverage' if k in bc else 'gain_new_coverage'
                summary['gain']+=1
            elif k not in a:
                row=b[k]; kind='loss_despite_coverage' if k in ac else 'loss_no_remaining_coverage'
                summary['loss']+=1
            else:
                if a[k]==b[k]:
                    summary['stable_tp']+=1;continue
                row=a[k];kind='tp_identity_changed'
                old_score=ref[s][b[k]].confidence;new_score=ref[s][row].confidence
                summary['identity_changed_'+('higher' if new_score>old_score else 'lower' if new_score<old_score else 'tied')]+=1
            summary[kind]+=1
            assert ref[s][row].category==c
            score=ref[s][row].confidence;quartile=1+bisect_right(edges[c],score)
            d=cls_bin[CLASSES[c],quartile]
            d[kind]+=1
            d[kind+('_W0_matched_multi' if (s,row) in selected else '_other')]+=1
        summary.update(W0_tp=len(b),arm_tp=len(a),W0_coverage=len(bc),arm_coverage=len(ac),
                       coverage_gain=len(ac-bc),coverage_loss=len(bc-ac))
        assert summary['gain']-summary['loss']==len(a)-len(b)
        results[f'{t:.2f}']=dict(summary=summary,by_class_and_original_score_quartile={
            name:{f'Q{q}':cls_bin[name,q] for q in range(1,5)} for name in CLASSES})
    return results


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    source=read(RESULT/'lgf.json')
    assert source['status']=='stop_G-A'
    P={a:RESULT/f'D1_{a}.npz' for a in ('W0','W3')}
    for a,p in P.items():assert sha(p)==source['D1']['arms'][a]['cache_sha']
    domain=Domain('B')
    assert domain.info==source['D1']['data'] or __import__('json').loads(__import__('json').dumps(domain.info))==source['D1']['data']
    with np.load(P['W0']) as f:base_z=f['coords']
    with np.load(P['W3']) as f:w3_z=f['coords']
    assert np.array_equal(base_z,np.asarray([c.ref.xyxy for c in domain.multi]))
    assert base_z.shape==w3_z.shape and np.isfinite(w3_z).all()
    pick=np.array([r.gt is not None for r in domain.multi])
    assert (pick.sum(),len(pick))==(4328,34931)
    selected={(r.stem,r.row) for r in domain.multi if r.gt is not None}
    edges=score_bins(domain.ref)
    fmt=lambda r:[100*r['mAP50-95']]+[100*v for v in r['by_iou'].values()]
    base=eval_exact(domain.gt,domain.ref)
    assert np.max(np.abs(np.array(fmt(base['metrics']))-source['D1']['arms']['W0']['ap']))<1e-10
    result=dict(frozen_lgf_sha256=sha(RESULT/'lgf.json'),cache_sha256={a:sha(p) for a,p in P.items()},
                scope='B700 only; fixed scores, categories, identity, Top100, W3 coordinates from D1',metrics_order=METRICS,
                changed_multi=dict(matched=int(pick.sum()),unmatched=int((~pick).sum())),
                quartiles={CLASSES[c]:v for c,v in edges.items()},
                quartile_rule='Per class, percentiles of all original Top100 scores incl. ties; equality goes to upper bin. Loss uses W0 winner, gain/ID-change uses arm winner original score.',
                definitions={'coverage':'at least one same-class eligible box above threshold, ignores one-to-one assignment',
                  'gain_with_prior_coverage':'not a W0 official TP despite coverage; now an official TP',
                  'loss_despite_coverage':'W0 official TP, arm has coverage but does not claim GT',
                  'tp_identity_changed':'both score as TP but different row IDs, not a TP gain/loss'},
                identity=dict(frozen_w0_coordinates_exact=True,w0_score_parity=True,w3_score_parity=False,official_class_iou_ap_reproduced=True),
                W0=base['metrics'], arms={})
    for name,p in [('W3-full',np.ones_like(pick)),('W3-matched',pick),('W3-unmatched',~pick)]:
        # Never reserialize the W0 coordinates on untouched rows, preserves exact baseline.
        bank={s:boxes.copy() for s,boxes in domain.ref.items()}
        changed=domain.predictions(w3_z)
        for row,do in zip(domain.multi,p):
            if do:bank[row.stem][row.row]=changed[row.stem][row.row]
        total=0
        for s,rows in bank.items():
            old=domain.ref[s];assert len(rows)==len(old)
            for b,o in zip(rows,old):
                assert (b.category,b.confidence)==(o.category,o.confidence)
                total+=b.xywh!=o.xywh
        if name=='W3-full':assert bank==changed
        arm=eval_exact(domain.gt,bank)
        if name=='W3-full':
            assert np.max(np.abs(np.array(fmt(arm['metrics']))-source['D1']['arms']['W3']['ap']))<1e-10
            result['identity']['w3_score_parity']=True
        result['arms'][name]=dict(evaluated=arm['metrics'],delta_pp=(np.array(fmt(arm['metrics']))-fmt(base['metrics'])).tolist(),
            actual_changed_rows=total,events=event_table(domain.gt,domain.ref,edges,base,arm,selected))
        print(name,result['arms'][name]['delta_pp'],result['arms'][name]['events']['0.95']['summary'],flush=True)
    write(RESULT/'w3_coverage_ablation.json',result)


if __name__=='__main__':
    from collections import Counter
    run()
