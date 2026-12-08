"""Bounded R14 Codex CPU research. Local H600 assets only; no inference or fitting."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np

from e05_competition_eval import Box, CLASSES, iou
from postproc_eval import fuse, submit
from r4b_evaluate import load_history, rank_diagnostics, scene_resamples
from r9_cpu.base import read_rows, sha
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import arr, iou_matrix, same_class_iou, gt_area_band, spearman
from r13_deim_research import save, cache, metrics

OUT = Path('runs/val/mmd-r14-codex')
ANCHOR = .5465620316777892
INDEX = Path('docs/MMD_R14_assets.json')


def load():
    idx = json.loads(INDEX.read_bytes())
    verified = {}
    def checked(record):
        p = Path(record['path'])
        if str(p) not in verified:
            actual = sha(p)
            assert actual == record['sha256'], p
            verified[str(p)] = actual
        return p
    for k in ['manifest', 'train_manifest', 'truth', 'dimensions', 'scene_groups', 'scene_slices']:
        checked(idx['h600'][k])
    stems_map, members, _ = load_history()
    yolo = [a for a in idx['train1400_assets'] if a['id'].startswith('F1/')]
    for a in yolo:
        p = checked(a['candidate']); c = a['id'].split('/')[1]
        if c not in members: members[c] = read_rows(p)
    truthraw = json.loads(gzip.decompress(checked(idx['h600']['truth']).read_bytes()))['truth']
    truth = {s: [Box(int(r[0]), tuple(r[1:5]), float(r[5])) for r in truthraw[s]] for s in stems_map}
    banks = {}
    for name, aid in [('B','RF-native-Best'), ('F','RF-native-Final'),
                      ('D','DEIM-Native-Final'), ('T','RT1400-1024')]:
        a = next(a for a in idx['train1400_assets'] if a['id'] == aid)
        banks[name] = read_rows(checked(a['candidate']))
    banks['D'] = {s:nms(v,.7) for s,v in banks['D'].items()}
    banks['T'] = {s:nms(v,.7) for s,v in banks['T'].items()}
    for bank in [*members.values(), *banks.values()]: assert bank.keys() == truth.keys()
    base = next(a for a in idx['baselines'] if a['id'] == 'native_nms0.7_w4')
    saved = read_rows(checked(base['predictions']))
    return dict(stems=list(truth), truth=truth, members=members, banks=banks,
                channels=[a['id'].split('/')[1] for a in yolo],
                yw=[a['f1_weight'] for a in yolo], saved=saved,
                dims=json.loads(Path(idx['h600']['dimensions']['path']).read_bytes()),
                scenes=json.loads(Path(idx['h600']['scene_groups']['path']).read_bytes())['scene_groups'],
                novel=set(json.loads(Path(idx['h600']['scene_slices']['path']).read_bytes())['novel']),
                provenance=verified)


def evaluate(d, name, cfg, bank, ledger):
    start=time.monotonic(); sc=metrics(d['truth'],bank)
    path=OUT/'predictions'/f'{name}.json.gz'; cache(path,bank)
    ledger[name]={'config':cfg,'metrics':sc,'delta_v08_pp':100*(sc['mAP50-95']-ANCHOR),
                  'predictions':str(path),'sha256':sha(path),'exit_code':0,
                  'score_seconds':time.monotonic()-start}
    save(OUT/'ledger.json',ledger)
    print(name, ' '.join(f'{100*sc[k]:.6f}' for k in ['mAP50-95','mAP50','AP75','AP90','AP95']),flush=True)


def inputs(d,s,cfg):
    per=[]; weights=[]; names=[]
    if cfg.get('Y',0):
        for c,w in zip(d['channels'],d['yw']):
            if cfg.get('yolo_channels') and c not in cfg['yolo_channels']: continue
            per.append(d['members'][c][s]);weights.append(w);names.append(c)
        weights=[w*cfg['Y']/sum(weights) for w in weights]
    for n in ['T','D','B','F']:
        if cfg.get(n,0):
            rows=d['banks'][n][s]
            if n in ['B','F'] and cfg.get('rf_nms'): rows=nms(rows,cfg['rf_nms'])
            per.append(rows);weights.append(cfg[n]);names.append(n)
    return per,weights,names


def fused(d,cfg):
    out={}
    for s in d['stems']:
        per,weights,_=inputs(d,s,cfg)
        out[s]=submit(fuse(per,cfg.get('iou',.75),weights),0)
    return out


def ledger_read():
    return json.loads((OUT/'ledger.json').read_bytes())


def winner(ledger):
    return max((n for n in ledger if not ledger[n]['config'].get('GT_oracle')),
               key=lambda n:ledger[n]['metrics']['mAP50-95'])


def diagnose(d):
    from itertools import combinations
    ledger=ledger_read(); best=winner(ledger)
    banks={n:{s:submit(v,0) for s,v in b.items()} for n,b in d['banks'].items()}
    banks.update({n:read_rows(OUT/'predictions'/f'{n}.json.gz') for n in ['V08',best]})
    banks['Y']=read_rows('runs/val/mmd-r13-independent/predictions/F1.json.gz')
    thresholds=np.array([.5,.75,.9,.95]);qualities={};hits={};result={}
    for name,bank in banks.items():
        allq=[];allhit=[];predq=[];scores=[];errors=Counter();bands=defaultdict(list)
        truncation=np.zeros(4,int);duplicates=0
        for s in d['stems']:
            gt=d['truth'][s]; rows=bank[s];mat=same_class_iou(gt,rows)
            q=mat.max(0) if len(rows) else np.zeros(len(gt));allq.extend(q)
            h=np.zeros((len(gt),4),bool)
            for ti,t in enumerate(thresholds):
                used=set()
                for pi in sorted(range(len(rows)),key=lambda j:-rows[j].confidence):
                    possible=[gi for gi in range(len(gt)) if gi not in used and mat[pi,gi]>=t]
                    if possible:
                        gi=max(possible,key=lambda j:mat[pi,j]);used.add(gi);h[gi,ti]=True
            allhit.extend(h)
            for gi,g in enumerate(gt): bands[gt_area_band(g)].append(h[gi])
            pq=mat.max(1) if len(gt) else np.zeros(len(rows));predq.extend(pq);scores.extend(b.confidence for b in rows)
            gc,gx,_=arr(gt);pc,px,ps=arr(rows); anyq=iou_matrix(px,gx)
            used50=set()
            for pi in sorted(range(len(rows)),key=lambda j:-rows[j].confidence):
                if ps[pi]<.1: continue
                good=[j for j in range(len(gt)) if mat[pi,j]>=.5 and j not in used50]
                if good:
                    used50.add(max(good,key=lambda j:mat[pi,j]));errors['TP50']+=1
                elif pq[pi]>=.5:errors['duplicate50']+=1
                elif len(gt) and anyq[pi].max()>=.5: errors['wrong_class50']+=1
                elif pq[pi]>=.1:errors['localization_10_to50']+=1
                else:errors['background_or_severe']+=1
            if name in d['banks']:
                rawq=same_class_iou(gt,d['banks'][name][s]).max(0)
                truncation+=((rawq[:,None]>=thresholds)&(q[:,None]<thresholds)).sum(0)
                cc,xx,_=arr(d['banks'][name][s]);mm=iou_matrix(xx,xx)
                duplicates+=int(((mm>.75)&(cc[:,None]==cc[None,:])&np.triu(np.ones(mm.shape,bool),1)).sum())
        q=np.array(allq);h=np.array(allhit);qualities[name]=q;hits[name]=h
        result[name]={'GT_count':len(q),'oracle_coverage':(q[:,None]>=thresholds).sum(0).tolist(),
            'greedy_TP_coverage':h.sum(0).tolist(),'top100_lost_coverage':truncation.tolist(),
            'same_class_pairs_IoU_gt_.75_raw_or_nms':duplicates,'errors_conf_ge_.1':dict(errors),
            'quality_score_spearman':spearman(scores,predq),
            'normalized_area_greedy_coverage':{k:{'count':len(v),'hits':np.array(v).sum(0).tolist()} for k,v in bands.items()}}
    pairs={}
    for a,b in combinations(banks,2):
        qa=qualities[a];qb=qualities[b];ha=hits[a];hb=hits[b]
        pairs[a+'__'+b]={'A_only_TP':(ha&~hb).sum(0).tolist(),'B_only_TP':(hb&~ha).sum(0).tolist(),
            'both_miss':(~ha&~hb).sum(0).tolist(),
            'error_phi':[float(np.corrcoef(ha[:,j],hb[:,j])[0,1]) for j in range(4)],
            'quality_spearman':spearman(qa,qb),'A_geometry_better_005':int((qa>qb+.05).sum()),
            'B_geometry_better_005':int((qb>qa+.05).sum())}
    rawq=[]
    for s in d['stems']:
        pool=[b for name in ['T','D','B','F'] for b in d['banks'][name][s]]
        pool.extend(b for c in d['channels'] for b in d['members'][c][s])
        rawq.extend(same_class_iou(d['truth'][s],pool).max(0))
    viewq={}
    families=['A','B2','A','B','B','A','R0','R1','R1','R1','R1','B2']
    for c in d['channels']:
        q=[]
        for s in d['stems']:
            rows=submit(d['members'][c][s],0)
            q.extend(same_class_iou(d['truth'][s],rows).max(0) if rows else np.zeros(len(d['truth'][s])))
        viewq[c]=q
    view_pairs={}
    for i,a in enumerate(d['channels']):
        for j,b in enumerate(d['channels']):
            if j<=i:continue
            view_pairs[a+'__'+b]={'same_checkpoint':families[i]==families[j],
                                  'quality_spearman':spearman(viewq[a],viewq[b])}
    save(OUT/'diagnostics.json',{'selected':best,'thresholds':thresholds.tolist(),
        'banks':result,'pairs':pairs,'pooled_candidate_oracle_coverage':(np.array(rawq)[:,None]>=thresholds).sum(0).tolist(),
        'pool_scope':'YOLO historical candidates + RT/DEIM after class NMS .70 + RF Best/Final native raw300; no top100 on pooled coverage',
        'YOLO_view_pairs':view_pairs,'YOLO_view_checkpoint_map':dict(zip(d['channels'],families)),
        'limitations':'Coverage and quality use GT for diagnostics only; oracle coverage is not AP. Error taxonomy uses conf>=.1, scores are not calibrated across models. Normalized area: small<.001, medium<.01.'})
    print('diagnostics complete',best,flush=True)


def geometry(d):
    """Hold package clustering fixed, change geometry or confidence separately."""
    from ensemble_boxes.ensemble_boxes_wbf import prefilter_boxes, find_matching_box_fast, get_weighted_box
    from r9_cpu.wbf_trace import to_box
    ledger=ledger_read()
    anchor=max(['strong_rf_nms','budget_B4_NMS','budget_B2_F2_NMS'],key=lambda n:ledger[n]['metrics']['mAP50-95'])
    cfg=ledger[anchor]['config']
    assert cfg.get('rf_nms')==.7 and (cfg.get('B',0)+cfg.get('F',0))>0
    modes=['trace','geo_RF_pick','geo_RF_half','geo_no_Y', 'geo_medoid',
           'score_unique_model','score_agreement','oracle_geo','oracle_rank']
    save(OUT/'geometry_plan.json',{'anchor':anchor,'config':cfg,'modes':modes,
        'fixed_clustering':True,'no_fitting':True,'oracle_not_deployable':True})
    banks={m:{} for m in modes};census=Counter(); transitions=Counter()
    for s in d['stems']:
        # Geometry source: Best checkpoint when present, otherwise Final.
        per,ww,names=inputs(d,s,cfg);weights=np.array(ww);bid=names.index('B' if cfg.get('B') else 'F')
        boxes,scores,labels=([[f(b) for b in model] for model in per] for f in (
            lambda b:[min(max(x,0.),1.) for x in b.xyxy],lambda b:b.confidence,lambda b:b.category))
        filtered=prefilter_boxes(boxes,scores,labels,weights,.001)
        temp={m:[] for m in modes}
        for label,rows in filtered.items():
            clusters=[];wb=np.empty((0,8))
            for row in rows:
                j,_=find_matching_box_fast(wb,row,.75)
                if j<0:clusters.append([row.copy()]);wb=np.vstack((wb,row.copy()))
                else:clusters[j].append(row);wb[j]=get_weighted_box(clusters[j])
            for j,cluster in enumerate(clusters):
                r=np.array(cluster);g=wb[j,4:];sc=float(wb[j,1]*min(len(weights),len(r))/weights.sum())
                isB=r[:,3]==bid;isY=r[:,3]<len(d['channels'])
                census['clusters']+=1;census['with_RF']+=int(isB.any())
                census['repeated_view']+=int(len(set(r[:,3]))<len(r))
                census['repeated_RF']+=int(isB.sum()>1)
                def quality(x):return max((iou(x,b.xyxy) for b in d['truth'][s] if b.category==label),default=0.)
                bg=r[isB][np.argmax(r[isB,1]),4:] if isB.any() else g
                unique=np.array([rr[np.argmax(rr[:,1])] for mi in sorted(set(r[:,3])) for rr in [r[r[:,3]==mi]]])
                # Weighted medoid preserves an observed box rather than inventing coordinates.
                mm=iou_matrix(unique[:,4:],unique[:,4:]);mw=unique[:,1]
                medoid=unique[np.argmax(mm@mw),4:]
                geos={'trace':g,'geo_RF_pick':bg,'geo_RF_half':.5*g+.5*bg,
                      'geo_no_Y':get_weighted_box(r[~isY])[4:] if (~isY).any() else g,
                      'geo_medoid':medoid,'oracle_geo':max([g,*r[:,4:]],key=quality)}
                for mode,gg in geos.items():temp[mode].append(to_box(label,gg,sc))
                temp['score_unique_model'].append(to_box(label,g,float(unique[:,1].sum()/weights.sum())))
                agreement=float((mm@mw/mw.sum()).min()) if len(unique)>1 else 1.
                temp['score_agreement'].append(to_box(label,g,sc*(.5+.5*agreement)))
                temp['oracle_rank'].append(to_box(label,g,quality(g)))
                if isB.any():
                    qb=quality(bg);qg=quality(g)
                    for t in [.5,.75,.9,.95]:
                        transitions[f'RF_good_fused_lost_{t}']+=int(qb>=t>qg)
                        transitions[f'RF_bad_fused_gained_{t}']+=int(qb<t<=qg)
        for mode in modes:banks[mode][s]=submit(temp[mode],0)
    assert abs(metrics(d['truth'],banks['trace'])['mAP50-95']-ledger[anchor]['metrics']['mAP50-95'])<1e-12
    for mode in modes:
        evaluate(d,mode,{'base':cfg,'fixed_clusters':True,'mode':mode,'GT_oracle':mode.startswith('oracle')},banks[mode],ledger)
    save(OUT/'geometry_diagnostics.json',{'trace_parity':True,'census':dict(census),'transitions':dict(transitions)})
    print('geometry complete',flush=True)


def followup(d):
    ledger=ledger_read(); name=winner(ledger);cfg=ledger[name]['config']
    assert set(cfg).issubset({'Y','T','D','B','F'}),cfg
    cases={}
    for n in cfg:
        cc=cfg.copy();cc.pop(n);cases['ablate_'+n]=cc
    cases['strong_rf_nms']=dict(**cfg,rf_nms=.7)
    if cfg.get('Y'):
        cases['strong_Y3views']=dict(**cfg,yolo_channels=['r0_1024','r1_1280','b2long_1024'])
    save(OUT/'followup_plan.json',{'selected_simple':name,'config':cfg,'cases':cases,
        'criterion':'Best simple screen; leave-one-component-out without reoptimizing remaining ratios; one duplicate and one view correlation probe.'})
    # RF has quantized FP16 confidences: image insertion order changes exact-score ties.
    for n,key in [('RF_Best','B'),('RF_Final','F')]:
        bank={s:submit(v,0) for s,v in d['banks'][key].items()}
        evaluate(d,n+'_original_order',{'single':key,'original_candidate_order':True},bank,ledger)
        aid='RF-native-Best' if key=='B' else 'RF-native-Final'
        idx=json.loads(INDEX.read_bytes());expected=next(a for a in idx['train1400_assets'] if a['id']==aid)['score']['mAP50-95']
        assert abs(ledger[n+'_original_order']['metrics']['mAP50-95']-expected)<1e-12
    for n,c in cases.items():evaluate(d,n,c,fused(d,c),ledger)
    # Non-WBF control: pooled weighted-score class NMS; original coordinates.
    out={}
    for s in d['stems']:
        per,w,_=inputs(d,s,cfg)
        rows=[Box(b.category,b.xywh,b.confidence*ww/max(w)) for bank,ww in zip(per,w) for b in bank]
        out[s]=submit(nms(rows,.7),0)
    evaluate(d,'weighted_pool_NMS',{'base':cfg,'algorithm':'pool weighted scores / max weight; class NMS .7; no averaging'},out,ledger)


def rf_controls(d):
    ledger=ledger_read()
    cases={'budget_B4_NMS':dict(Y=3,T=4,D=4,B=4,rf_nms=.7),
           'budget_B2_F2_NMS':dict(Y=3,T=4,D=4,B=2,F=2,rf_nms=.7)}
    save(OUT/'rf_controls_plan.json',{'cases':cases,'reason':'Same NMS .70 for checkpoint comparison after Final duplicate suppression benefit. No threshold or weight sweep.'})
    for name,cfg in cases.items():evaluate(d,name,cfg,fused(d,cfg),ledger)


def statistics(d):
    from random import Random
    from r9_validate_cpu import weighted_metrics
    ledger=ledger_read();simple=json.loads((OUT/'followup_plan.json').read_bytes())['selected_simple']
    selected=list(dict.fromkeys([simple,winner(ledger),'strong_rf_nms','budget_B4_NMS','budget_B2_F2_NMS','budget_B4','budget_B2_F2']))
    names=['V08',*selected];stems=d['stems'];groups=defaultdict(list)
    for i,s in enumerate(stems):groups[d['scenes'][s]].append(i)
    draws=scene_resamples(list(groups.values()),len(stems),200)
    largest=sorted(groups,key=lambda g:-len(groups[g]))[:8]
    omission=[]
    for g in largest:
        v=np.ones(len(stems),int);v[groups[g]]=0;omission.append(v)
    order=sorted(groups);Random(14).shuffle(order);order.sort(key=lambda g:-len(groups[g]))
    folds=[[] for _ in range(5)];ns=[0]*5
    for g in order:
        k=min(range(5),key=lambda j:ns[j]);folds[k].extend(groups[g]);ns[k]+=len(groups[g])
    tables={};result={};banks={}
    for n in names:
        raw=read_rows(OUT/'predictions'/f'{n}.json.gz');bank={s:raw[s] for s in stems};banks[n]=bank
        rank,counts,sizes=rank_diagnostics(d['truth'],bank,d['dims'])
        table=weighted_metrics(rank,counts,[np.ones(len(stems),int),*draws,*omission]);tables[n]=table
        keys=['mAP50-95','mAP50','AP75','AP90','AP95']
        assert max(abs(table[0,j]-ledger[n]['metrics'][k]) for j,k in enumerate(keys))<1e-12
        result[n]={'size_AP_diagnostic':sizes}
    for n in selected:
        result[n]['comparisons']={}
        for ref in list(dict.fromkeys(['V08',simple,'strong_rf_nms'])):
            delta=100*(tables[n]-tables[ref])
            result[n]['comparisons'][ref]={k:{'delta_pp':delta[0,j],
                'ci95_pp':np.quantile(delta[1:201,j],[.025,.975]).tolist(),
                'positive_fraction':float((delta[1:201,j]>0).mean()),
                'largest8_scene_omission_range_pp':[float(delta[201:,j].min()),float(delta[201:,j].max())]}
                for j,k in enumerate(keys)}
        result[n]['per_class_delta_v08_pp']={c:100*(ledger[n]['metrics']['per_class'][c]['AP50-95']-ledger['V08']['metrics']['per_class'][c]['AP50-95']) for c in CLASSES}
    slices={}
    for label,ss in [('novel',[s for s in stems if s in d['novel']]),('shared',[s for s in stems if s not in d['novel']]),
                     *[(f'fold{i}',[stems[j] for j in ix]) for i,ix in enumerate(folds)]]:
        present=sorted({b.category for s in ss for b in d['truth'][s]})
        scores={n:metrics({s:d['truth'][s] for s in ss},{s:banks[n][s] for s in ss}) for n in names}
        slices[label]={'images':len(ss),'scenes':len({d['scenes'][s] for s in ss}),'present_classes':present,
                      'metrics':scores,'present_class_macro':{n:float(np.mean([sc['per_class'][CLASSES[c]]['AP50-95'] for c in present])) for n,sc in scores.items()}}
    common=set(slices['novel']['present_classes'])&set(slices['shared']['present_classes'])
    for label in ['novel','shared']:
        slices[label]['common_class_macro']={n:float(np.mean([sc['per_class'][CLASSES[c]]['AP50-95'] for c in common])) for n,sc in slices[label]['metrics'].items()}
    save(OUT/'statistics.json',{'simple':simple,'selected':selected,'scene_count':len(groups),'repeats':200,
        'seed':20261124,'results':result,'slices':slices,'common_classes':sorted(common),
        'fold_by_stem':{stems[j]:i for i,ix in enumerate(folds) for j in ix},
        'limitations':'Conditional post-selection intervals; no correction for checkpoint/H600 historical selection or shared training scenes. Fixed rules have no fitting; folds are stability slices, not OOF training evidence.'})
    print('statistics complete',selected,flush=True)


def screen(d):
    OUT.mkdir(exist_ok=False); (OUT/'predictions').mkdir()
    save(OUT/'provenance.json',{'index_sha256':sha(INDEX),'inputs':d['provenance'],
        'scope':'Train1400, H600 not fitted; historical selection and shared scenes remain. No Test1000 access.'})
    cases={
        'V08':dict(Y=7,T=4,D=4),
        'RF_Best':dict(B=1), 'RF_Final':dict(F=1),
        'add_B4':dict(Y=7,T=4,D=4,B=4),
        'budget_B4':dict(Y=3,T=4,D=4,B=4),
        'replace_RT_B4':dict(Y=7,D=4,B=4),
        'replace_D_B4':dict(Y=7,T=4,B=4),
        'replace_Y_B7':dict(T=4,D=4,B=7),
        'hetero_equal':dict(T=4,D=4,B=4),
        'budget_Final4':dict(Y=3,T=4,D=4,F=4),
        'budget_B2_F2':dict(Y=3,T=4,D=4,B=2,F=2),
        'RF_Best_DEIM':dict(B=4,D=4),
        'RF_Best_RT':dict(B=4,T=4),
    }
    save(OUT/'screen_plan.json',cases)
    ledger={}
    evaluate(d,'saved_V08',{'saved_reference':True},d['saved'],ledger)
    assert abs(ledger['saved_V08']['metrics']['mAP50-95']-ANCHOR)<1e-12
    for name,cfg in cases.items():
        bank=({s:submit(d['banks']['B' if name=='RF_Best' else 'F'][s],0) for s in d['stems']}
              if name in ['RF_Best','RF_Final'] else fused(d,cfg))
        evaluate(d,name,cfg,bank,ledger)
        if name=='V08':
            assert abs(ledger[name]['metrics']['mAP50-95']-ANCHOR)<1e-12
            assert all(bank[s]==d['saved'][s] for s in d['stems'])
            save(OUT/'reproduction.json',{'saved_and_raw_fusion_exact_match':True,'mAP50-95':ANCHOR})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['screen','followup','rf_controls','diagnose','geometry','statistics'])
    p.add_argument('--output',type=Path,default=OUT)
    a=p.parse_args();global_out(a.output)
    started=time.time()
    try:
        d=load();globals()[a.phase](d)
    except BaseException as exc:
        if OUT.exists(): save(OUT/f'{a.phase}.execution.json',{'exit_code':1,'error':repr(exc),'seconds':time.time()-started})
        raise
    save(OUT/f'{a.phase}.execution.json',{'exit_code':0,'seconds':time.time()-started,'script_sha256':sha(__file__)})


def global_out(path):
    global OUT
    OUT=path


if __name__=='__main__': main()
