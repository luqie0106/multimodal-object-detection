"""Bounded CPU-only DEIM H600 study; no model inference or Test1000 access.

Run with the existing fusion environment; use a new --output for each replay.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np

from e05_competition_eval import Box, CLASSES, iou, score_competition
from postproc_eval import fuse, submit
from r9_cpu.base import load as load_history, read_rows, sha
from r9_cpu.d2_rt_duplicates_lib import nms
from r9_cpu.util import arr, iou_matrix, same_class_iou, gt_area_band, spearman

JOB = Path('runs/val/mmd-r12-jobs/job-20261127-221714')
OUT = Path('runs/val/mmd-r13-independent')


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda v: v.item() if isinstance(v, np.generic) else list(v))+'\n')


def cache(path, bank):
    raw = {s:[[int(b.category),*map(float,b.xywh),float(b.confidence)] for b in rows] for s,rows in bank.items()}
    path.write_bytes(gzip.compress(json.dumps(raw,allow_nan=False).encode(),mtime=0))


def load():
    d = load_history()
    d['rt'] = {s:nms(rows,.70) for s,rows in d['rt'].items()}
    d['provenance'] = {}
    for name,folder in [('plain',JOB/'deim-candidates'),('native',JOB/'deim-candidates/native')]:
        report = json.loads((folder/'report.json').read_bytes())
        path = folder/'candidates.json.gz'
        assert sha(path)==report['candidate_sha256']
        assert report['image_stems']==d['stems'] and report['training_images']==1400
        d[name] = read_rows(path)
        d['provenance'][name] = {'path':str(path),'sha256':sha(path),'report':report}
    return d


def metrics(truth, rows):
    sc=score_competition(truth,rows)
    return {**sc,'AP90':sc['by_iou']['0.90'],'AP95':sc['by_iou']['0.95']}


def fused(d, source=None, dw=0, rw=4, budget=False, channels=None, single=False, nt=None):
    ch=list(d['channels']) if channels is None else channels
    weights=[d['weights'][list(d['channels']).index(c)] for c in ch]
    if budget:
        weights=[w*(11-dw)/sum(weights) for w in weights]
    bank=d[source] if source else None
    if nt is not None: bank={s:nms(rows,nt) for s,rows in bank.items()}
    out={}
    for s in d['stems']:
        per=[d['members'][c][s] for c in ch]; ws=weights.copy()
        if rw: per.append(d['rt'][s]); ws.append(rw)
        if dw: per.append(bank[s]); ws.append(dw)
        out[s]=submit(per[-1] if single else fuse(per,.75,ws),0)
    return out


def evaluate(d, name, config, rows, result):
    t=time.monotonic(); sc=metrics(d['truth'],rows)
    path=OUT/'predictions'/f'{name}.json.gz'; cache(path,rows)
    result[name]={'config':config,'metrics':sc,'prediction_path':str(path),
                  'prediction_sha256':sha(path),'exit_code':0,'score_seconds':time.monotonic()-t,
                  'delta_pp':100*(sc['mAP50-95']-.5298393701059879)}
    save(OUT/'ledger.json',result)
    print(name,*(f'{sc[k]*100:.6f}' for k in ['mAP50-95','mAP50','AP75','AP90','AP95']),flush=True)


def reproduce(d):
    result={}
    for name,cfg in [('F1',dict(rw=0)),('F1_RT4',{}),
                     ('plain_single',dict(source='plain',dw=1,rw=0,channels=[],single=True)),
                     ('native_single',dict(source='native',dw=1,rw=0,channels=[],single=True))]:
        evaluate(d,name,cfg,fused(d,**cfg),result)
    assert abs(result['F1']['metrics']['mAP50-95']-.4984485990872848)<1e-10
    assert abs(result['F1_RT4']['metrics']['mAP50-95']-.5298393701059879)<1e-10
    for source in ['plain','native']:
        original=json.loads((JOB/('deim-score' if source=='plain' else 'deim-native-score')/'comparison.json').read_bytes())
        assert abs(result[source+'_single']['metrics']['mAP50-95']-original['metrics']['candidate-single']['mAP50-95'])<1e-10
        for suffix,cfg,key in [('add',dict(rw=0),'F1+candidate-w1'),
                               ('budget',dict(budget=True),'F1+RT4+candidate-budget11')]:
            name=source+'_'+suffix; config=dict(source=source,dw=1,**cfg)
            evaluate(d,name,config,fused(d,**config),result)
            assert abs(result[name]['metrics']['mAP50-95']-original['metrics'][key]['mAP50-95'])<1e-10
        # Controlled original r0 slot replacement.
        ch=list(d['channels']);w=d['weights'];out={}
        for s in d['stems']:
            out[s]=submit(fuse([d[source][s] if c=='r0_1024' else d['members'][c][s] for c in ch],.75,w),0)
        name=source+'_replace_r0'
        evaluate(d,name,{'source':source,'replace':'r0_1024'},out,result)
        assert abs(result[name]['metrics']['mAP50-95']-original['metrics']['F1-replace-r0-with-candidate']['mAP50-95'])<1e-10
    save(OUT/'reproduction.json',{'passed':True,'provenance':d['provenance'],'cases':list(result)})


def screen(d):
    result=json.loads((OUT/'ledger.json').read_bytes())
    cases={}
    # Fixed finite contrasts: no Cartesian grid and no adaptive threshold search.
    for source in ['plain','native']:
        for dw in [.5,2,4,8]:
            cases[f'{source}_budget_w{dw}']=dict(source=source,dw=dw,budget=True)
        cases[source+'_add_w4']=dict(source=source,dw=4)
        cases[source+'_replace_RT']=dict(source=source,dw=4,rw=0)
    for nt in [.5,.7,.9]:
        for dw in [1,4]:
            cases[f'native_nms{nt}_w{dw}']=dict(source='native',nt=nt,dw=dw,budget=True)
    cases['plain_nms.7_w4']=dict(source='plain',nt=.7,dw=4,budget=True)
    for dw,rw in [(1,1),(2,1),(1,2)]:
        cases[f'dual_D{dw}_RT{rw}']=dict(source='native',nt=.7,dw=dw,rw=rw,channels=[])
    ch=[c for c in d['channels'] if not c.startswith('a')]
    cases['no_RGBDT_D4_RT4']=dict(source='native',nt=.7,dw=4,budget=True,channels=ch)
    ch=['r0_1024','r1_1280','b2long_1024']
    cases['YOLO3_D4_RT4']=dict(source='native',nt=.7,dw=4,budget=True,channels=ch)
    save(OUT/'screen_plan.json',cases)
    for name,cfg in cases.items(): evaluate(d,name,cfg,fused(d,**cfg),result)


def diagnose(d):
    ledger=json.loads((OUT/'ledger.json').read_bytes())
    best=max((n for n in ledger if not ledger[n]['config'].get('GT_oracle')),
             key=lambda n:ledger[n]['metrics']['mAP50-95'])
    banks={k:read_rows(OUT/'predictions'/f'{k}.json.gz') for k in ['F1','F1_RT4','plain_single','native_single',best]}
    banks.update(RT={s:submit(v,0) for s,v in d['rt'].items()},R1={s:submit(v,0) for s,v in d['members']['r1_1280'].items()})
    result={'best_screen':best,'scope':'Score-ordered same-class one-to-one GT matching; raw top100 loss is best-candidate oracle coverage, not AP or a deployable selector','banks':{}}
    all_hits={}
    for name,bank in banks.items():
        hits=[];qualities=[];scores=[];best_qualities=[];sizes=defaultdict(lambda:np.zeros((4,3),int))
        errors=Counter(); worst=[]
        for s in d['stems']:
            gt=d['truth'][s]; boxes=bank[s]; mat=same_class_iou(gt,boxes)
            bestq=mat.max(0) if len(boxes) else np.zeros(len(gt)); best_qualities.extend(bestq.tolist())
            h=np.zeros((len(gt),4),bool)
            for ti,t in enumerate([.5,.75,.9,.95]):
                used=set()
                for pi in sorted(range(len(boxes)),key=lambda pi:-boxes[pi].confidence):
                    choices=[gi for gi in range(len(gt)) if gi not in used and mat[pi,gi]>=t]
                    if choices:
                        gi=max(choices,key=lambda gi:mat[pi,gi]);used.add(gi);h[gi,ti]=True
            hits.extend(h.tolist())
            for j,g in enumerate(gt):
                sizes[gt_area_band(g)][:,0]+=h[j];sizes[gt_area_band(g)][:,1]+=1
            q=mat.max(1) if len(gt) else np.zeros(len(boxes));qualities.extend(q.tolist());scores.extend(b.confidence for b in boxes)
            _,gx,_=arr(gt);_,px,conf=arr(boxes); anymat=iou_matrix(px,gx)
            for j,b in enumerate(boxes):
                if b.confidence<.1:continue
                if q[j]>=.5:errors['same_class_iou50']+=1
                elif len(gt) and anymat[j].max()>=.5:errors['class_error_iou50']+=1
                elif q[j]>=.1:errors['localization_iou10_to50']+=1
                else:errors['background_or_severe_error']+=1
            worst.append((float((bestq<.5).sum()),s))
        hit=np.array(hits);all_hits[name]=hit
        bins=[];scores=np.array(scores);qualities=np.array(qualities)
        for lo,hi in [(0,.01),(.01,.1),(.1,.3),(.3,.6),(.6,1.01)]:
            ix=(scores>=lo)&(scores<hi);bins.append({'score_range':[lo,hi],'count':int(ix.sum()),'mean_best_same_class_IoU':float(qualities[ix].mean()) if ix.any() else None,'iou90_fraction':float((qualities[ix]>=.9).mean()) if ix.any() else None})
        result['banks'][name]={'metrics':metrics(d['truth'],bank),'GT_count':len(hit),'coverage':hit.sum(0).tolist(),'size_coverage':{k:v[:,:2].tolist() for k,v in sizes.items()},'confidence_quality_spearman':spearman(scores,qualities),'score_bins':bins,'errors_score_ge_.1':dict(errors),'hard_images':sorted(worst,reverse=True)[:20]}
    result['complements']={}
    for ref in ['F1_RT4','RT','R1']:
        a=all_hits[ref];b=all_hits['native_single']
        result['complements'][ref]={'native_unique':(b&~a).sum(0).tolist(),'reference_unique':(a&~b).sum(0).tolist(),'common_miss':(~a&~b).sum(0).tolist(),'error_phi':[float(np.corrcoef(a[:,i],b[:,i])[0,1]) for i in range(4)]}
    # Raw candidate duplicate census and top100 truncation coverage.
    result['raw']={}
    for name in ['plain','native']:
        counts=[];confs=[];dups=cross=0;lost=np.zeros(4,int)
        for s,rows in d[name].items():
            counts.append(len(rows));confs.extend(b.confidence for b in rows)
            c,x,sc=arr(rows);m=iou_matrix(x,x);upper=np.triu(np.ones(m.shape,bool),1)
            dups+=int(((m>.75)&(c[:,None]==c[None,:])&upper).sum())
            cross+=int(((m>.99)&(c[:,None]!=c[None,:])&upper).sum())
            for j,t in enumerate([.5,.75,.9,.95]):
                raw=same_class_iou(d['truth'][s],rows).max(0)
                top=same_class_iou(d['truth'][s],submit(rows,0)).max(0)
                lost[j]+=int(((raw>=t)&(top<t)).sum())
        result['raw'][name]={'total':sum(counts),'per_image_quantiles':np.quantile(counts,[0,.5,.95,1]).tolist(),'score_quantiles':np.quantile(confs,[0,.25,.5,.75,.95,1]).tolist(),'same_class_pairs_IoU_gt_.75':dups,'cross_class_pairs_IoU_gt_.99':cross,'GT_coverage_lost_top100':lost.tolist()}
    save(OUT/'diagnostics.json',result)
    print('diagnostics complete',best,flush=True)


def geometry(d):
    """Exact package clustering; vary only geometry or scoring after clusters exist."""
    from ensemble_boxes.ensemble_boxes_wbf import prefilter_boxes, find_matching_box_fast, get_weighted_box
    from r9_cpu.wbf_trace import to_box
    ledger=json.loads((OUT/'ledger.json').read_bytes())
    # Use a fixed mechanism probe, independent of the best screen result.
    cfg=dict(source='native',nt=.7,dw=4,budget=True)
    weights=np.array([w*7/11 for w in d['weights']]+[4,4])
    did=len(weights)-1;rid=did-1
    names=['trace_control','geo_no_DEIM','geo_DEIM_pick','geo_RT_pick','geo_family_equal',
           'score_unique_model','oracle_geo','oracle_rank']
    banks={n:{} for n in names}; census=Counter(); transitions=Counter()
    for s in d['stems']:
        per=[d['members'][c][s] for c in d['channels']]+[d['rt'][s],nms(d['native'][s],.7)]
        boxes,scores,labels=([[f(b) for b in model] for model in per] for f in (
            lambda b:[min(max(x,0.),1.) for x in b.xyxy],lambda b:b.confidence,lambda b:b.category))
        filtered=prefilter_boxes(boxes,scores,labels,weights,.001)
        temp={n:[] for n in names}
        for label,rows in filtered.items():
            clusters=[];wb=np.empty((0,8))
            for row in rows:
                ix,_=find_matching_box_fast(wb,row,.75)
                if ix<0: clusters.append([row.copy()]);wb=np.vstack((wb,row.copy()))
                else:clusters[ix].append(row);wb[ix]=get_weighted_box(clusters[ix])
            for j,cluster in enumerate(clusters):
                r=np.array(cluster);isD=r[:,3]==did;isR=r[:,3]==rid
                census['clusters']+=1;census['with_DEIM']+=int(isD.any())
                census['DEIM_repeated']+=int(isD.sum()>1)
                census['any_repeated_model']+=int(len(set(r[:,3]))<len(r))
                # Exact package confidence rescaling, including its float32 accumulation.
                sc=float(wb[j,1]*min(len(weights),len(r))/weights.sum());g=wb[j,4:]
                geos={'trace_control':g,'geo_no_DEIM':get_weighted_box(r[~isD])[4:] if (~isD).any() else g,
                      'geo_DEIM_pick':r[isD][np.argmax(r[isD,1]),4:] if isD.any() else g,
                      'geo_RT_pick':r[isR][np.argmax(r[isR,1]),4:] if isR.any() else g}
                fam=[]
                # Each independently trained YOLO checkpoint is a family; views share one vote.
                famids=['A','B2','A','B','B','A','R0','R1','R1','R1','R1','B2','RT','D']
                for famid in sorted(set(famids[int(v)] for v in r[:,3])):
                    rr=r[[famids[int(v)]==famid for v in r[:,3]]]
                    rawscore=rr[:,1]/rr[:,2]
                    fam.append(np.average(rr[:,4:],axis=0,weights=rawscore))
                geos['geo_family_equal']=np.mean(fam,axis=0)
                targets=[b.xyxy for b in d['truth'][s] if b.category==label]
                def quality(coords):return max((iou(coords,t) for t in targets),default=0.)
                candidates=[g,*r[:,4:]]
                oracle=max(candidates,key=quality);geos['oracle_geo']=oracle
                if isD.any():
                    bestD=max((quality(x) for x in r[isD,4:]),default=0)
                    for t in [.5,.75,.9,.95]:
                        transitions[f'D_at_{t}']+=int(bestD>=t)
                        transitions[f'D_good_fused_lost_{t}']+=int(bestD>=t>quality(g))
                        transitions[f'D_bad_fused_gained_{t}']+=int(bestD<t<=quality(g))
                for name,gg in geos.items():temp[name].append(to_box(label,gg,sc))
                unique=[]
                for model in set(r[:,3]):
                    rr=r[r[:,3]==model];unique.append(rr[np.argmax(rr[:,1])])
                rr=np.array(unique)
                usc=float(rr[:,1].sum()/weights.sum())
                temp['score_unique_model'].append(to_box(label,g,usc))
                temp['oracle_rank'].append(to_box(label,g,quality(g)))
        for name in names:banks[name][s]=submit(temp[name],0)
    expected=ledger['native_nms0.7_w4']['metrics']['mAP50-95']
    actual=metrics(d['truth'],banks['trace_control'])['mAP50-95']
    assert abs(actual-expected)<1e-12,(actual,expected)
    for name in names:
        evaluate(d,name,{'probe':cfg,'mode':name,'GT_oracle':name.startswith('oracle'),'fixed_cluster_membership':True},banks[name],ledger)
    save(OUT/'geometry_diagnostics.json',{'census':dict(census),'transitions':dict(transitions),
        'trace_parity':{'actual':actual,'expected':expected,'passed':True},'thresholds':[.5,.75,.9,.95]})


def statistics(d):
    from r4b_evaluate import rank_diagnostics, scene_resamples
    from r9_validate_cpu import weighted_metrics
    ledger=json.loads((OUT/'ledger.json').read_bytes())
    # Freeze the simple all-view deployment candidate and the small score-only
    # improvement. Do not promote a .005pp view-deletion winner to production.
    selected=['native_nms0.7_w4','score_unique_model']
    stems=d['stems'];scene=json.loads(Path('runs/val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
    groups=defaultdict(list)
    for i,s in enumerate(stems):groups[scene[s]].append(i)
    samples=scene_resamples(list(groups.values()),len(stems),200)
    largest=sorted(groups,key=lambda g:-len(groups[g]))[:8]
    omissions=[]
    for g in largest:
        v=np.ones(len(stems),int);v[groups[g]]=0;omissions.append(v)
    identity=np.ones(len(stems),int);tables={};out={}
    keys=['mAP50-95','mAP50','AP75','AP90','AP95']
    for name in ['F1_RT4',*selected]:
        rows=read_rows(OUT/'predictions'/f'{name}.json.gz');rows={s:rows[s] for s in stems}
        rank,counts,sizes=rank_diagnostics(d['truth'],rows,d['dims'])
        table=weighted_metrics(rank,counts,[identity,*samples,*omissions]);tables[name]=table
        assert max(abs(table[0,i]-ledger[name]['metrics'][k]) for i,k in enumerate(keys))<1e-12
        out[name]={'size_diagnostic_AP':sizes}
    novel=set(json.loads(Path('runs/val/mmd-r4-claude-diagnostics/scene_lists.json').read_bytes())['novel'])
    for name in selected:
        delta=100*(tables[name]-tables['F1_RT4'])
        out[name]['paired_scene_bootstrap']={k:{'point_delta_pp':delta[0,i],'ci95_pp':np.quantile(delta[1:201,i],[.025,.975]).tolist(),'positive_fraction':float((delta[1:201,i]>0).mean())} for i,k in enumerate(keys)}
        out[name]['largest_scene_omissions']={str(g):dict(zip(keys,delta[201+j].tolist())) for j,g in enumerate(largest)}
        out[name]['per_class_delta_pp']={c:100*(ledger[name]['metrics']['per_class'][c]['AP50-95']-ledger['F1_RT4']['metrics']['per_class'][c]['AP50-95']) for c in CLASSES}
        slices={}
        for label,ss in [('novel',[s for s in stems if s in novel]),('shared',[s for s in stems if s not in novel])]:
            slices[label]={'images':len(ss),'scores':{}}
            for n in ['F1_RT4',name]:
                bank=read_rows(OUT/'predictions'/f'{n}.json.gz')
                slices[label]['scores'][n]=metrics({s:d['truth'][s] for s in ss},{s:bank[s] for s in ss})
        out[name]['scene_slices']=slices
    save(OUT/'statistics.json',{'selected':selected,'scene_groups':len(groups),'repeats':200,'seed':20261124,'results':out,
        'limitations':'Post-selection conditional intervals; no multiple-search or training-seed correction. Historical H600 reused for selection; scene splits not independent new validation. No fitting.'})
    print('statistics complete',selected,flush=True)


def late(d):
    """Four finite non-WBF/relative-budget probes, specified before their scores."""
    ledger=json.loads((OUT/'ledger.json').read_bytes())
    dedup={}
    for s,rows in d['native'].items():
        by_geometry={}
        for b in sorted(rows,key=lambda b:-b.confidence):by_geometry.setdefault(b.xywh,b)
        dedup[s]=nms(list(by_geometry.values()),.7)
    d['native_query_unique']=dedup
    cfg=dict(source='native_query_unique',dw=4,budget=True)
    evaluate(d,'native_query_unique_D4',{'source':'native','query_class_policy':'keep maximum score per exact xywh','nms':.7,'dw':4,'rw':4,'YOLO_budget':7},fused(d,**cfg),ledger)
    for dw,rw in [(2,6),(6,2)]:
        cfg=dict(source='plain',dw=dw,rw=rw)
        # Hold YOLO at 7 and heterogenous total at 8; only D:RT changes.
        out={s:submit(fuse([*[d['members'][c][s] for c in d['channels']],d['rt'][s],d['plain'][s]],
                           .75,[*[w*7/11 for w in d['weights']],rw,dw]),0) for s in d['stems']}
        evaluate(d,f'relative_D{dw}_RT{rw}',{**cfg,'YOLO_budget':7,'heterogeneous_budget':8},out,ledger)
    anchor=read_rows(OUT/'predictions/F1_RT4.json.gz')
    banks={n:{} for n in ['late_anchor_geometry','late_half_geometry','late_DEIM_geometry']}
    for s in d['stems']:
        aa=anchor[s];dd=nms(d['native'][s],.7)
        ac,ax,asc=arr(aa);dc,dx,dsc=arr(dd)
        ov=iou_matrix(ax,dx)*(ac[:,None]==dc[None,:]);used=set();matches={}
        # One-to-one matching in anchor confidence order, no GT consulted.
        for j in range(len(aa)):
            candidates=[k for k in range(len(dd)) if k not in used and ov[j,k]>=.75]
            if candidates:
                k=max(candidates,key=lambda k:ov[j,k]);used.add(k);matches[j]=k
        for name,beta in [('late_anchor_geometry',0),('late_half_geometry',.5),('late_DEIM_geometry',1)]:
            out=[]
            for j,b in enumerate(aa):
                if j in matches:
                    q=dd[matches[j]]
                    xy=tuple((1-beta)*x+beta*y for x,y in zip(b.xywh,q.xywh))
                    # Confidence roles separate from geometry: preserve anchor rank.
                    out.append(Box(b.category,xy,b.confidence))
                else:out.append(b)
            # Residual detections receive one of four heterogeneous votes.
            out.extend(Box(b.category,b.xywh,b.confidence/4) for k,b in enumerate(dd) if k not in used)
            banks[name][s]=submit(out,0)
    for name,bank in banks.items():
        evaluate(d,name,{'algorithm':'anchor-preserving one-to-one residual fusion','DEIM':'native NMS .7',
            'match_iou':.75,'geometry_beta':{'late_anchor_geometry':0,'late_half_geometry':.5,'late_DEIM_geometry':1}[name],
            'matched_score':'unchanged F1+RT4','unmatched_DEIM_score_factor':.25},bank,ledger)


def main():
    global OUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['reproduce','screen','diagnose','geometry','late','statistics'])
    p.add_argument('--output',type=Path,default=OUT);a=p.parse_args()
    OUT=a.output
    if a.phase=='reproduce':
        OUT.mkdir();(OUT/'predictions').mkdir()
    else: assert (OUT/'reproduction.json').exists()
    d=load();globals()[a.phase](d)


if __name__=='__main__':main()
