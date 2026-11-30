"""Bounded Mac CPU R20 study. No detector inference, remote access or Test data."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
from collections import defaultdict
from pathlib import Path
import resource
import time
import numpy as np
import r14_astra_research as old
import r15_score as protocol
from postproc_eval import fuse, submit
from e05_competition_eval import Box, CLASSES, valid_box
from r9_cpu.util import arr, iou_matrix, same_class_iou
from bt1ab_candidate_eval import maximum_matched_count

OUT = Path('runs/val/mmd-r20-codex')
JOB = Path('runs/val/mmd-r15-jobs/job-20261129-003315')
KEYS = protocol.KEYS

def save(name, value):
    old.save(OUT / name, value)

def record(name, d, rows, config):
    path = OUT / 'predictions' / (name + '.json.gz')
    assert not path.exists(), path
    assert list(rows) == d['stems']
    assert all(len(rr) <= 100 and all(valid_box(b) for b in rr) for rr in rows.values())
    sc = protocol.score_metrics(old, d['truth'], rows)
    old.cache(path, rows)
    entry = dict(config=config, metrics=sc, prediction_path=str(path), prediction_sha256=old.sha(path), exit_code=0)
    save('scores/'+name+'.json', entry)
    ledger = old.read(OUT/'ledger.json') if (OUT/'ledger.json').exists() else {}
    assert name not in ledger
    ledger[name] = entry
    save('ledger.json', ledger)
    print(name, {k: round(sc[k]*100,6) for k in KEYS}, flush=True)
    return sc

def prediction(name):
    return old.unpack(old.read(OUT/'predictions'/(name+'.json.gz')))

def audit():
    result = {}
    for model in ['rf-large-1400','deimv2-large-1400']:
        root = JOB/model
        idx = old.read(root/'artifact_index.json')
        actual, missing, aliases, mismatch = {}, [], [], []
        for key, expected in idx['files'].items():
            normalized = key.replace('\\','/')
            path = root/normalized
            if normalized in actual:
                aliases.append(key)
                continue
            if not path.exists():
                missing.append(normalized)
                continue
            # Check only the requested research subset; don't reread multi-GB weights.
            if path.suffix in ('.ckpt','.pth','.safetensors') and 'native-post' not in path.name:
                actual[normalized] = {'status':'present_weight_not_required'}
                continue
            digest = old.sha(path)
            ok = digest == expected['sha256'] and path.stat().st_size == expected['bytes']
            actual[normalized] = {'sha256':digest,'bytes':path.stat().st_size,'passed':ok}
            if not ok:
                mismatch.append(normalized)
        required = ['complete.json'] + [f'{w}/{f}' for w in ['final','best'] for f in ['report.json','candidates.json.gz','native-score.json','acceptance.json']] + [f'{w}-score/report.json' for w in ['final','best']]
        for rel in required:
            assert rel in actual and actual[rel].get('passed'), (model,rel)
        # Historical RF stages snapshots/path aliases were already resolved in R18.
        # Record any discrepancy transparently, never alter upstream bytes.
        unexpected = [x for x in mismatch if x != 'evidence/stages.json']
        assert not unexpected, unexpected
        result[model] = dict(index_sha256=old.sha(root/'artifact_index.json'), checked=actual,
                            missing=missing, aliases=aliases, mismatches=mismatch, required_subset_passed=True,
                            scope='local research subset; weights not required; historical stages snapshot excluded from candidate identity')
    save('asset_audit.json', result)
    print('research subset audit passed',flush=True)

def experiments():
    d = old.load()
    baseline = old.fused(d, protocol.V09_CONFIG)
    # The original R14 reference was intentionally removed during storage cleanup.
    # R15 preserved the exactly replayed V09 in its indexed, hash-verified subset.
    refroot = JOB/'deimv2-large-1400'/'final-score'
    refreport = old.read(refroot/'report.json')
    refpath = refroot/'predictions/V09.json.gz'
    assert refreport['v09_reproduction']['passed'] and refreport['v09_reproduction']['prediction_box_parity']
    assert old.sha(refpath) == refreport['results']['V09']['prediction_sha256']
    saved = old.unpack(old.read(refpath))
    sc = record('V09',d,baseline,protocol.V09_CONFIG)
    protocol.check_reproduction(baseline,saved,sc)
    for which in ['final','best']:
        root = JOB/'deimv2-large-1400'
        report = old.read(root/(which+'-score')/'report.json')
        candidate_report = old.read(root/which/'report.json')
        assert protocol.eligibility(candidate_report)['fusion_eligible']
        raw = protocol.read_candidate_rows(root/which/'candidates.json.gz',d['stems'])
        assert old.sha(root/which/'candidates.json.gz') == candidate_report['candidate_sha256']
        for case in ['candidate_raw','candidate_nms70','V09_add_candidate','V09_replace_slot']:
            pp = root/(which+'-score')/'predictions'/(case+'.json.gz')
            assert old.sha(pp) == report['results'][case]['prediction_sha256']
            # Fusion artifacts preserve historical WBF roundoff at image edges;
            # the strict exporter validator is only for raw detector candidates.
            bank = old.unpack(old.read(pp))
            assert list(bank) == d['stems']
            measured = record(which+'_'+case,d,bank,{'source':str(pp),'source_sha256':old.sha(pp),'selection_bias':which=='best'})
            assert max(abs(measured[k]-report['results'][case]['metrics'][k]) for k in KEYS)<1e-12
        if which == 'final':
            new = {s:old.nms(raw[s],.7) for s in d['stems']}
            finalraw = raw
    # Freeze the whole small experiment set before looking at its outcomes.
    plan = {'drop_'+n:{'operation':'drop original family from V09 + Final2','drop':n,'new_weight':2,'iou':.75} for n in ['Y','R','D','F']}
    plan.update({f'geometry_{a}':{'anchor':'V09 class/score/top100','donor':'DEIMv2 Final raw','same_class_gate':.5,'alpha':a} for a in [0.5,1.0]})
    save('experiment_plan.json',plan)
    for drop in ['Y','R','D','F']:
        cfg = {**protocol.V09_CONFIG,drop:0}
        names,weights = old.components(d,cfg)
        rows = {}
        for s in d['stems']:
            members = [old.nms(d['banks'][n][s],.7) if n=='F' else d['banks'][n][s] for n in names]
            rows[s] = submit(fuse([*members,new[s]],.75,[*weights,2]),0)
        record('drop_'+drop,d,rows,plan['drop_'+drop])
    geoms = {a:{} for a in [.5,1.]}
    for s in d['stems']:
        bc,bx,_ = arr(baseline[s]); nc,nx,_ = arr(finalraw[s])
        mat = iou_matrix(bx,nx)*(bc[:,None]==nc[None,:])
        j = mat.argmax(1); q = mat.max(1)
        for a in geoms:
            geoms[a][s] = [Box(b.category,tuple((1-a)*np.asarray(b.xywh)+a*np.asarray(finalraw[s][j[i]].xywh)),b.confidence) if q[i]>=.5 else b for i,b in enumerate(baseline[s])]
    for a,rows in geoms.items():
        record('geometry_'+str(a),d,rows,plan['geometry_'+str(a)])
    save('baseline_reproduction.json',{'box_parity':True,'five_metric_parity':True,'sources':d['sources']})

def diagnose():
    d = old.load()
    ts = [.5,.75,.9,.95]
    pools = {'V09':prediction('V09'),'add_final':prediction('final_V09_add_candidate')}
    for model,which,key in [('deimv2-large-1400','final','v2_final'),('deimv2-large-1400','best','v2_best'),('rf-large-1400','final','rf_large')]:
        pools[key] = protocol.read_candidate_rows(JOB/model/which/'candidates.json.gz',d['stems'])
    pools.update({'rf_medium':d['banks']['F'],'deim_old':old.unpack(old.read(d['sources']['D']['candidate']['path'])),'rt_raw':old.unpack(old.read(d['sources']['R']['candidate']['path']))})
    matches = defaultdict(lambda:np.zeros(4,int)); hits = defaultdict(list); meta=[]
    for s in d['stems']:
        gt = d['truth'][s]
        meta.extend([{'stem':s,'class':b.category} for b in gt])
        oldpool = sum([d['banks'][n][s] for n in d['yolo']],[])+pools['rt_raw'][s]+pools['deim_old'][s]+pools['rf_medium'][s]
        banks = {k:v[s] for k,v in pools.items()}
        banks['old_raw_pool']=oldpool
        banks['old_plus_v2_final']=oldpool+pools['v2_final'][s]
        for name,rows in banks.items():
            mat = same_class_iou(gt,rows)
            hits[name].extend(mat.max(0).tolist() if len(rows) else [0.]*len(gt))
            matches[name] += [maximum_matched_count([list(np.flatnonzero(v>=t)) for v in mat.T]) for t in ts]
    results = {}
    for n,values in hits.items():
        values=np.asarray(values)
        results[n]={'maximum_one_to_one_matches':matches[n], 'gt_coverage_not_one_to_one':[(values>=t).sum() for t in ts],
                    'class_coverage':{c:[int(((values>=t)&np.array([m['class']==i for m in meta])).sum()) for t in ts] for i,c in enumerate(CLASSES)}}
    unique={}
    for a,b in [('v2_final','V09'),('v2_best','V09'),('v2_final','old_raw_pool'),('v2_best','old_raw_pool'),('v2_final','rf_medium'),('v2_final','deim_old')]:
        x,y=np.asarray(hits[a])[:,None]>=ts,np.asarray(hits[b])[:,None]>=ts
        unique[a+'--'+b]={'first_only_coverage':(x&~y).sum(0),'second_only_coverage':(y&~x).sum(0)}
    save('diagnostics.json',{'thresholds':ts,'results':results,'uniqueness':unique,'gt':meta})
    print('coverage diagnostics complete',flush=True)

def statistics():
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    from random import Random
    d=old.load(members=False); stems=d['stems']; scene=old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    blocks=defaultdict(list)
    for i,s in enumerate(stems): blocks[scene[s]].append(i)
    groups=sorted(blocks); identity=np.ones(len(stems),int)
    draws=scene_resamples([blocks[g] for g in groups],len(stems),300)
    order=groups.copy(); Random(20).shuffle(order); order.sort(key=lambda g:-len(blocks[g]))
    folds=[[] for _ in range(5)]
    for g in order: folds[min(range(5),key=lambda f:len(folds[f]))].extend(blocks[g])
    rare=defaultdict(set)
    for s in stems:
        for b in d['truth'][s]: rare[CLASSES[b.category]].add(scene[s])
    rare_classes=[c for c in CLASSES if len(rare[c])<20]
    omission_groups=sorted(set(sorted(groups,key=lambda g:-len(blocks[g]))[:8]) | set.union(*(rare[c] for c in rare_classes)))
    omissions=[]
    for g in omission_groups:
        w=identity.copy();w[blocks[g]]=0;omissions.append(w)
    ledger=old.read(OUT/'ledger.json')
    # Main endpoint is the pre-existing Final add control, not the maximum of new cases.
    names=['V09','final_V09_add_candidate','final_V09_replace_slot','best_V09_add_candidate']
    new_best=max((n for n in ledger if n.startswith(('drop_','geometry_'))),key=lambda n:ledger[n]['metrics']['mAP50-95'])
    if ledger[new_best]['metrics']['mAP50-95']>ledger['final_V09_add_candidate']['metrics']['mAP50-95']:
        names.append(new_best)
    save('statistics_plan.json',{'names':names,'new_best_if_better':new_best,'primary':'final_V09_add_candidate','repeats':300,'rare_classes':rare_classes,'omitted_scenes':omission_groups})
    tables={}; details={}; absent={}
    novel=set(old.read(d['index']['h600']['scene_slices']['path'])['novel'])
    for n in names:
        bank=prediction(n)
        rank,counts,sizes=rank_diagnostics(d['truth'],bank,d['dims'])
        table=weighted_metrics(rank,counts,[identity,*draws,*omissions]);tables[n]=table
        assert max(abs(table[0,i]-ledger[n]['metrics'][k]) for i,k in enumerate(KEYS))<1e-12
        absent={c:int(sum((counts@w)[i]==0 for w in draws)) for i,c in enumerate(CLASSES)}
        slices={f'fold{f}':[stems[i] for i in ids] for f,ids in enumerate(folds)}
        slices.update(novel=[s for s in stems if s in novel],shared=[s for s in stems if s not in novel])
        details[n]={'sizes':sizes,'slices':{label:protocol.score_metrics(old,{s:d['truth'][s] for s in ss},{s:bank[s] for s in ss}) for label,ss in slices.items()}}
        print('statistics',n,flush=True)
    pairs={}
    for n in names[1:]:
        delta=100*(tables[n]-tables['V09'])
        pairs[n]={'vs':'V09','metrics':{k:{'point_pp':delta[0,i],'ci95_pp':np.quantile(delta[1:301,i],[.025,.975]),'positive_fraction':float((delta[1:301,i]>0).mean())} for i,k in enumerate(KEYS)},
                  'scene_omission_delta_pp':{g:dict(zip(KEYS,delta[301+j])) for j,g in enumerate(omission_groups)}}
    for label,a,b in [('best_minus_final','best_V09_add_candidate','final_V09_add_candidate'),('add_minus_replace','final_V09_add_candidate','final_V09_replace_slot')]:
        delta=100*(tables[a]-tables[b])
        pairs[label]={'metrics':{k:{'point_pp':delta[0,i],'ci95_pp':np.quantile(delta[1:301,i],[.025,.975])} for i,k in enumerate(KEYS)}}
    summary={c:{'gt':sum(b.category==i for rr in d['truth'].values() for b in rr),'images':sum(any(b.category==i for b in rr) for rr in d['truth'].values()),'scenes':len(rare[c])} for i,c in enumerate(CLASSES)}
    # Category omission is a sensitivity diagnostic, never a changed primary metric.
    without={n:{c:float(np.mean([ledger[n]['metrics']['per_class'][cc]['AP50-95'] for cc in CLASSES if cc!=c])) for c in rare_classes} for n in names}
    save('statistics.json',{'scene_groups':len(groups),'repeats':300,'seed':20261124,'fold_seed':20,'fold_by_stem':{stems[i]:f for f,ids in enumerate(folds) for i in ids},'pairs':pairs,'details':details,'class_support':summary,'rare_classes':rare_classes,'without_one_rare_class':without,'absent_class_draws':absent,'limitations':'Conditional on historical H600 selection; fixed-method folds are not OOF; no training seed variance or blind generalization guarantee.'})

def verify():
    ledger=old.read(OUT/'ledger.json'); results={}
    for n,v in ledger.items():
        path=Path(v['prediction_path']); assert old.sha(path)==v['prediction_sha256']
        rows=old.unpack(old.read(path))
        assert len(rows)==600 and all(len(rr)<=100 and all(valid_box(b) for b in rr) for rr in rows.values())
        results[n]={'sha256':old.sha(path),'images':len(rows),'rows':sum(map(len,rows.values())),'passed':True}
    assert ledger['drop_D']['metrics']==ledger['final_V09_replace_slot']['metrics']
    folds=old.read(OUT/'statistics.json')['fold_by_stem']
    d=old.load(members=False); scene=old.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    memberships=defaultdict(set)
    for s,f in folds.items(): memberships[scene[s]].add(f)
    assert all(len(fs)==1 for fs in memberships.values())
    save('verification.json',{'predictions':results,'scene_fold_disjoint':True,'drop_D_matches_fixed_replacement':True,'passed':True,'source_sha256':old.sha(__file__)})
    print('all prediction hashes, geometry/cardinality, replacement and scene folds passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','experiments','diagnose','statistics','verify']);a=p.parse_args()
    start=time.monotonic()
    globals()[a.phase]()
    save('execution/'+a.phase+'.json',{'exit_code':0,'wall_seconds':time.monotonic()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'threads':1,'device':'cpu','source_sha256':old.sha(__file__)})
