"""R31 Route2 CPU study. Run from repository root; no torch or detector inference."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, hashlib, json, pickle, subprocess, time, resource
from collections import defaultdict
import numpy as np
import r14_astra_research as R
import r15_score as P
from e05_competition_eval import Box, CLASSES
from postproc_eval import fuse, submit
from r9_cpu.util import arr, iou_matrix, same_class_iou
from r29_astra_core import best_quality

OUT = Path('runs/research/mmd-r31-codex')
IMP = Path('runs/research/route2-import')
SOURCES = {
 'R6': ('round6','route2-dfine-rgbir-s0-bestAP'),
 'R6last': ('round6','route2-dfine-rgbir-s0-last'),
 'R6rgb': ('round6','route2-dfine-l8_s0-bestAP'),
 **{f'R7{t}{v}': ('round7', f'route2-deimv2l-rgbir-1024-{t}'+(f'-{v}' if v else ''))
    for t in ('best','final') for v in ('','zero','prev')},
}
KEYS=R.KEYS

def save(n,v): R.save(OUT/n,v)
def pred(n): return R.unpack(R.read(OUT/'predictions'/f'{n}.json.gz'))
def cached():
    with (OUT/'banks.pkl').open('rb') as f: return pickle.load(f)
def record(name,full,cfg,gt):
    start=time.monotonic()
    rows={s:submit(v,0) for s,v in full.items()}
    score=R.metrics(gt,rows)
    R.cache(OUT/'banks'/f'{name}.json.gz',full)
    R.cache(OUT/'predictions'/f'{name}.json.gz',rows)
    ledger=R.read(OUT/'ledger.json') if (OUT/'ledger.json').exists() else {}
    assert name not in ledger, name
    ledger[name]=dict(config=cfg,metrics=score,exit_code=0,score_seconds=time.monotonic()-start,
      prediction_path=str(OUT/'predictions'/f'{name}.json.gz'),prediction_sha256=R.sha(OUT/'predictions'/f'{name}.json.gz'),
      bank_path=str(OUT/'banks'/f'{name}.json.gz'),bank_sha256=R.sha(OUT/'banks'/f'{name}.json.gz'),
      rows=sum(map(len,rows.values())),bank_rows=sum(map(len,full.values())))
    save('ledger.json',ledger); save(f'scores/{name}.json',ledger[name])
    print(name,' '.join(f'{k}={score[k]*100:.6f}' for k in KEYS),flush=True)
    return rows,score

def prepare():
    assert not (OUT/'admission.json').exists()
    d=R.load(); stems=d['stems']; gt=d['truth']; audit=[]
    declared={p:h for h,p in (line.split() for line in (IMP/'SHA256SUMS.txt').read_text().splitlines())}
    # Every supplied file gets one checksum/sidecar/format check; only selected banks stay in RAM.
    banks={}; rawq={}; th=np.array([.5,.75,.9,.95])
    lookup={f'{rd}/{nm}.json.gz': k for k,(rd,nm) in SOURCES.items()}
    for rd in ('round6','round7'):
      sidepath=f'docs/route2_evidence/{rd}/'+('B_candidate_sidecars.txt' if rd=='round6' else 'candidate_sidecars.txt')
      authoritative=subprocess.check_output(['git','show','origin/route2-teammate:'+sidepath],text=True)
      save(f'sources/{rd}_sidecar_git_sha.json',{'git_blob_sha256':hashlib.sha256(authoritative.encode()).hexdigest(),'source':sidepath,'commit':'52ce139d5852688437e17dd70fd576b82cb4567f'})
      for p in sorted((IMP/rd).glob('*.json.gz')):
        actual=R.sha(p); assert actual==declared[str(p)],str(p)
        meta=R.read(p.with_suffix('')); assert actual==meta['candidate_sha256']
        b=P.read_candidate_rows(p,stems)
        assert meta['holdout_sha256']==d['index']['h600']['manifest']['sha256']
        # RGB controls have older sidecars; training identity comes from the Round6 report.
        if rd=='round7':
          assert actual in authoritative and meta['checkpoint_sha256'] in authoritative
          assert meta['train_holdout_disjoint']==dict(train_images=1400,holdout_images=600,overlap=0)
        audit.append(dict(path=str(p),sha256=actual,sidecar_sha256=R.sha(p.with_suffix('')),metadata=meta,
          images=len(b),rows=sum(map(len,b.values())),max_rows=max(map(len,b.values())),
          identity='RGB control; sidecar model string stale (says S), Round6 report/config identifies L' if 'l8_s0' in p.name else 'RGB+IR '+str(meta.get('ir_override','none'))))
        key=lookup.get(f'{rd}/{p.name}')
        if key:
          rawq[key]=np.concatenate([best_quality(b[s],gt[s])[0] for s in stems])
          banks[key]={s:R.nms(b[s],.7) for s in stems}
    parpath=Path(R.read('mmd_r20_v10.json')['reference_report']).parent/'candidates.json.gz'
    assert R.sha(parpath)==R.read('mmd_r20_v10.json')['deimv2']['candidate_sha256']
    w=P.read_candidate_rows(parpath,stems); rawq['W']=np.concatenate([best_quality(w[s],gt[s])[0] for s in stems])
    d['banks']['W']={s:R.nms(w[s],.7) for s in stems}
    names,weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; weights+=[4]
    d['banks']['F']={s:R.nms(d['banks']['F'][s],.7) for s in stems}
    # Recover true pre-NMS RGB/heterogeneous pool where R.load normalizes D and R.
    union=np.zeros(4028); pool=[]
    for asset in d['sources'].values():
      rec=asset['candidate']; pool.append(dict(id=asset['id'],**rec,json_selector=asset.get('json_selector')))
    groups=defaultdict(list)
    for a in pool: groups[a['path']].append(a)
    for p,aa in groups.items():
      raw=R.read(p)
      for a in aa:
        v=raw
        for k in (a.get('json_selector') or '').split('.'):
          if k: v=v[k]
        b=R.unpack(v)
        union=np.maximum(union,np.concatenate([best_quality(b[s],gt[s])[0] for s in stems]))
    union=np.maximum(union,rawq['W']); rawq['strong_raw_union']=union
    full={s:fuse([d['banks'][n][s] for n in names],.75,weights) for s in stems}
    rows,score=record('V10',full,dict(names=names,weights=weights),gt)
    ref=Path('runs/val/mmd-r22-codex/predictions/V10.json.gz')
    assert rows==R.unpack(R.read(ref)); assert abs(score['mAP50-95']-.5846211900083598)<1e-12
    assert R.sha(OUT/'predictions/V10.json.gz')=='4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e'
    scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']
    state=dict(stems=stems,gt=gt,dims=d['dims'],scenes={s:scene[s] for s in stems},
      old={n:d['banks'][n] for n in names},names=names,weights=weights,new=banks,rawq=rawq)
    with (OUT/'banks.pkl').open('wb') as f: pickle.dump(state,f,pickle.HIGHEST_PROTOCOL)
    save('admission.json',dict(assets=audit,production='V12, official 57.7%; H600 58.55073752058932%',
      v12_reproduced=False,missing=['R29 H600 inference/index.json and 600 accepted-local shards; enhanced full+local parent before WBF'],
      v12_limit='R29 incomplete-transfer ZIP is invalid, local score summaries only; Test1000 production files excluded',
      v10_reference_sha256=R.sha(ref),raw_pool=pool+[dict(id='W',path=str(parpath),sha256=R.sha(parpath))],
      classes=CLASSES,images=600,gt=4028,scenes=len(set(state['scenes'].values())),cpu_only=True))
    print('Admission complete; 15 files verified, V10 exact; V12 input missing',flush=True)

def align(anchor,source,threshold=.5):
    ac,ax,_=arr(anchor); sc,sx,ss=arr(source)
    m=iou_matrix(ax,sx)*(ac[:,None]==sc[None,:])
    if not len(source): return np.zeros(len(anchor)),np.zeros(len(anchor))
    # Largest score among eligible class-consistent boxes, independent of GT.
    vals=np.where(m>=threshold,ss[None,:],0)
    return vals.max(1),m.max(1)

def anchored(old,source):
    """Ranking/localization separation: preserve every baseline bank coordinate.

    A single source has one weight unit vs original 15.5. No new boxes; unmatched
    anchors get zero support. Original pre-top100 bank permits budget changes.
    """
    evidence,_=align(old,source,.5)
    return [Box(b.category,b.xywh,float((15.5*b.confidence+q)/16.5)) for b,q in zip(old,evidence)]

def contrastive(source,zero):
    """Counterfactual IR support; positive real-minus-zero score ratio, fixed .5 IoU."""
    z,_=align(source,zero,.5)
    return [Box(b.category,b.xywh,float(b.confidence*max(0.,b.confidence-q)/max(b.confidence,1e-12)))
      for b,q in zip(source,z) if b.confidence>q]

def matrix():
    d=cached(); stems=d['stems']; gt=d['gt']; base={s:[d['old'][n][s] for n in d['names']] for s in stems}
    n=d['new']; ws=d['weights']; library={}
    for key in ('R6','R6rgb','R7best','R7final'):
      record('Single-'+key,{s:submit(n[key][s],0) for s in stems},dict(source=key,nms=.7),gt)
    # Comparisons fixed before this phase; zero/prev only diagnostics, never OOF/deployment choices.
    cases={
      'Add-R6':(['R6'],[1]), 'Add-Best':(['R7best'],[1]), 'Add-Final':(['R7final'],[1]),
      'Add-Both':(['R7best','R7final'],[.5,.5]),
      'Add-Cross':(['R6','R7final'],[.5,.5]),
      **{f'Add-{t}-{v}':([f'R7{t}{v}'],[1]) for t in ('best','final') for v in ('zero','prev')},
    }
    for name,(ns,ww) in cases.items():
      full={s:fuse(base[s]+[n[k][s] for k in ns],.75,ws+ww) for s in stems}
      _,score=record(name,full,dict(sources=ns,extra_weights=ww,wbf_iou=.75,nms=.7),gt)
      if name in ('Add-Best','Add-Final'):
        expect={'Add-Best':.587116,'Add-Final':.587262}[name]
        assert abs(score['mAP50-95']-expect)<1e-6,(name,score['mAP50-95'])
    # One fixed replacement control, needed to audit AP95 loss rather than sweep weights.
    record('Replace-Best',{s:fuse(base[s][:-1]+[n['R7best'][s]],.75,ws) for s in stems},dict(replace='W',source='R7best',weight=4),gt)
    old=R.unpack(R.read(OUT/'banks/V10.json.gz'))
    for key in ('R7best','R7final'):
      full={s:anchored(old[s],n[key][s]) for s in stems}
      record('Anchor-'+key,full,dict(method='preserve V10 bank geometry; (15.5*score+MM_support)/16.5',source=key,match_iou=.5),gt)
    con={s:contrastive(n['R7final'][s],n['R7finalzero'][s]) for s in stems}
    record('IR-Contrast',{s:anchored(old[s],con[s]) for s in stems},dict(method='anchor score support=max(0,real-zero); same class match .5',source='R7final',zero_cost='extra zero-IR forward required'),gt)
    # Coordinate-only control: transfer joined geometry to nearest baseline cluster,
    # retaining original score and bank budget, no independent GT access.
    joined=R.unpack(R.read(OUT/'banks/Add-Final.json.gz')); full={}
    for s in stems:
      ac,ax,_=arr(old[s]); bc,bx,_=arr(joined[s]); m=iou_matrix(ax,bx)*(ac[:,None]==bc[None,:]); ix=m.argmax(1)
      full[s]=[Box(b.category,joined[s][j].xywh if m[i,j]>=.75 else b.xywh,b.confidence) for i,(b,j) in enumerate(zip(old[s],ix))]
    record('Coordinate-Final',full,dict(method='nearest Add-Final same-class >=.75 geometry, V10 score retained'),gt)
    save('matrix_done.json',dict(exit_code=0,cases=list(R.read(OUT/'ledger.json')),source_sha256=R.sha(__file__)))

def diagnose():
    d=cached(); stems=d['stems']; gt=d['gt']; ts=np.array([.5,.75,.9,.95]); rawq=d['rawq']
    gc=np.array([b.category for s in stems for b in gt[s]])
    strong=rawq['strong_raw_union']; broader=strong.copy(); broad_source=[]
    # Reuse prior complete raw-union measurements, including alternate RF, R15,
    # and R22 high-resolution sources, rather than declaring novelty vs one RGB parent.
    p=Path('runs/research/r29-readonly/objects.json.gz')
    if p.exists():
      records=R.read(p); by={(r['stem'],r['j']):r for r in records}
      prior=np.array([by[(s,j)]['q_union'] for s in stems for j in range(len(gt[s]))])
      broader=np.maximum(broader,prior); broad_source=[dict(path=str(p),sha256=R.sha(p),scope='R29 historical raw union; inspect original diagnostics sources')]
    cov={}; qualities={}
    def entry(q,ref):
      return dict(coverage=[int((q>=t).sum()) for t in ts],unique_vs_reference=[int(((q>=t)&(ref<t)).sum()) for t in ts],
        per_class={c:dict(coverage=[int(((q>=t)&(gc==j)).sum()) for t in ts],
          unique=[int(((q>=t)&(ref<t)&(gc==j)).sum()) for t in ts]) for j,c in enumerate(CLASSES)})
    cov['strong_raw']=entry(strong,strong); cov['historical_broader_raw']=entry(broader,broader)
    for name,q in rawq.items():
      if name!='strong_raw_union': cov['raw-'+name]=dict(vs_strong=entry(q,strong),vs_broader=entry(q,broader))
    for name in ['V10','Add-Best','Add-Final','Add-Both','Add-Cross','Anchor-R7final','IR-Contrast','Coordinate-Final']:
      full=R.unpack(R.read(OUT/'banks'/f'{name}.json.gz')); top=pred(name)
      qbank=np.concatenate([best_quality(full[s],gt[s])[0] for s in stems])
      qtop=np.concatenate([best_quality(top[s],gt[s])[0] for s in stems])
      qualities[name]=(qbank,qtop)
      cov[name]=dict(bank=entry(qbank,strong),top100=entry(qtop,strong),
        truncation_loss=[int(((qbank>=t)&(qtop<t)).sum()) for t in ts])
    from r23_claude_oracle import fuse_track,emit
    traces={}; qdict={}; counts=defaultdict(int)
    for name,source in [('V10',None),('Add-Final','R7final')]:
      vals=defaultdict(list); cluster_counts=defaultdict(int)
      for s in stems:
        per=[d['old'][k][s] for k in d['names']]; ws=d['weights']
        if source: per=per+[d['new'][source][s]]; ws=ws+[1]
        t=fuse_track(per,.75,ws,.001); rows=emit(t['xyxy'],t['score'],t['label'])
        assert submit(rows,0)==pred_image(name,s)
        memberbank=[Box(int(m[0]),((m[4]+m[6])/2,(m[5]+m[7])/2,m[6]-m[4],m[7]-m[5]),float(m[1]/m[2]))
          for cluster in t['members'] for m in cluster]
        qm,_=best_quality(memberbank,gt[s]); vals['member'].extend(qm)
        # A GT is cluster-consistent when a member and its own emitted cluster
        # both cover that GT. No cross-cluster matching or GT coordinate rewrite.
        mm=np.concatenate(t['members']); clusterid=np.repeat(np.arange(len(rows)),[len(a) for a in t['members']])
        gc,gx,_=arr(gt[s]); rc,rx,_=arr(rows)
        m=iou_matrix(mm[:,4:8],gx)*(mm[:,0,None]==gc[None,:])
        clq=np.zeros((len(rows),len(gt[s]))); np.maximum.at(clq,clusterid,m)
        bankq=iou_matrix(rx,gx)*(rc[:,None]==gc[None,:])
        consistent=np.minimum(clq,bankq).max(0) if len(rows) else np.zeros(len(gt[s]))
        if source: cluster_counts['with_multimodal']=sum(int((a[:,3]==16).any()) for a in t['members'])+cluster_counts['with_multimodal']
        vals['consistent'].extend(consistent)
      traces[name]={k:[int((np.array(v)>=t).sum()) for t in ts] for k,v in vals.items()}
      traces[name]['clusters']=dict(cluster_counts)
    save('coverage.json',dict(thresholds=ts,gt_count=len(gc),scope='Independent same-class GT max IoU; nonexclusive geometric coverage, not one-to-one TP or AP',
      coverage=cov,traces=traces,broader_sources=broad_source,
      exclusions='V12 local parent unavailable; raw-pool novelty cannot be claimed vs unavailable R29 local shards. Broader union reuses only measured R29 values.'))
    print('Coverage and tracked association diagnosis complete',flush=True)

_pred_cache={}
def pred_image(name,s):
    if name not in _pred_cache: _pred_cache[name]=pred(name)
    return _pred_cache[name][s]

def oof():
    from sklearn.model_selection import GroupKFold
    d=cached(); stems=d['stems']; gt=d['gt']; groups=np.array([d['scenes'][s] for s in stems])
    # Finite library frozen in the initial implementation before matrix outcomes.
    library=['V10','Add-Best','Add-Final','Add-Both','Add-Cross','Anchor-R7final']
    allbanks={n:R.unpack(R.read(OUT/'banks'/f'{n}.json.gz')) for n in library}
    alltop={n:pred(n) for n in library}
    result={s:None for s in stems}; folds=[]
    for f,(tr,te) in enumerate(GroupKFold(5).split(stems,groups=groups)):
      train=[stems[i] for i in tr]; test=[stems[i] for i in te]
      assert set(groups[tr]).isdisjoint(groups[te])
      scores={n:R.metrics({s:gt[s] for s in train},{s:alltop[n][s] for s in train}) for n in library}
      rule={}
      for c,j in zip(CLASSES,range(12)):
        if not any(b.category==j for s in train for b in gt[s]): rule[c]='V10'; continue
        rule[c]=max(library,key=lambda n:scores[n]['per_class'][c]['AP50-95'])
      for s in test:
        result[s]=[b for j,c in enumerate(CLASSES) for b in allbanks[rule[c]][s] if b.category==j]
      folds.append(dict(fold=f,train=train,test=test,train_scenes=len(set(groups[tr])),test_scenes=len(set(groups[te])),
        choice=rule,train_per_class={n:{c:scores[n]['per_class'][c]['AP50-95'] for c in CLASSES} for n in library}))
      print('OOF fold',f,rule,flush=True)
    record('Class-OOF',result,dict(library=library,protocol='5-fold GroupKFold by scene; class AP selection on training scenes only, unseen class -> identity',
      top100='merge full pre-top100 category banks then common cutoff/top100'),gt)
    save('oof.json',dict(library=library,folds=folds,limitations='Research fusion OOF only. Detector checkpoints and historical recipes remain H600-selected; shared train/val scenes and outer architecture choice are not erased.'))

def stats():
    from sklearn.model_selection import GroupKFold
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    d=cached(); stems=d['stems']; gt=d['gt']; scene=d['scenes']; blocks=defaultdict(list)
    for i,s in enumerate(stems): blocks[scene[s]].append(i)
    draws=scene_resamples([blocks[k] for k in sorted(blocks)],600,300)
    identity=np.ones(600,int); tables={}; fold_scores={}
    names=['V10','Add-R6','Add-Best','Add-Final','Add-Both','Add-Cross','Anchor-R7final','IR-Contrast','Class-OOF','Consensus-Real','Consensus-Zero']
    ledger=R.read(OUT/'ledger.json'); splits=list(GroupKFold(5).split(stems,groups=[scene[s] for s in stems]))
    for name in names:
      b=pred(name); rank,counts,_=rank_diagnostics(gt,b,d['dims'])
      tab=weighted_metrics(rank,counts,[identity,*draws])
      assert max(abs(tab[0,j]-ledger[name]['metrics'][k]) for j,k in enumerate(KEYS))<1e-12,name
      tables[name]=tab
      fold_scores[name]=[]
      for _,te in splits:
        ss=[stems[i] for i in te]
        fold_scores[name].append(R.metrics({s:gt[s] for s in ss},{s:b[s] for s in ss})['mAP50-95'])
      print('Statistics',name,flush=True)
    pairs={}
    for a,b in [(n,'V10') for n in names[1:]]+[('Add-Final','Add-Best'),('Add-Cross','Add-Final'),('Consensus-Real','Consensus-Zero')]:
      delta=100*(tables[a]-tables[b]); pairs[a+' minus '+b]={k:dict(delta_pp=delta[0,j],ci95_pp=np.quantile(delta[1:,j],[.025,.975]),positive_fraction=float((delta[1:,j]>0).mean())) for j,k in enumerate(KEYS)}
    save('statistics.json',dict(repeats=300,scene_count=len(blocks),seed=20261124,pairs=pairs,
      fold_delta_v10_pp={n:100*(np.array(v)-fold_scores['V10']) for n,v in fold_scores.items()},
      interpretation='Conditional paired scene bootstrap, not training randomness or model/recipe selection corrected. OOF predictions fixed; no refitting inside bootstrap.'))
    base=ledger['V10']['metrics']
    save('class_deltas.json',{n:{c:{k:100*(v['metrics']['per_class'][c][k]-base['per_class'][c][k]) for k in ['AP50-95','AP50','AP75']} for c in CLASSES} for n,v in ledger.items() if n!='V10'})

def consensus_rows(old,left,right):
    """Cross-architecture mutual evidence, one-to-one source pairs and residual rescue.

    Greedy descending score product edges with IoU >= .5; each source row used
    once. Existing anchors keep geometry; unmatched pairs may create new rows.
    Uses no GT and has one fixed total weight unit, no tuning.
    """
    lc,lx,ls=arr(left); rc,rx,rs=arr(right)
    m=iou_matrix(lx,rx)*(lc[:,None]==rc[None,:])
    edges=np.argwhere(m>=.5)
    order=sorted(edges.tolist(),key=lambda ij:-(ls[ij[0]]*rs[ij[1]]))
    usedl=set(); usedr=set(); proposals=[]
    for i,j in order:
      if i in usedl or j in usedr: continue
      usedl.add(i); usedr.add(j)
      proposals.append(Box(right[j].category,right[j].xywh,float(np.sqrt(ls[i]*rs[j]))))
    evidence,_=align(old,proposals,.5)
    out=[Box(b.category,b.xywh,float((15.5*b.confidence+q)/16.5)) for b,q in zip(old,evidence)]
    _,matched=align(proposals,old,.5)
    out.extend(Box(b.category,b.xywh,b.confidence/16.5) for b,q in zip(proposals,matched) if q<.5)
    return out

def consensus():
    d=cached(); old=R.unpack(R.read(OUT/'banks/V10.json.gz')); n=d['new']
    zero_path=IMP/'round6/route2-dfine-rgbir-s0-best-zero.json.gz'
    zero=P.read_candidate_rows(zero_path,d['stems']); zero={s:R.nms(zero[s],.7) for s in d['stems']}
    for name,l,r in [('Consensus-Real',n['R6'],n['R7final']),('Consensus-Zero',zero,n['R7finalzero'])]:
      record(name,{s:consensus_rows(old[s],l[s],r[s]) for s in d['stems']},dict(method='one-to-one MM graph agreement + anchor-preserving residual rescue',
        edge_iou=.5,ranking='greedy descending source confidence product',novel_geometry='R7',support_weight=1,old_weight=15.5,
        diagnostic_only=name.endswith('Zero')),d['gt'])

def budget():
    """Split confidence-cutoff loss from actual top100 truncation, cached banks only."""
    from postproc_eval import CUTOFF
    from e05_competition_eval import valid_box
    d=R.load(members=False); cov=R.read(OUT/'coverage.json'); ts=np.array(cov['thresholds'])
    for name,v in cov['coverage'].items():
      if 'bank' not in v: continue
      bank=R.unpack(R.read(OUT/'banks'/f'{name}.json.gz'))
      eligible={s:[b for b in bank[s] if b.confidence>CUTOFF and valid_box(b)] for s in d['stems']}
      q=np.concatenate([best_quality(eligible[s],d['truth'][s])[0] for s in d['stems']])
      counts=np.array([(q>=t).sum() for t in ts])
      v['eligible_bank_coverage']=counts
      v['cutoff_loss']=np.array(v['bank']['coverage'])-counts
      v['cutoff_plus_top100_loss']=v['truncation_loss']
      v['truncation_loss']=counts-np.array(v['top100']['coverage'])
    cov['bank_definition']='bank = all WBF emitted rows; eligible_bank applies confidence>float32(.001) and valid_box before final top100. cutoff and truncation reported separately.'
    save('coverage.json',cov)
    print('Separated confidence cutoff and top100 budget losses; no fusion/scoring rerun',flush=True)

def migrate():
    """Rebuild V12 only from existing imported pretop cache or verified H600 shards."""
    d=cached(); root=Path('runs/research/r29-readonly'); idx=R.read(root/'inference/index.json')
    manifest=R.read('research/r31/v12_missing_assets.json'); assert R.sha(root/'inference/index.json')==next(r['sha256'] for r in manifest['files'] if r['relative']=='inference/index.json')
    assert idx['config_sha256']==R.sha('r29_astra_protocol.json') and idx['images']==600
    assert idx['plan_sha256']==R.sha(root/'plan.json')
    # Raw original RGB parent, prior to .7 NMS, is required for exact enhanced-parent reconstruction.
    p=Path(R.read('mmd_r20_v10.json')['reference_report']).parent/'candidates.json.gz'
    parent=P.read_candidate_rows(p,d['stems']); enhanced={}
    for s in d['stems']:
      p=root/'inference'/f'{s}.json.gz'; assert R.sha(p)==idx['shards'][s]
      rec=R.read(p); local=sum((R.unpack({'s':rec['views'][str(i)]['accepted']})['s'] for i in range(4)),[])
      enhanced[s]=R.nms(parent[s]+R.nms(local,.7),.7)
    per={s:[d['old'][n][s] for n in d['names'][:-1]]+[enhanced[s]] for s in d['stems']}
    _,score=record('V12',{s:fuse(per[s],.75,d['weights']) for s in d['stems']},dict(recipe='mmd_r29_v12.json',reconstructed_from='verified original H600 R29 shards'),d['gt'])
    assert abs(score['mAP50-95']-.5855073752058932)<1e-12
    # Finite migration candidates: low-cost Final, joint checkpoints, cross-architecture.
    for name,ns,ww in [('V12-Final',['R7final'],[1]),('V12-Both',['R7best','R7final'],[.5,.5]),('V12-Cross',['R6','R7final'],[.5,.5])]:
      record(name,{s:fuse(per[s]+[d['new'][n][s] for n in ns],.75,d['weights']+ww) for s in d['stems']},dict(base='V12',sources=ns,weights=ww),d['gt'])
    from r4b_evaluate import rank_diagnostics,scene_resamples
    from r9_validate_cpu import weighted_metrics
    blocks=defaultdict(list)
    for i,s in enumerate(d['stems']): blocks[d['scenes'][s]].append(i)
    draws=scene_resamples([blocks[k] for k in sorted(blocks)],600,300); tables={}
    ledger=R.read(OUT/'ledger.json')
    for name in ['V12','V12-Final','V12-Both','V12-Cross']:
      rank,counts,_=rank_diagnostics(d['gt'],pred(name),d['dims'])
      tables[name]=weighted_metrics(rank,counts,[np.ones(600,int),*draws])
      assert max(abs(tables[name][0,j]-ledger[name]['metrics'][k]) for j,k in enumerate(KEYS))<1e-12
    result={}
    for name in ['V12-Final','V12-Both','V12-Cross']:
      delta=100*(tables[name]-tables['V12'])
      result[name]=dict(metrics={k:dict(delta_pp=delta[0,j],ci95_pp=np.quantile(delta[1:,j],[.025,.975])) for j,k in enumerate(KEYS)},
        class_delta_pp={c:100*(ledger[name]['metrics']['per_class'][c]['AP50-95']-ledger['V12']['metrics']['per_class'][c]['AP50-95']) for c in CLASSES})
    save('migration_statistics.json',dict(repeats=300,results=result,interpretation='conditional H600 only, fixed candidates, not corrected for historical selection'))

def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=['prepare','matrix','diagnose','oof','stats','consensus','budget','migrate']); a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    globals()[a.phase]()
    save(f'{a.phase}_execution.json',dict(exit_code=0,wall_seconds=time.monotonic()-start,
      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_sha256=R.sha(__file__),torch_imported='torch' in sys.modules))
if __name__=='__main__': main()
