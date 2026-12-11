"""Frozen H600 decision for the horizontal-flip arm (CPU only: no detector forwards, Test1000 reads or head fits).

Contexts are the no-Full H600 proxies of the two online-best recipes, P2+ECDet2 and P13+ECDet2. The control is the
completed closeout prediction bank, replayed on 8 images through the same frozen pool code. The flip arm halves C3,
C4, R45Final, R45Best and ECDet and gives the other half to each member's flip view (flip_rules.split_arm). Everything
else (base streams, Best, tau, native C4/Best pool, OOF heads, NMS90, Top100) is unchanged. Single-view numbers
are diagnostics only; they never block execution or choose members or weights.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flip_rules as K  # noqa: E402

METRICS = ('mAP50-95', 'AP50', 'AP75', 'AP90', 'AP95')
IOU_INDEX = {'AP50': 0, 'AP75': 5, 'AP90': 8, 'AP95': 9}
ECDET_H600 = 'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json'


def load(a):
    root = a.root.resolve()
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / 'runs/ops/spatial-edge-20261207/inputs/source')]
    import joblib
    import numpy as np
    from importlib.metadata import version
    import r15_score as P
    import r38_r39_evaluate as E
    from research.r45 import evaluate as Ev
    from research import rpsb_final60_pool as C
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import fuse
    from e05_competition_eval import valid_box
    from dfine_bootstrap import Prepared

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Frozen inputs exactly as the ECDet closeout runner loads them.
    old = root / 'runs/ops/rpsb-final60-pool-20261208/attempt-06/results'
    oldm = P.read(old / 'manifest.json')
    for k, v in oldm['source_sha256'].items():
        assert C.sha(root / k) == v, (k, 'frozen source changed')
    env = {k: version(k) for k in oldm['environment']}
    assert env == oldm['environment'], (env, 'environment differs from the frozen pool')
    recipe, _ = Ev.frozen_assets(root)
    spec = P.read(root / 'mmd_r38_r39_v16.json')
    stems = [p.stem for p in Ev.validation_images(Ev.checked(root, spec['manifest']), root)]
    truth, _ = E.truth_inputs(root, spec, stems)
    assert len(stems) == len(set(stems)) == 600 and sum(map(len, truth.values())) == 4028
    folds = P.read(Ev.checked(root, spec['folds']))['folds']
    fold = {r['stem']: i for i, rows in enumerate(folds) for r in rows}
    ctx, method = C.CTX['V38']
    cfg = recipe['contexts'][ctx]
    assert method == 'TransferExpanded' and list(cfg['additions']) == ['C3', 'Best', 'C4']
    records, _ = Ev.source_records(root, spec)
    base = [(r['name'], Ev.load_bank(root, r, stems), float(r['weight'])) for r in records]
    native = {n: Ev.load_bank(root, oldm['inputs'][n], stems) for n in ('C3', 'C4', 'Best')}
    record_nms = {n: oldm['inputs'][n].get('nms') for n in K.CONTEXT_SPLIT}  # already applied to the originals by load_bank
    cand = {}
    prepared = root / 'runs/ops/r45-joint-production-20261207/attempt-02/results/prepared'
    for n in ('R45Final', 'R45Best'):
        p = prepared / f'{n}-nms70.json.gz'
        assert C.sha(p) == oldm['inputs'][n]['cache_sha256']
        cand[n] = E.unpack(P.read(p))
    closeout = a.closeout.resolve()
    verified = P.read(closeout / 'closeout.json')
    assert verified['status'] == 'verified' and C.sha(root / ECDET_H600) == verified['score']['raw_sha256']
    raw = P.read(root / ECDET_H600)
    assert set(raw['rows']) == set(stems)
    E.save_bank(out / 'ecdet-rows.json.gz', E.unpack(raw['rows']))
    bank = P.read_candidate_rows(out / 'ecdet-rows.json.gz', stems)
    cand['ECDet'] = {s: nms([b for b in bank[s] if b.confidence >= .001], .7) for s in stems}

    # Flip views: same pre-WBF policy as each original stream.
    views = {}
    for m in K.MEMBERS:
        d = a.views / m / 'h600'
        rep = P.read(d / 'report.json')
        assert (rep['split'] == 'H600' and rep['view'] == 'hflip' and rep['exit_code'] == 0 and rep['parity']['passed']
                and rep['checkpoint_sha256'] == K.CHECKPOINT_SHA256[m] and rep['image_stems'] == stems
                and C.sha(d / 'candidates.json.gz') == rep['candidate_sha256']), (m, 'flip view receipt')
        rows = E.unpack(P.read(d / 'candidates.json.gz'))
        if record_nms.get(m) is not None:
            rows = {s: nms(rows[s], float(record_nms[m])) for s in stems}
        cand[m + '_flip'] = {s: K.prepare(m, rows[s], nms, cfg['c4_nms']) for s in stems}
        views[m] = dict(report_sha256=C.sha(d / 'report.json'), candidate_sha256=rep['candidate_sha256'],
                        parity=rep['parity'])
    heads = [joblib.load(Ev.checked(root, r)) for r in spec['heads']]
    originals = {'C3': {s: nms(native['C3'][s], .7) for s in stems},
                 'C4': {s: nms(native['C4'][s], cfg['c4_nms']) for s in stems},
                 **{n: cand[n] for n in ('R45Final', 'R45Best', 'ECDet')}}

    result = P.read(root / 'runs/ops/flip-tta-20261211/h600/results.json')['pairs']['P13']
    original_job = P.read(closeout / 'results/summary.json')[result['context']]['job']
    return locals()


def streams(d, flip=False, shift=None):
    import copy
    cfg=d['cfg']; K=d['K'] if 'K' in d else globals()['K']
    adds,job=K.split_arm(cfg['additions'],d['original_job']) if flip else (cfg['additions'],d['original_job'])
    adds=copy.deepcopy(adds);job=copy.deepcopy(job)
    if shift is not None:
        w=float(cfg['additions']['C3'])/3
        adds['C3']=w
        job['family']=[[n,w if n=='C3_flip' else v] for n,v in job['family']]+[['C3_shift',w]]
    ss=list(d['base'])
    for n in cfg['additions']:
        ss.append((n,{s:d['nms'](d['native'][n][s],cfg['c4_nms'] if n=='C4' else .7) for s in d['stems']},float(adds[n])))
    for n,w in job['r45']+job['family']:
        ss.append((n,shift if n=='C3_shift' else d['cand'][n],float(w)))
    return ss,job


def trace(d,s,ss,job,cluster=False):
    import numpy as np
    from postproc_eval import fuse,CUTOFF
    from e05_competition_eval import Box,valid_box,top_predictions
    from research.r44_production import fusion as F
    import ensemble_boxes.ensemble_boxes_wbf as W
    per=[bank[s] for _,bank,_ in ss];ww=[w for _,_,w in ss]
    members=[];sources=[]
    if cluster:
        def box(r):
            x1,y1,x2,y2=r[4:];return Box(int(r[0]),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(float(r[1]),1.))
        filtered=W.prefilter_boxes([[list(np.clip(b.xyxy,0,1)) for b in rs] for rs in per],[[b.confidence for b in rs] for rs in per],[[b.category for b in rs] for rs in per],np.array(ww),job['tau'])
        allrows=[]
        for rs in filtered.values():
            clusters=[];weighted=np.empty((0,8))
            for r in rs:
                ix,_=W.find_matching_box_fast(weighted,r,.75)
                if ix<0:clusters.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
                else:clusters[ix].append(r);weighted[ix]=W.get_weighted_box(clusters[ix],'avg')
            for j,c in enumerate(clusters):weighted[j,1]*=min(len(ww),len(c))/np.array(ww).sum()
            allrows.extend(weighted);members.extend([[box(r) for r in c] for c in clusters]);sources.extend([[int(r[3]) for r in c] for c in clusters])
        allrows=np.asarray(allrows);order=allrows[:,1].argsort()[::-1]
        fused=[box(allrows[j]) for j in order];members=[members[j] for j in order];sources=[sources[j] for j in order]
    else:fused=fuse(per,.75,ww)
    pool,kinds=F.make_pool(fused,d['nms'](d['native']['C4'][s],.9),d['nms'](d['native']['Best'][s],.7),sum(ww),d['cfg']['best_weight'])
    x=F.pool_features(pool,per[[n for n,_,_ in ss].index('R6')],per[[n for n,_,_ in ss].index('R7')],kinds,d['method'])
    u=d['heads'][d['fold'][s]].predict(x)
    ranked=[Box(b.category,b.xywh,float(np.sqrt(b.confidence*np.clip(v,.001,1)))) for b,v in zip(pool,u)]
    suppressed=d['nms'](ranked,.9);final=top_predictions([b for b in suppressed if b.confidence>CUTOFF])
    valid=sorted([b for b in fused if valid_box(b) and b.confidence>CUTOFF],key=lambda b:-b.confidence)
    return dict(input=sum(per,[]),wbf=fused,pre200=valid[:200],pool=pool,ranked=ranked,nms=suppressed,final=final,members=members,sources=sources)
