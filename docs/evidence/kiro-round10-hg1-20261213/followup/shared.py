"""HG1 continuation, H600 only. Execute from TX repo root via run.sh."""
import os,sys,time,json,resource
from collections import Counter
from pathlib import Path
import numpy as np
R=Path.cwd(); O=Path(__file__).resolve().parent
run=R/'runs/research/kiro-sam-n'; prior=R/'runs/research/kiro-hedge-hg1-20261213-01'
sys.path.insert(0,str(prior/'research/kiro/hedge'))
import hedge as H
C,V,L,B=H.setup(os.environ['SAMG1'])
import r15_score as P, r38_r39_evaluate as E
from e05_competition_eval import top_predictions, CLASSES, IOU_THRESHOLDS, iou, ap101
from r9_cpu.d2_rt_duplicates_lib import nms
P.configure_cpu_environment()
cfg=C.load_protocol(); spec,stems,_,dims,scene,fold=C.h600(R,cfg)
truth=C.truth(R,spec,stems)
prev=P.read(prior/'hg1-h600/report.json')
assert prev['identity']['hedge_sha256']==C.sha(H.__file__) and os.environ['CUDA_VISIBLE_DEVICES'] in ('','-1')
orig=R/'runs/research/sam-geometry-20261212/evidence'
names=('P2E2','P13E2')
def reference(name):
    before=C.load_source(R,cfg['sources'][name],stems)
    ev={s:C.read_evidence(orig,s,{name:before},dims[s])[name] for s in stems}
    ref={s:L.apply_rows(before[s],ev[s],dims[s],{'intensity':.33,'groups':'global'})[0] for s in stems}
    bank=run/'scores'/(name+'.json.gz')
    assert C.sha(bank)==prev['reference']['score_bank_sha256'][name]
    scores,basis=B.score_maps(ref,before,E.unpack(P.read(bank)),stems)
    assert basis=='REF'
    return B.rescore(ref,scores),ev
def stats(rows):
    m=E.metrics(truth,rows)
    return {k:m[k] for k in H.KEYS}
def delta(a,b): return {k:100*(a[k]-b[k]) for k in H.KEYS}
def extra(prim,other,s):
    return H.ecdet_alt(prim[s],other[s],dims[s],.5)
def hgroup(prim,ev,member=None):
    return {s:H.sam_alt(ev[s]) if member is None else extra(prim,member,s) for s in stems}
def build(prim,alt):
    return H.build(prim,{'geo':alt},['geo'],dims,stems,.03,.5,.995)
def inventory(gtset):
    size,cls,sc,ff=Counter(),Counter(),Counter(),Counter()
    for s,i in gtset:
        b=truth[s][i];w,h=dims[s];a=(w*h*b.xywh[2]*b.xywh[3])**.5
        size['S' if a<32 else 'M' if a<96 else 'L']+=1
        cls[CLASSES[b.category]]+=1;sc[scene[s]]+=1;ff[fold[s]]+=1
    return dict(n=len(gtset),size=size,classes=cls,scenes=len(sc),max_scene=max(sc.values(),default=0),folds=[ff[i] for i in range(5)])
def hits(s,rows):
    if not rows or not truth[s]:return {}
    a,b=rows,truth[s]
    ious=H.pairwise_iou(np.array([x.xyxy for x in a]),np.array([x.xyxy for x in b]))
    ious[np.array([x.category for x in a])[:,None]!=np.array([x.category for x in b])[None,:]]=0
    return {(s,j):x for j,x in enumerate(ious.max(0)) if x>=.90}
def cover(rows):
    d={g:v for s in stems for g,v in hits(s,rows[s]).items()}
    return {t:{g for g,v in d.items() if v>=t} for t in (.90,.95)}
