"""Compare fixed NRF selection with original three-source NMS and fixed WBF reference."""
import os,sys
import torch
from relation import build_gt,collect,NAMES
from extract import ROOT,JOB,read
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box,score_competition,valid_box
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse

assert os.environ['CUDA_VISIBLE_DEVICES']==''
gt={k:[Box(int(x[0]),tuple(x[1:]),1.) for x in v] for k,v in build_gt()['H'].items()}
p=read(JOB/'nrf-predictions.json'); assert set(p)==set(gt)
res={s:{} for s in ('NRF','native_union_nms70','three_source_equal_wbf75',*NAMES)}
c=collect('H',gt)

def top(x):
    return sorted((b for b in x if b.confidence>=.001 and valid_box(b)),key=lambda b:-b.confidence)[:100]

for k in gt:
    ps=[[Box(int(x[0]),tuple(x[1:5]),x[5]) for x in a[k]['rows'].tolist()] for a in c]
    for j,s in enumerate(NAMES):res[s][k]=top(nms(ps[j],.7))
    res['native_union_nms70'][k]=top(nms([b for rows in ps for b in rows],.7))
    res['three_source_equal_wbf75'][k]=top(nms(fuse([nms(x,.7) for x in ps],.75,[1,1,1]),.7))
    res['NRF'][k]=[Box(int(cl),tuple(xy),pr) for cl,xy,pr in p[k]]
    assert len(res['NRF'][k])<=100 and all(valid_box(b) for b in res['NRF'][k])
    check={(b.category,b.xywh) for rows in ps for b in rows}
    assert all((b.category,b.xywh) in check for b in res['NRF'][k])
ap={k:score_competition(gt,v) for k,v in res.items()}
den=ap['NRF']['mAP50-95'];ret=dict(arms=ap,deltas_pp={k:100*(den-v['mAP50-95']) for k,v in ap.items() if k!='NRF'},
   result_scope='H600 strict-scene subset 371; not tuned or used for model fitting')
t=JOB/'report.json.tmp'
with t.open('x') as f: __import__('json').dump(ret,f,indent=2,allow_nan=False)
t.rename(JOB/'report.json')
