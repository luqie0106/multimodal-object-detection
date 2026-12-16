"""Exact older RF2 scoring environment and per-row anchor identity; B700 only."""
from importlib.metadata import version
import json
import pickle
from pathlib import Path
from score import c, top_predictions, PRIOR, CORE, JOB, write
import ensemble_boxes.ensemble_boxes_wbf as wbf
import numpy as np

assert np.__version__=='1.26.4' and version('ensemble-boxes')=='1.0.11'
assert c.sha(Path(wbf.__file__))=='967bc5d3b464aebba1624e60379035f48cd4eaab70681f3e8f02088837cfde47'
p=CORE/'base.pkl'
q=CORE/'base.json'
assert c.sha(p)=='3087f9271087fb563f889b8d971fdf484acf441b9d319fc7b16e77ab2223c046'
assert c.sha(q)=='2ea4b137e98f3bacb31831c8dc7b724eb4994cab6725de35d21ac9c66344547c'
assert c.sha(c.B)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
assert c.sha(Path(c.__file__))=='8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f'
with p.open('rb') as fp: old,expected,memo=pickle.load(fp)
stems,gt,_=c.annotation('B')
assert len(stems)==700
def stop(stage,stem,row,old,new):
    write(JOB/'anchor-first-mismatch.json',dict(stage=stage,stem=stem,row=row,expected=old,actual=new))
    raise RuntimeError(f'first identity mismatch {stage} {stem} row {row}')
if list(expected)!=stems:stop('canonical-stems',None,None,list(expected),stems)

def compare(a,b,what,s):
    if len(a)!=len(b):stop(what+'-count',s,None,len(b),len(a))
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:stop(what,s,i,y,x)

def part(b):return (int(b.category),*map(float,b.xywh),float(b.confidence))
raw={}
for ref,tag in [('F0','F'),('RF','R0'),('DEIM','D')]:
    path,d=PRIOR[ref]
    assert c.sha(path)==d
    doc=c.load(path)
    v=c.E.unpack(doc.get('rows',doc))
    assert set(v)==set(stems)==set(old[tag])
    raw[tag]=v
total_sources=0
total_pool=0
pool={}
for s in stems:
    packs=[]
    for tag in ('F','R0','D'):
        full=raw[tag][s]
        byid={id(b):j for j,b in enumerate(full)}
        boxes=c.nms([b for b in full if b.confidence>=.001],.70)
        got=[(*part(b),byid[id(b)]) for b in boxes]
        expected_source=[(*part(b),int(ident[0][1])) for b,ident in old[tag][s]]
        compare(got,expected_source,tag,s)
        total_sources+=len(got)
        packs.append(boxes)
    boxes,_,_=c.trace(packs,(2,4,4),verify=True)
    got=top_predictions(boxes)
    compare([part(b) for b in got],[part(b) for b in expected[s]],'F0-pool',s)
    total_pool+=len(got)
    pool[s]=got
ref=c.read(q)
current=c.E.metrics(gt,pool)
if current!=ref['pool']:stop('E05-metrics-exact',None,None,ref['pool'],current)
write(JOB/'anchor.json',dict(passed=True,images=len(stems),source_rows=total_sources,
      pool_rows=total_pool,source_identity='class/coords/score/order/native_index exact',
      pool_identity='class/coords/score/order exact',mAP50_95=100*current['mAP50-95'],
      old_bank_sha=c.sha(p),old_baseline_receipt_sha=c.sha(q),numpy=np.__version__,
      ensemble_boxes=version('ensemble-boxes'),wbf_sha=c.sha(Path(wbf.__file__))))
print('RF2 anchor exact 700/700',total_sources,total_pool,100*current['mAP50-95'],flush=True)
