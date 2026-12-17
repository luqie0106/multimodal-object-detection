"""B700: Dense x RF2 and the controlled K extension. Historical p.fused, c.trace, E05."""
import json
import os
import resource
import sys
from pathlib import Path
from types import SimpleNamespace
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
root = Path.cwd()
runs = root/'runs/research'
rf = runs/'rf2-a-to-f-20261216a-report-repair'
dense = runs/'ecdet-dense-a700-20261216a-mosaiclog'
r20 = runs/'r20-lgf-20261215a'
sys.path[:0] = list(map(str,[root,r20/'src',rf/'src']))
import clusters as c
import s_pair as p
from e05_competition_eval import score_competition, top_predictions
names, gt, _ = c.annotation('B')
assert len(names)==700 and sum(map(len,gt.values()))==5296
def raw(path, label):
    doc=p.read(path)
    rows=c.E.unpack(doc.get('rows', doc))
    assert set(rows)==set(names)
    for key,x in rows.items():
        source={id(box):i for i,box in enumerate(x)}
        rows[key]=[(b,((label,source[id(b)]),)) for b in c.nms([b for b in x if b.confidence>=.001],.70)]
    return rows
r0=raw(r20/'R/B.json.gz','R0')
r1=raw(rf/'A/B.json.gz','R1')
cf=SimpleNamespace(c=c)
pair={s:[b for b,_ in p.fused(cf,r0[s],r1[s])[0]] for s in names}
del r1
def score(rows):
    d=score_competition(gt,rows)
    return {'overall':100*d['mAP50-95'],'class':{k:100*v['AP50-95'] for k,v in d['per_class'].items()}}
def add_local():
    import gzip
    kroot=runs/'z-roi-b700-20261216a-cpu-score'
    windows=p.read(kroot/'windows.json')['frames']
    with gzip.open(kroot/'crops.jsonl.gz') as src:
        clips={s:[r for _,_,_,r,status in arms['K'] if status=='kept'] for s,arms in map(json.loads,src)}
    assert set(clips)=={s for s,w in windows.items() if w}
    crops=c.E.unpack(clips)
    single={k:[v for v,_ in rows] for k,rows in r0.items()}
    def wbf(a,r):
        return score({s:c.trace([a[s],r[s],d[s]],(2,4,4),verify=False)[0][:100] for s in names})
    def merge(path):
        doc=p.read(path)
        full=c.E.unpack(doc.get('rows',doc))
        return {s:c.nms([b for b in full[s]+crops.get(s,[]) if b.confidence>=.001],.70) for s in names}
    # K remains the exact original RGB crop, regardless of global detector.
    rgb=merge(runs/'r19-lf-e0-20261215a/inputs/B.json')
    baseline=wbf(rgb,single)
    assert abs(baseline['overall']-43.747718)<.0001,baseline
    out={'K_R0':baseline,'K_RF2':wbf(rgb,pair)}
    del rgb
    dn=merge(dense/'B-native.json')
    out.update(Dense_K_R0=wbf(dn,single),Dense_K_RF2=wbf(dn,pair),Dense_K_single=score(dn))
    return out
if sys.argv[1:]==['chips']:
    d=c.candidates(r20/'D/B.json.gz',names)
    out=add_local()
    out['maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(out,indent=2))
    raise SystemExit
check=score(pair)
assert abs(check['overall']-37.0941)<.0001,check
f=c.candidates(dense/'B-native.json', names)
d=c.candidates(r20/'D/B.json.gz',names)
combined={s:top_predictions(c.trace([f[s],pair[s],d[s]],(2,4,4),verify=False)[0]) for s in names}
out={'R01':check,'Dense_RF2':score(combined),'Dense_single':score(f)}
assert abs(out['Dense_single']['overall']-42.43037470674742)<1e-6
out['maxrss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(out,indent=2))
