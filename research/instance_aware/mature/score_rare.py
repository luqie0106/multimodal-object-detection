"""Original mature S0 backend on necessary-support-positive images only."""
from collections import Counter, defaultdict, deque
from dataclasses import replace
from pathlib import Path
import ast
import gzip
import json
import os
import sys

import numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
sys.path.insert(0,str(Path.cwd()))
from e05_competition_eval import Box,valid_box,score_competition
from postproc_eval import submit
from r9_cpu.d2_rt_duplicates_lib import nms
from export_banks import IR,ROOT,RCP,PINS,sha

SLOTS=('XFinal','ECDet','RF-native-Final')

def score_lookup(edge_rows):
    table={(i,a,j,b):float(s) for i,j,a,b,s in edge_rows}
    def lookup(u,v):
        if u is None or v is None or u[0]==v[0]:return None
        return table.get((*min(u,v),*max(u,v)))
    return lookup

def fusion(per,weights,source_fam,scores):
    def clipped(b):return tuple(max(0.,min(1.,v)) for v in b.xyxy)
    xs=[[clipped(b) for b in p] for p in per]
    rs=W.prefilter_boxes(xs,[[b.confidence for b in p] for p in per],
                         [[b.category for b in p] for p in per],weights,.001)
    keys=defaultdict(deque)
    for s,f in source_fam.items():
        for j,(b,c) in enumerate(zip(per[s],xs[s])):
            if b.confidence>=.001 and c[0]<c[2] and c[1]<c[3]:
                keys[s,b.category,b.confidence*weights[s],c].append((f,j) if valid_box(b) else None)
    if any(len(v)>1 for v in keys.values()):return None,dict(ambiguous_frames=1)
    out=[];actions=Counter()
    for rr in rs.values():
        groups=[];fused=np.empty((0,8)); ids=[]
        for r in rr:
            s=int(r[3]); k,overlap=W.find_matching_box_fast(fused,r,.75)
            key=(s,int(r[0]),float(r[1]),tuple(r[4:]))
            if s in source_fam:assert keys[key],('unbound trio row',key)
            i=keys[key].popleft() if s in source_fam else None
            if i is not None and k>=0 and None not in ids[k]:
                vals=[scores(i,v) for v in ids[k]]; vals=[x for x in vals if x is not None]
                if vals and min(vals)<=.15 and max(vals)<.50:k=-1;actions['vetoes']+=1
            elif i is not None and k<0:
                options=[]
                for j,vv in enumerate(ids):
                    if not all(v is not None and i[0]!=v[0] for v in vv):continue
                    p=fused[j,4:];q=r[4:]
                    d=np.maximum(0,np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2]))
                    inter=d[0]*d[1]; ov=inter/(np.prod(p[2:]-p[:2])+np.prod(q[2:]-q[:2])-inter)
                    if not .55<=ov<=.75:continue
                    z=[scores(i,v) for v in vv]
                    if z and all(x is not None and x>=.90 for x in z):options.append((min(z),ov,-j))
                if options:k=-max(options)[2];actions['bridges']+=1
            if k<0:fused=np.vstack((fused,r.copy()));ids.append([i]);groups.append([r.copy()])
            else:groups[k].append(r);fused[k]=W.get_weighted_box(groups[k],'avg');ids[k].append(i)
        for k,g in enumerate(groups):fused[k,1]=fused[k,1]*min(len(weights),len(g))/weights.sum()
        out.extend(fused)
    assert not any(keys.values())
    if not actions:return None,{}
    z=np.asarray(out);z=z[z[:,1].argsort()[::-1]]
    return [Box(int(r[0]),((x+X)/2,(y+Y)/2,X-x,Y-y),min(float(r[1]),1.))
             for r in z for x,y,X,Y in [r[4:]]],dict(actions)

def load_original():
    file=RCP/'replay.py'
    assert sha(file)=='0d89694063a9b7e1202895609aa4d014d4dac41230e79accb3d94860dfc0157d'
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and len(os.sched_getaffinity(0))==1
    tree=ast.parse(file.read_text())
    end=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='t0')
    # Swap only the historical core-6 guard, not a scoring statement.
    nodes=[n for n in tree.body[:end] if not (isinstance(n,ast.Assert) and 'sched_getaffinity' in ast.unparse(n))]
    ns={'__file__':str(file),'__name__':'locked_mature_inputs'}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),ns)
    return ns

def main(out):
    prep=json.loads((out/'support.json').read_text())
    assert prep['rare_images']>0 and not prep['read_H_gt']
    with gzip.open(out/'rare_edges.json.gz','rt') as f: rare=json.load(f)
    with gzip.open(out/'bank.json.gz','rt') as f: trio=json.load(f)
    ns=load_original(); stems=ns['stems']
    assert len(rare)==prep['rare_images'] and set(rare)<=set(stems) and set(trio)==set(stems)
    names=ns['labels']; weights=ns['ww']; streams=ns['streams']
    family={names.index(k):i for i,k in enumerate(SLOTS)}
    pools=ns['P'].read(IR/'fixed_pool/summary.json')
    refs={};after={};report={}
    for pool in ('P2E2','P13E2'):
        for k,v in pools[pool]['recipe']['r45']:weights[names.index(k)]=v
        assert weights.sum()==(38.5 if pool=='P2E2' else 42.5)
        refpath=IR/'fixed_pool'/pool/'predictions.json.gz'
        assert sha(refpath)==PINS[pool]
        ref=ns['take'](ns['P'].read(refpath)); pred=ref.copy(); events=Counter()
        for n,edges in rare.items():
            per=[v[n] for _,v,_ in streams]
            assert [[[b.category,*b.xywh,b.confidence] for b in per[names.index(s)]] for s in SLOTS]==trio[n]
            assert ref[n]==ns['compose'](per,n,'REF')['REF'],('REF',pool,n)
            boxes,act=fusion(per,weights,family,score_lookup(edges));events.update(act)
            if boxes is None:continue
            p,kinds=ns['make_pool'](boxes,ns['c4'][n],ns['best'][n],sum(weights),ns['cfg']['best_weight'])
            i=ns['ix']
            credit=np.clip(ns['heads'][ns['fold'][n]].predict(ns['pool_features'](p,per[i['R6']],per[i['R7']],kinds,'TransferExpanded')),.001,1.)
            ranked=[replace(b,confidence=float(np.sqrt(b.confidence*v))) for b,v in zip(p,credit)]
            pred[n]=submit(nms(ranked,.90),0)
        refs[pool]=ref;after[pool]=pred
        report[pool]=dict(events=dict(events),changed_images=sum(pred[n]!=ref[n] for n in stems))
    seal=out/'natural_frozen_predictions.json.gz';assert not seal.exists()
    with gzip.open(seal,'wt',compresslevel=2) as f:
        json.dump({pool:{n:[[b.category,*b.xywh,b.confidence] for b in p[n]] for n in stems}
                   for pool,p in after.items()},f,separators=(',',':'),allow_nan=False)
    gt=None
    for pool, rr in report.items():
        if not rr['changed_images']:
            rr.update(metrics=pools[pool]['irx_pct'],delta_pp=0.)
            continue
        if gt is None:gt,_=ns['E'].truth_inputs(ROOT,ns['spec'],stems)
        base=score_competition(gt,refs[pool]);new=score_competition(gt,after[pool])
        assert abs(100*base['mAP50-95']-pools[pool]['irx_pct']['mAP50-95'])<1e-8
        rr.update(metrics=new,reference=base,delta_pp=100*(new['mAP50-95']-base['mAP50-95']))
    report.update(read_H_GT_only_after_predictions=gt is not None,prediction_sha256=sha(seal))
    (out/'mature_natural_score.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
