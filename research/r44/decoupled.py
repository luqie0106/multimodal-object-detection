"""Use saved OOF absolute utility for geometry, preserving semantic scores."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import time
import numpy as np
from threadpoolctl import threadpool_limits
from e05_competition_eval import Box
import r15_score as P
import r38_r39_evaluate as E
from research.r44.run import R43,quality,resource,assets,errors,empty_errors,add_errors,transitions
from r9_cpu.util import arr,iou_matrix

SOURCE=Path('runs/research/mmd-r44/architecture-01/evidence')
PROTOCOL=Path('research/r44/decoupled_protocol.json')


def select_geometry(anchors,pool,utility,threshold):
    if not anchors:return [],0
    ac,ax,_=arr(anchors);pc,px,_=arr(pool)
    overlap=iou_matrix(px,ax)*(pc[:,None]==ac[None,:])
    owner=overlap.argmax(1);eligible=overlap.max(1)>=threshold
    lookup={(b.category,b.xywh):i for i,b in enumerate(pool)}
    out=[];changed=0
    for j,a in enumerate(anchors):
        ix=np.flatnonzero(eligible&(owner==j))
        selfix=lookup[(a.category,a.xywh)]
        ix=np.unique(np.append(ix,selfix))
        chosen=int(ix[utility[ix].argmax()]);b=pool[chosen]
        out.append(Box(a.category,b.xywh,a.confidence));changed+=b.xywh!=a.xywh
    return out,changed


def contracts():
    a=Box(0,(.3,.3,.2,.2),.8);b=Box(0,(.31,.3,.2,.2),.5);c=Box(1,a.xywh,.9)
    out,n=select_geometry([a,c],[a,b,c],np.array([.5,.9,1.]),.75)
    assert n==1 and out[0].xywh==b.xywh and out[0].confidence==a.confidence
    assert out[1]==c and len(out)==2
    return dict(scores_classes_count_preserved=True,category_isolation=True,learned_quality_selects_geometry=True,exit_code=0)


def main(out):
    start=time.monotonic();protocol=P.read(PROTOCOL)
    assert P.read('runs/ops/r43-production/mac-delivery-receipt.json')['exit_code']==0
    report=P.read(SOURCE/'report.json');assert report['exit_code']==0
    assert int((SOURCE.parent/'logs/exit_code.txt').read_text())==0
    out.mkdir(parents=True,exist_ok=False);P.write(out/'contract_checks.json',contracts())
    objects,truth,dims,_,_=assets();stems=list(truth)
    pools={}
    for j in range(4):pools.update(E.unpack(P.read(SOURCE/f'shard-{j}/pool.json.gz')))
    assert list(pools)==stems
    with np.load(SOURCE/'oof_predictions.npz',allow_pickle=False) as z:utility=z['ExpandedQuality']
    assert len(utility)==sum(map(len,pools.values())) and np.isfinite(utility).all()
    folds=P.read(E.checked(Path('.'),report['fold_manifest']))['folds'];fid={r['stem']:j for j,f in enumerate(folds) for r in f}
    baseline=E.unpack(P.read(R43/'CB-V16-C4.json.gz'));bq=np.concatenate([quality(truth[s],baseline[s]) for s in stems])
    results={};coverage={'baseline':bq}
    for name,anchor in [('ContextGeometry','ExpandedContext'),('TransferGeometry','TransferExpanded')]:
        assert P.sha(SOURCE/(anchor+'.json.gz'))==report['results'][anchor]['prediction_sha256']
        anchors=E.unpack(P.read(SOURCE/(anchor+'.json.gz')));bank={};changed=0;pos=0
        # Deploy outputs first. No truth is passed to the geometry selector.
        for s in stems:
            p=pools[s];bank[s],n=select_geometry(anchors[s],p,utility[pos:pos+len(p)],protocol['threshold']);pos+=len(p);changed+=n
        path=out/(name+'.json.gz');E.save_bank(path,bank)
        metrics=E.metrics(truth,bank);q=np.concatenate([quality(truth[s],bank[s]) for s in stems]);coverage[name]=q
        aq=np.concatenate([quality(truth[s],anchors[s]) for s in stems]);ec=empty_errors()
        for s in stems:add_errors(ec,errors(truth[s],bank[s])[0])
        slices={}
        for field in ('size','scene_slice','fold'):
            vals=[fid[r['stem']] if field=='fold' else r[field] for r in objects]
            slices[field]={}
            for v in sorted(set(vals)):
                mask=np.array([x==v for x in vals]);slices[field][str(v)]={'gt':int(mask.sum()),'changes':transitions(bq[mask],q[mask])}
        results[name]=dict(metrics=metrics,delta_pp={k:100*(metrics[k]-report['baseline_metrics'][k]) for k in P.KEYS},
            delta_anchor_pp={k:100*(metrics[k]-report['results'][anchor]['metrics'][k]) for k in P.KEYS},
            per_class_delta_pp={c:100*(v['AP50-95']-report['baseline_metrics']['per_class'][c]['AP50-95']) for c,v in metrics['per_class'].items()},
            final_changes=transitions(bq,q),anchor_changes=transitions(aq,q),slices=slices,errors=ec,
            changed_coordinates=changed,total_boxes=sum(map(len,bank.values())),prediction_sha256=P.sha(path))
    np.savez_compressed(out/'coverage.npz',**coverage)
    P.write(out/'report.json',dict(protocol=protocol,protocol_sha256=P.sha(PROTOCOL),source_sha256=P.sha(__file__),
        input_sha256={str(p):P.sha(p) for p in [SOURCE/'report.json',SOURCE/'oof_predictions.npz',*[SOURCE/f'shard-{j}/pool.json.gz' for j in range(4)]]},
        baseline_metrics=report['baseline_metrics'],results=results,head_fits=0,detector_forwards=0,test_reads=0,seconds=time.monotonic()-start,resource=resource(),exit_code=0))
    print(out/'report.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    with threadpool_limits(limits=1):main(p.parse_args().output)
