"""Use source-calibrated family voting while preserving strong semantic scores."""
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
from research.r44.calibrated_ops import score_vote,contract_checks

SOURCE=Path('runs/research/mmd-r44/architecture-01/evidence')
PROTOCOL=Path('research/r44/hybrid_protocol.json')
CAL=Path('runs/research/mmd-r44/calibrated-01/evidence')


def main(out):
    start=time.monotonic();protocol=P.read(PROTOCOL)
    assert P.read('runs/ops/r43-production/mac-delivery-receipt.json')['exit_code']==0
    report=P.read(SOURCE/'report.json');assert report['exit_code']==0
    assert int((SOURCE.parent/'logs/exit_code.txt').read_text())==0
    out.mkdir(parents=True,exist_ok=False);P.write(out/'contract_checks.json',contract_checks())
    objects,truth,dims,_,_=assets();stems=list(truth)
    calibration=P.read(CAL/'report.json');assert calibration['exit_code']==0
    assert int((CAL.parent/'logs/exit_code.txt').read_text())==0
    assert P.sha('research/r44/calibrated_ops.py')==calibration['calibrated_ops_sha256']
    native={};family={};input_paths=[CAL/'report.json']
    for j in range(4):
        folder=CAL/f'shard-{j}';input_paths.extend([folder/'candidates.npz',folder/'calibrated_oof.npz'])
        assert P.sha(folder/'calibrated_oof.npz')==calibration['shard_reports'][j]['score']['calibrated_oof_sha256']
        with np.load(folder/'candidates.npz',allow_pickle=False) as z:table,offsets,names=z['table'],z['offsets'],z['stems'].tolist()
        with np.load(folder/'calibrated_oof.npz',allow_pickle=False) as z:values=z['scores']
        assert len(table)==len(values) and np.isfinite(values).all()
        for k,s in enumerate(names):
            lo,hi=offsets[k:k+2];rr=table[lo:hi]
            native[s]=[Box(int(row[1]),tuple(row[2:6]),float(value)) for row,value in zip(rr,values[lo:hi])]
            family[s]=[calibration['family_ids'][int(row[0])] for row in rr]
    assert set(native)==set(stems)
    folds=P.read(E.checked(Path('.'),report['fold_manifest']))['folds'];fid={r['stem']:j for j,f in enumerate(folds) for r in f}
    baseline=E.unpack(P.read(R43/'CB-V16-C4.json.gz'));bq=np.concatenate([quality(truth[s],baseline[s]) for s in stems])
    results={};coverage={'baseline':bq}
    for name,anchor in [('ContextCalibratedVote','ExpandedContext'),('TransferCalibratedVote','TransferExpanded')]:
        assert P.sha(SOURCE/(anchor+'.json.gz'))==report['results'][anchor]['prediction_sha256']
        anchors=E.unpack(P.read(SOURCE/(anchor+'.json.gz')));bank={};changed=0;pos=0
        # Deploy outputs first. No truth is passed to the geometry selector.
        for s in stems:
            bank[s]=score_vote(anchors[s],native[s],family_ids=family[s],sigma=protocol['vote_sigma'])
            changed+=sum(a.xywh!=b.xywh for a,b in zip(anchors[s],bank[s]))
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
        input_sha256={str(p):P.sha(p) for p in [SOURCE/'report.json',*input_paths]},calibrated_ops_sha256=P.sha('research/r44/calibrated_ops.py'),
        baseline_metrics=report['baseline_metrics'],results=results,head_fits=0,detector_forwards=0,test_reads=0,seconds=time.monotonic()-start,resource=resource(),exit_code=0))
    print(out/'report.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    with threadpool_limits(limits=1):main(p.parse_args().output)
