"""Read-only R24 artifact diagnosis; no detector, training, CUDA, or rescoring."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('runs/cache/mmd-r24-local-full-check-corrected/data')
OUT = Path('runs/research/r25-sol')

def read(p):
    p = Path(p)
    b = p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix == '.gz' else b)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def xy(rows):
    a = np.asarray(rows, float).reshape(-1, 6)
    return np.c_[a[:, 1:3]-a[:, 3:5]/2, a[:, 1:3]+a[:, 3:5]/2]

def iou(a, b):
    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., 2:], b[..., 2:])
    inter = np.maximum(hi-lo, 0).prod(-1)
    return inter / np.maximum((a[..., 2:]-a[..., :2]).prod(-1)+(b[..., 2:]-b[..., :2]).prod(-1)-inter, 1e-20)

def quant(a):
    a = np.asarray(a)
    return dict(zip(('min','p10','p50','p90','p99','max'), map(float, np.quantile(a, [0,.1,.5,.9,.99,1])))) if a.size else {}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'diagnostics.json').exists(), 'Refuse to replace earlier diagnosis'
    m = read(ROOT/'manifest.json'); base = read(ROOT/'baseline.json.gz'); truth = read(ROOT/'truth.json.gz')
    records = {s:read(ROOT/'records'/f'{s}.json') for s in m['holdout']}
    bindings = {}; real_q=[]; real_spread=[]; real_counts=[]
    for s, rows in base.items():
        a=xy(rows); g=xy(truth[s]); cls=np.asarray([b[0] for b in truth[s]])
        q=iou(a[:,None],g[None]); q*=np.asarray([b[0] for b in rows])[:,None]==cls[None]
        j=q.argmax(1); bq=q[np.arange(len(a)),j]
        bindings[s]=(a,g[j],bq)
        real_q.extend(bq)
        for r in records[s]:
            o=np.asarray(r['options']); wh=np.tile(np.maximum(o[0,2:]-o[0,:2],1e-9),2)
            real_spread.append(np.mean(np.abs((o-o[0])/wh)))
            real_counts.append(len(o))
    synth_q=[]; synth_spread=[]; kinds={}; positive=0; n=0; beyond=0
    for s in m['train']:
        for r in read(ROOT/'records'/f'{s}.json'):
            o=np.asarray(r['options']); wh=np.tile(np.maximum(o[0,2:]-o[0,:2],1e-9),2)
            synth_q.append(r['quality'][0]); synth_spread.append(np.mean(np.abs((o-o[0])/wh)))
            kinds[r['kind']]=kinds.get(r['kind'],0)+1; n+=1
            if r['positive']:
                positive+=1
                beyond+=int(np.any(np.abs((np.asarray(r['target'])-o[0])/wh)>.05))
    result={'data':{'manifest_sha256':sha(ROOT/'manifest.json'),'reported_formal_manifest_sha256':read('runs/val/mmd-r24-a/statistics.json')['data_manifest_sha256'],
                    'train_images':len(m['train']),'holdout_images':len(m['holdout']),'historical_overlap_scenes':len(m['cross_historical_scenes']),
                    'synth_groups':n,'synth_kinds':kinds,'synth_positive':positive,'synth_positive_outside_B_effective_bound':beyond,
                    'synthetic_anchor_q':quant(synth_q),'real_anchor_q':quant(real_q),'synthetic_mean_abs_option_offset':quant(synth_spread),
                    'real_mean_abs_option_offset':quant(real_spread),'real_option_count':quant(real_counts)},'cases':{}}
    for arch in ('A','B'):
        for mode in ('G','I','GI','GI-shuffle'):
            case=Path(f'runs/val/mmd-r24-{arch.lower()}/cases/{arch}-{mode}-s23')
            if not (case/'predictions.json.gz').exists():
                result['cases'][f'{arch}-{mode}']={'missing':True}; continue
            pred=read(case/'predictions.json.gz'); inf=read(case/'inference.json'); tr=read(case/'train.json'); rr=read(case/'result.json')
            gains=[]; changed=[]; moves=[]; cos=[]; signs=[]; ids=[]; selecterr=[]; matched_gain=[]; high_gain=[]; cross={str(t):[0,0] for t in (.5,.75,.9,.95)}
            for s, rows in base.items():
                a,g,bq=bindings[s]; p=xy(pred[s]); wh=np.tile(np.maximum(a[:,2:]-a[:,:2],1e-9),(1,2))
                assert len(rows)==len(pred[s]) and all((x[0],x[5])==(y[0],y[5]) for x,y in zip(rows,pred[s]))
                delta=(p-a)/wh; desired=(g-a)/wh; aq=iou(p,g); aq[bq==0]=0
                gain=aq-bq; ch=np.any(p!=a,1); gains.extend(gain); changed.extend(ch); moves.extend(delta)
                match=bq>=.5; matched_gain.extend(gain[match]); high_gain.extend(gain[bq>=.9])
                z=(np.linalg.norm(delta,axis=1)*np.linalg.norm(desired,axis=1)); good=match & (z>1e-12)
                cos.extend((np.sum(delta*desired,1)[good]/z[good])); signs.extend((np.sign(delta[match])==np.sign(desired[match])).ravel())
                for t in (.5,.75,.9,.95):
                    cross[str(t)][0]+=int(np.sum((bq>=t)&(aq<t))); cross[str(t)][1]+=int(np.sum((bq<t)&(aq>=t)))
                if arch=='A':
                    for k,r in enumerate(records[s]):
                        o=np.asarray(r['options']); d=np.max(np.abs(o-p[k]),1); ix=int(d.argmin()); ids.append(ix);selecterr.append(float(d[ix]))
            gains=np.asarray(gains); changed=np.asarray(changed); moves=np.asarray(moves); mg=np.asarray(matched_gain)
            result['cases'][f'{arch}-{mode}']={
                'prediction_hash_verified':sha(case/'predictions.json.gz')==inf['prediction_sha256'],
                'weight_hash_verified':sha(case/'model.pt')==tr['weight_sha256'],
                'reported_diagnostics':inf['diagnostics'],'changed_count':int(changed.sum()),'gain_quantiles':quant(gains),
                'improved':int((gains>1e-7).sum()),'worsened':int((gains < -1e-7).sum()),
                'matched_count':len(mg),'matched_improved':int((mg>1e-7).sum()),'matched_worsened':int((mg < -1e-7).sum()),
                'matched_mean_iou_gain':float(mg.mean()),'highq_mean_iou_gain':float(np.mean(high_gain)),
                'crossings_lost_gained':cross,'absolute_relative_movement':quant(abs(moves).ravel()),
                'signed_mean_movement':moves.mean(0).tolist(),'fraction_edges_abs_below_1e-3':float(np.mean(abs(moves)<1e-3)),
                'fraction_boxes_all_abs_below_1e-3':float(np.mean(np.max(abs(moves),1)<1e-3)),
                'matched_direction_cosine':quant(cos),'matched_edge_sign_accuracy':float(np.mean(signs)),
                'selection_index_counts':np.bincount(ids,minlength=9).tolist() if ids else None,
                'max_selected_coordinate_error':max(selecterr) if selecterr else None,
                'best_epoch_from_val':min(tr['history'],key=lambda x:x['val_loss'])['epoch'],
                'train_seconds':tr['elapsed_seconds'],'resources':tr['resources'],
                'source_files':tr['source_files'],'metrics':{k:rr[k] for k in ()}}
    (OUT/'diagnostics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps({'output':str(OUT/'diagnostics.json'),'cases':list(result['cases'])}))

if __name__=='__main__':
    main()
