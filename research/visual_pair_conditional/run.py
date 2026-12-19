"""Sealed historical PBJ data -> conditional vision test; PREPARED, not authorized to run."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys

from contract import CUTS, donor_permutation, iou, pair_target, require

BANK = {
 'complete.json': 'c644fe94a555303c82497de0c71d512f6411b0911b746aebb7e15b33b95564e9',
 'prep.json': 'cc34b19ef9c0fdfeb0d57e8e46e188543d98e2229e2f3c157c126d1f75b0dff2',
 'prep.pkl.gz': '842a66fa336ce5c3c1a5d198ebe5955adcdf801dde40548e99f1c61f89d9a66a',
 'extract-geometry.json': '7342ca3bd85a33d485367a25c202ed035d9f67533e238789bcb409e8f1842dde',
 'vision.json': 'c35054e09a5849eeb0085ec6c98d57e2821d927642a5949c8d16c2f16b75dc72',
 'vision.npy': 'e1527ff103fbd440bcdb0dbc6baed78da4063c52c6d15687630429003647e4b5',
 'oof.npz': '6429ddbe8cfb0b325a0b07659eaf54451c41febf6414af333bfb9d5db208dd75',
}
N = 28656


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha(f)


def _sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1<<20), b''):
        h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def authenticate(job, full):
    for k, v in BANK.items():
        if k == 'vision.npy' and not full:
            continue
        require(digest(job/k) == v, f"noncanonical {k}")
    receipt = read(job/'complete.json')
    meta = read(job/'vision.json')
    require(receipt['outcome']=='COMPLETE' and receipt['scientific_verdict']=='STOP'
            and receipt['exit_code']==0, "wrong historical terminal")
    require(all(receipt['outputs_sha256'][k]==v for k,v in BANK.items() if k!='complete.json'),
            "terminal output identity mismatch")
    require(meta['geometry_sha']==BANK['extract-geometry.json'] and meta['sha256']==BANK['vision.npy']
            and meta['pairs']==N and meta['stride']==8 and meta['channels']==384
            and (job/'vision.npy').stat().st_size==419237408, "bank identity")
    require(read(job/'prep.json')['eligible_pairs']==N, "prep pairing identity")
    return receipt


def rows(d, geometry):
    require(len(d['stems'])==len(geometry)==700 and len(d['pairs'])==N
            and sum(map(len,d['truth'].values()))==5296 and len(set(d['groups'].values()))==290,
            "exact PBJ panel")
    folds, scenes, rel, shape, conf, target, count = [],[],[],[],[],[],Counter()
    seen = set()
    scene_folds = {}
    j = 0
    for si, item in enumerate(geometry):
        s = d['stems'][si]
        w,h = d['dims'][s]
        require(item['stem']==s and tuple(item['wh'])==(w,h) and item['ids']==d['by_image'][s]
                and len(item['a'])==len(item['b'])==len(item['ids']), "image geometry identity")
        f, scene = d['folds'][s], d['groups'][s]
        require(scene_folds.setdefault(scene, f)==f, "scene crosses folds")
        gts = {}
        for g in d['truth'][s]:
            gts.setdefault(g.category, []).append(g.xyxy)
        for idx, aa, bb in zip(item['ids'], item['a'], item['b']):
            p = d['pairs'][idx]
            a,b = tuple(aa),tuple(bb)
            ref = d['ref'][s][p['row']]
            # Historical feature pooling clips only the original WBF visible box.
            # The conditional IoU uses its exact historical scorer coordinates.
            require(idx==j and p['image']==si and tuple(p['a'])==a and tuple(p['b'])==b
                    and (si,p['row']) not in seen
                    and p['alt'].xywh==((a[0]+a[2])/2,(a[1]+a[3])/2,a[2]-a[0],a[3]-a[1])
                    and tuple(min(1.,max(0.,z)) for z in ref.xyxy)==b
                    and ref.category==p['alt'].category==p['cls']
                    and ref.confidence==p['alt'].confidence, "exact WBF/native lineage drift")
            seen.add((si,p['row'])); j += 1
            r, reason = pair_target(p['alt'].xyxy, ref.xyxy, gts.get(p['cls'], []))
            count[reason] += 1
            if r is not None and r[0]==0:
                count["same_instance_tied_ten_cuts"] += 1
            folds.append(f); scenes.append(scene); target.append(r)
            rel.append((a,b,w,h,int(p['cls']),int(p['wbf_members'])))
            conf.append(float(ref.confidence))
    require(j==N and len(seen)==N and len(set(folds))==5, "row/fold count")
    return folds, scenes, rel, conf, target, dict(count)


def measurements(np, bank, folds, scenes, rel, confidence):
    n=len(rel)
    # Label-free fixed projection inherited from PBJ; no token/region selection
    # or fitted feature statistics shared across folds. Zero mass means empty.
    z=np.empty((n,19,16), np.float32)
    ar=np.empty((n,19), np.float32)
    p=np.random.default_rng(2026121701).choice([-1.,1.],(384,16)).astype(np.float32)/np.sqrt(384)
    for i in range(0,n,512):
        src=np.asarray(bank[i:i+512],np.float32)
        require(np.isfinite(src).all() and (src[:,:,0]>=0).all(), "invalid compact bank")
        ar[i:i+512]=src[:,:,0]
        z[i:i+512]=src[:,:,1:]@p
    g=[]; strata=[]
    for j,(a,b,w,h,c,m) in enumerate(rel):
        da=np.asarray(a)-b
        aa=(a[2]-a[0])*(a[3]-a[1]); ab=(b[2]-b[0])*(b[3]-b[1])
        ov=iou(a,b)
        scale=1024*((aa+ab)/2)**.5
        # Compact but observable semantic/shape/dose strata. Region mask
        # and all geometry/area remain the destination's exact values.
        strata.append((folds[j],c,int(scale>=32)+int(scale>=96),
                       int(ov>=.75)+int(ov>=.90), tuple(ar[j]>0)))
        g.append([*np.eye(12)[c], *(np.asarray(a)*1024), *(np.asarray(b)*1024), *(da*1024),
                  *np.abs(da*1024), np.log1p(w),np.log1p(h),np.log1p(scale),
                  ov,np.log(aa/ab),m,confidence[j], *ar[j]])
    return np.asarray(g),z,np.asarray(donor_permutation(strata,scenes))


def evaluate(np, g, z, don, folds, scenes, target):
    fold = np.asarray(folds)
    delta = np.asarray([y[0] if y is not None else 0 for y in target])
    same=np.asarray([y is not None for y in target])
    support=same & (don>=0)
    dec=support&(delta!=0)
    require(all(len(set(np.asarray(scenes)[dec & (fold==f)]))>=6
                and np.sum(dec & (fold==f) & (delta>0))>=5
                and np.sum(dec & (fold==f) & (delta<0))>=5 for f in sorted(set(folds)))
                and float(dec.sum())>=.5*float(np.sum(same&(delta!=0))) and int(dec.sum())>0,
            f"INSUFFICIENT_SUPPORT paired={same.sum()} eligible={support.sum()} decisive={dec.sum()}")
    ix=np.flatnonzero(support)
    fs, y, dd = fold[ix],np.sign(delta[ix]).astype(np.float64),dec[ix]
    sc=np.asarray(scenes)[ix]
    gg=g[ix]
    score={}
    for arm in ('GEOM','REAL','PERM'):
        # GEOM also receives zero-filled visual columns; REAL/PERM have
        # exactly the same dimensionality, normalization and fit schedule.
        vx=(np.zeros_like(z[ix]) if arm=='GEOM' else z[ix if arm=='REAL' else don[ix]])
        mat=np.c_[gg,vx.reshape(len(ix),-1)].astype(np.float64)
        pred=np.full(len(ix),np.nan)
        for f in sorted(set(folds)):
            train=fs!=f; test=~train
            x=mat[train]; t=mat[test]; yy=y[train]
            mu=x.mean(0); sigma=x.std(0); sigma=np.where(sigma<1e-6,1.,sigma)
            x=(x-mu)/sigma; t=(t-mu)/sigma
            gram=x.T@x
            gram.flat[::len(gram)+1]+=.01*len(x)
            pred[test]=t@np.linalg.solve(gram,x.T@(yy-yy.mean()))+yy.mean()
        require(np.isfinite(pred).all(),"nonfinite OOF")
        score[arm]=np.where(pred[dd]*y[dd]>0,1.,np.where(pred[dd]*y[dd]<0,0.,.5))
    # paired scene bootstrap, recomputing the decisive-pair average per draw
    _,sc_ix=np.unique(sc[dd],return_inverse=True)
    sn=np.bincount(sc_ix)
    iid=np.random.default_rng(2026121908).integers(0,len(sn),size=(1000,len(sn)))
    counts=sn[iid].sum(1)
    comparison={}
    for other in ('GEOM','PERM'):
        dq=np.bincount(sc_ix,weights=score['REAL']-score[other])
        diff=dq[iid].sum(1)/counts
        comparison['REAL-'+other]=dict(delta_pp=100*float(dq.sum()/sn.sum()),
            ci_97_5_pp=(np.quantile(diff,[.0125,.9875])*100).tolist(),
            fold_deltas_pp=[100*float((score['REAL']-score[other])[fs[dd]==f].mean())
                            for f in sorted(set(folds))])
    qualified=all(v['delta_pp']>=2 and v['ci_97_5_pp'][0]>0
                  and sum(q>0 for q in v['fold_deltas_pp'])>=4 for v in comparison.values())
    return dict(outcome='CONDITIONAL_SIGNAL_ONLY' if qualified else 'STOP_NO_SEPARABLE_SIGNAL',
                support=dict(total=len(target),same_instance=int(same.sum()),
                             common=int(support.sum()),decisive=int(dec.sum()),
                             scenes=len(sn),native_wins=int(np.sum(dec & (delta>0))),
                             wbf_wins=int(np.sum(dec & (delta<0)))),
                rates_pct={a:100*float(v.mean()) for a,v in score.items()},comparisons=comparison)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bank',type=Path,required=True)
    ap.add_argument('--project',type=Path)
    ap.add_argument('--execution-authority')
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    authenticate(a.bank,False)
    if not a.execution_authority:
        print('HISTORICAL_SEAL_METADATA_ONLY; no label, fit, prediction or AP')
        return
    require(re.fullmatch(r'Sentinel_[a-zA-Z0-9]+',a.execution_authority) and a.project is not None
            and a.out is not None and not a.out.exists(), 'explicit later owner authorization and new output required')
    authenticate(a.bank, True)
    require(a.out.resolve().parent!=a.bank.resolve(), 'new results must not be written into original bank')
    sys.path.insert(0,str(a.project.resolve()))
    from e05_competition_eval import Box, IOU_THRESHOLDS  # pinned project code for owned historical pickle
    require(tuple(IOU_THRESHOLDS)==CUTS and Box.__module__=='e05_competition_eval',"scorer contract")
    import numpy as np
    with gzip.open(a.bank/'prep.pkl.gz','rb') as f:
        d=pickle.load(f)  # exact independently pinned owner archive above; never unverified input
    folds,scenes,rel,conf,target,counts=rows(d,read(a.bank/'extract-geometry.json'))
    vis=np.load(a.bank/'vision.npy',mmap_mode='r',allow_pickle=False)
    require(vis.shape==(N,19,385) and vis.dtype==np.float16,"sealed tensor contract")
    g,v,don=measurements(np,vis,folds,scenes,rel,conf)
    try:
        report=evaluate(np,g,v,don,folds,scenes,target)
    except ValueError as e:
        if not str(e).startswith('INSUFFICIENT_SUPPORT'):
            raise
        report=dict(outcome='STOP_INSUFFICIENT_SUPPORT',detail=str(e))
    report.update(scope='same_instance_diagnostic_only_no_ap_or_production',
                  execution_authority=a.execution_authority,excluded=counts,upstream=BANK)
    with a.out.open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
