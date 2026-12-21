"""Scene-disjoint sign diagnosis on real B700 OOF proposals. No coordinates changed."""
import sys
import os
import time
import json
import hashlib
import resource
from pathlib import Path

import numpy as np
import torch
from tx_probe import C, R
from detail import profiles
sys.path.insert(1, str(R/'astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
import census


def select(rows, p):
    # One per GT, highest score among correctly typed .50 matches; one owner per row.
    gt = np.array(rows)
    truth = census.xy(gt[:,1:])
    p = p[(p[:,5]>=.1) & (p[:,3:5]>0).all(1)]
    if not len(p):
        return None
    overlap = census.iou(truth,census.xy(p[:,1:5]))*(gt[:,0,None]==p[None,:,0])
    owner = overlap.argmax(0)
    ok = (overlap>=.50) & (owner[None,:]==np.arange(len(rows))[:,None])
    chosen = np.where(ok,p[None,:,5],-1.).argmax(1)
    keep = ok.any(1)
    if not keep.any():
        return None
    return gt[keep],p[chosen[keep]]


@torch.no_grad()
def extract():
    fit = C.fit_source()
    assert fit.sha(C.R.PARENT)==C.X_SHA
    state = fit.load_state(torch,C.R.PARENT)
    root = 'backbone.backbone.stem.convs.'
    stem = fit.cfg_variant('X','cpu').model.backbone.backbone.stem.convs[:2]
    stem.load_state_dict({k:state[root+k] for k in stem.state_dict()},strict=True)
    stem.eval()
    sg = census.load('S')['scene_groups']
    B = {Path(r['file_name']).stem for r in census.load('B')['images']}
    banks = [census.load(k) for k in 'FRD']
    banks[0] = banks[0]['rows']
    features, labels, meta = [], [], []
    for im, rows in fit.data():
        name = Path(im['file_name']).stem
        if name not in B:
            continue
        pair = select(rows,np.concatenate([np.asarray(bank[name]) for bank in banks]))
        if pair is None:
            continue
        truth, p = pair
        image, _ = fit.batch(torch, [(im,rows)], 'cpu')
        q = torch.from_numpy(p[None,:,1:5]).float()
        field = stem(image)
        assert field.shape==(1,192,256,256)
        vec = []
        for fine in [False,True]:
            z = profiles(field,q,fine)[0].numpy()
            vec.append(z/(z.mean(-1,keepdims=True)+1e-6))
        xy = census.xy(p[:,1:5])
        err = (census.xy(truth[:,1:])-xy)*1024*np.array([-1,-1,1,1])
        size = np.sqrt(truth[:,3]*truth[:,4]*1024*576)
        # Outer edge and nearest corner neighbourhood may not read padding.
        ok = (xy*1024>=10).all(1) & (xy*1024<=1014).all(1)
        scene = int(hashlib.sha256(str(sg[name]).encode()).hexdigest()[:12],16)
        for j in np.flatnonzero(ok):
            for side in range(4):
                if abs(err[j,side])<.5:
                    continue
                common = np.r_[np.eye(4)[side],np.eye(12)[int(p[j,0])],p[j,1:6]]
                features.append(np.r_[common,vec[0][j,side],vec[1][j,side]])
                labels.append(err[j,side])
                meta.append([scene,truth[j,0],size[j],j,im['id']])
    return np.stack(features),np.array(labels),np.asarray(meta,dtype=np.int64)


def evaluate(x, error, meta):
    # Equal-dimensional T and S, fixed standardized ridge. Target is direction only.
    scene, cls, size, idx, image = meta.T
    folds = scene % 5
    target = np.sign(error)
    prediction = {}
    for key, feats in [('geometry',x[:,:21]), ('coarse',x[:,:29]),
                       ('fine',np.c_[x[:,:21],x[:,29:]]), ('both',x)]:
        pred = np.empty(len(x))
        for i in range(5):
            train = folds!=i
            z = (feats-feats[train].mean(0))/np.maximum(feats[train].std(0),1e-6)
            z = np.c_[z,np.ones(len(x))]
            weights = np.linalg.solve(z[train].T@z[train]+10*np.eye(z.shape[1]),z[train].T@target[train])
            pred[~train] = z[~train]@weights
        prediction[key]=(pred>=0)==(target>0)

    def info(mask):
        s,t=prediction['coarse'],prediction['fine']
        wins = mask & t & ~s
        losses = mask & ~t & s
        def by(v):
            return [int(((v==c)&wins).sum()-((v==c)&losses).sum()) for c in np.unique(v[mask])]
        diff=by(scene)
        groups = int(len(np.unique(scene[mask])))
        signed = np.array(diff)
        rng = np.random.default_rng(46)
        counts = np.unique(scene[mask],return_counts=True)[1]
        ids = rng.integers(groups,size=(2000,groups))
        delta = signed[ids].sum(1)/counts[ids].sum(1)
        return dict(sides=int(mask.sum()), scenes=groups, images=len(set(image[mask])),
                    boxes=len(set(zip(image[mask],idx[mask]))),
                    accuracy={k:float(p[mask].mean()) for k,p in prediction.items()},
                    balanced={k:float(np.mean([p[mask&(target==a)].mean() for a in (-1,1)]))
                              for k,p in prediction.items()},
                    wins=int(wins.sum()), losses=int(losses.sum()),
                    net_by_class={int(c):n for c,n in zip(np.unique(cls[mask]),by(cls))},
                    scenes_win=int((signed>0).sum()), scenes_lose=int((signed<0).sum()),
                    scene_ci=np.quantile(delta,[.025,.975]).tolist())
    return dict(all=info(size>=0),small=info(size<32),medium_large=info(size>=32),
                half_to_four_px=info(abs(error)<=4.),over_four_px=info(abs(error)>4.))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    start=time.monotonic()
    x, error, meta = extract()
    d=evaluate(x,error,meta)
    d.update(seconds=time.monotonic()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             donor=C.X_SHA,cuda_initialized=torch.cuda.is_initialized())
    print(json.dumps(d,allow_nan=False))
