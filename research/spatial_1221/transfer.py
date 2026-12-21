"""Frozen COCO features on *labelled Train1400 chips*, not a detector evaluation."""
import json
import os
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path.home() / 'projects/mmd'
R = ROOT / 'runs/research'
sys.path.insert(1, str(R/'astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
sys.path.insert(1, str(R/'astra-profile-20261221a/source'))
import census
import detector

SIDE = 64


def chip(image, box):
    # A fixed margin. Coordinates are normalized; IR need not share pixel pitch.
    x, y, w, h = box
    xx = (x + ((np.arange(SIDE)+.5)/SIDE-.5)*1.25*w)*image.shape[1]-.5
    yy = (y + ((np.arange(SIDE)+.5)/SIDE-.5)*1.25*h)*image.shape[0]-.5
    return cv2.remap(image, *np.meshgrid(xx.astype('f'), yy.astype('f')),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def modalities(row):
    path = ROOT/'datasets/Train2000'
    p = Path(row['file_name'])
    rgb = cv2.imread(str(path/'visible'/p), cv2.IMREAD_COLOR)
    ir_path, = (path/'infrared').glob(p.stem+'.*')
    ir = cv2.imread(str(ir_path), cv2.IMREAD_UNCHANGED)
    if ir.ndim == 3:
        ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    assert rgb.shape[:2] == (row['height'],row['width']) and ir.ndim==2
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    def scale(a):
        lo, hi = np.percentile(a[::4,::4],[1,99])
        if hi<=lo:
            raise ValueError('no robust contrast: check sensor')
        return np.clip((a.astype('f')-lo)*(255./(hi-lo)),0,255).astype('uint8')
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), scale(gray), scale(ir)


@torch.no_grad()
def encode(backbone, chips):
    x = torch.from_numpy(np.stack(chips)).permute(0,3,1,2).float()/255.
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    feat = backbone(x).mean((2,3))
    assert torch.isfinite(feat).all()
    return feat.numpy()


def build():
    from tx_probe import C
    data = C.fit_source().data()
    splits = {k:{Path(x['file_name']).stem for x in census.load(k)['images']} for k in 'AB'}
    scenes = census.load('S')['scene_groups']
    assert not ({scenes[s] for s in splits['A']} & {scenes[s] for s in splits['B']})
    assert set.union(*splits.values()) == {Path(x['file_name']).stem for x,_ in data}
    reader = detector.Profiles(R/'astra-profile-cpu-20261221a/73cbd019.pth')
    body = reader.base.backbone.body
    backbone = torch.nn.Sequential(body.conv1,body.bn1,body.relu,body.maxpool,
                                   body.layer1,body.layer2,body.layer3).eval()
    # Keep only image, annotation position, and view in TX-local memory.
    rows, images, features = [], [], []
    for im, gt in data:
        stem = Path(im['file_name']).stem
        sensors = modalities(im)
        for j, (cls,*b) in enumerate(gt):
            rows.append((im['id'], j, cls, int(stem in splits['B'])))
            for a in sensors:
                patch = chip(a,b)
                images.append(patch if patch.ndim==3 else np.repeat(patch[...,None],3,axis=2))
            if len(images)>=48:
                features.append(encode(backbone,images))
                images.clear()
    if images:
        features.append(encode(backbone,images))
    return np.asarray(rows), np.concatenate(features).reshape(len(rows),3,-1)


def affinities(rows, features):
    # Cross-fold nearest examples, centre only by the opposite (gallery) fold.
    out = np.empty((len(rows),3,12), dtype='f')
    for fold in (0,1):
        dst = np.flatnonzero(rows[:,3]==fold)
        src = np.flatnonzero(rows[:,3]!=fold)
        for view in range(3):
            a = features[:,view]
            u = F.normalize(torch.from_numpy(a-a[src].mean(0)),dim=1).numpy()
            for cl in range(12):
                gallery = src[rows[src,2]==cl]
                assert len(gallery)>=3
                sim = u[dst] @ u[gallery].T
                out[dst,view,cl] = np.partition(sim,-3,axis=1)[:,-3:].mean(1)
    return out


def compare(rows, a):
    families = {'RGB':a[:,0], 'RGB+gray':a[:,0]+a[:,1], 'RGB+IR':a[:,0]+a[:,2],
                'IR':a[:,2], 'gray':a[:,1]}
    out = {}
    for fold in (0,1):
        d = rows[:,3]==fold
        y = rows[d,2]
        ref = families['RGB'][d].argmax(1)==y
        out['AB'[fold]] = {}
        for name, sim in families.items():
            ok = sim[d].argmax(1)==y
            rates = [float(ok[y==k].mean()) for k in range(12)]
            out['AB'[fold]][name] = dict(n=len(y), top1=int(ok.sum()), macro=float(np.mean(rates)),
                by_class=rates, gain=int((ok&~ref).sum()), lost=int((~ok&ref).sum()))
    return out


if __name__=='__main__':
    assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and Path.cwd()==ROOT
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start=time.monotonic()
    rows, feat=build()
    a=affinities(rows,feat)
    with Path(__file__).with_name('train.private.npz').open('xb') as f:
        np.savez(f, rows=rows, affinity=a)
    result=compare(rows,a)
    result.update(seconds=time.monotonic()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  donor=detector.DONOR, cuda_initialized=torch.cuda.is_initialized())
    print(json.dumps(result,allow_nan=False))
