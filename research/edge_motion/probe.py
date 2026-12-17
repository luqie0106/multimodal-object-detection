"""CPU-only diagnostic on A700. Does a frozen detector track local edge motion?
No saved images, detections, trained parameters or evaluation-set inputs.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time
import zipfile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
from split import get_a

W,H = 1024,576
SIZE = np.array([W,H,W,H])
SEED = 121712
AMP = 4.
PERIOD = 128.


def field(x, kind, signs):
    if kind == 'wave':
        return signs*AMP*np.sin(2*np.pi*x/PERIOD)
    return signs*AMP/np.sqrt(2.)


def render(im, kind, signs):
    # Invert continuous forward edge coordinates at destination pixel centers.
    def inverse(n,s):
        u = np.arange(n,dtype=np.float64)+.5
        v = u.copy()
        for _ in range(10):
            v = u-field(v,kind,s)
        assert np.max(abs(v+field(v,kind,s)-u)) < 1e-5
        return (v-.5).astype(np.float32)
    mx,my = np.meshgrid(inverse(W,signs[0]),inverse(H,signs[1]))
    return cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)


def iou(a,b):
    d = np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])
    area = lambda q: np.prod(q[:,2:]-q[:,:2],1)
    inter = np.prod(np.maximum(d,0),2)
    return inter/(area(a)[:,None]+area(b)-inter+1e-10)


@torch.inference_mode()
def predict(model,im,g,c):
    x = torch.from_numpy(im.transpose(2,0,1).copy()).float().unsqueeze(0)/255
    pred = non_max_suppression(model(x),.001,.70,nc=12,max_det=100)[0].numpy()
    ov = iou(g,pred[:,:4])
    valid = (ov>=.50)&(c[:,None]==pred[:,5])
    r,j = linear_sum_assignment(np.where(valid,1000+ov,0),maximize=True)
    ok = valid[r,j]
    b = np.full_like(g,np.nan)
    b[r[ok]] = pred[j[ok],:4]
    return b


def summarize(items):
    # Each row corresponds to one GT common to all five views.
    g,p,t,w,dt,dw = map(np.stack,zip(*items))
    def stats(y,d):
        return dict(gain=float((y*d).sum()/(d*d).sum()),
                    mae_px=float(abs(y-d).mean()),
                    sign_agreement=float(((y*d)[abs(d)>=2]>0).mean()),
                    n_ge2=int((abs(d)>=2).sum()))
    def span(q):
        return q[:,2:]-q[:,:2]
    # Counterfactual: all four boundaries follow only their object's midpoint.
    dc = field((g[:,:2]+g[:,2:])/2,'wave',dt[:,:2]/(AMP/np.sqrt(2)))
    center = np.tile(dc,(1,2))
    follow = abs(w-dw).mean(1)
    rigid = abs(w-center).mean(1)
    init = iou(g,p).diagonal()
    return dict(n=len(g),translation=stats(t,dt),wave=stats(w,dw),
                wave_span=stats(span(w),span(dw)),
                center_only_mae=float(rigid.mean()),closer_to_edge=int(sum(follow<rigid)),
                closer_to_center=int(sum(follow>rigid)),clean_ge90=int(sum(init>=.9)),
                clean_lt90=int(sum(init<.9)),median_span_error=float(np.median(abs(span(w)-span(dw)))),
                # Equal object weights, not independent edge samples.
                avg_pair_abs_response_error=float(follow.mean()))


def main(root,annotations,manifest,archive):
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    doc,key = get_a(annotations,root/'runs/val/mmd-r4a-scene-reviewed.json',manifest)
    weights = root/'runs/rgbdt/mmd-r3-r0-rgb-1024-b4-150ep-seed0/weights/best.pt'
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert sha == '3200a1eb127fbd79e072ae93ddc14bbe7a70ae5d73b2211acda73732927a969d'
    model = YOLO(weights).model.cpu().float().eval()
    assert [model.names[i] for i in range(12)] == [v['name'] for v in sorted(doc['categories'],key=lambda v:v['id'])]
    boxes,by_scene = defaultdict(list),defaultdict(list)
    for a in doc['annotations']:
        boxes[a['image_id']].append(a)
    for im in doc['images']:
        if len(boxes[im['id']])>=3:
            by_scene[key[im['id']]].append(im)
    rng = random.Random(SEED)
    images = [rng.choice(by_scene[k]) for k in rng.sample(sorted(by_scene),64)]
    ledger = np.zeros(8,int)
    records = []
    with zipfile.ZipFile(archive) as z:
        for im in images:
            arr = cv2.imdecode(np.frombuffer(z.read('visible/'+im['file_name']),np.uint8),cv2.IMREAD_COLOR)
            h,u = arr.shape[:2]
            assert (u,h)==(im['width'],im['height']) and u*H==h*W
            rgb = cv2.resize(arr[:,:,::-1],(W,H),interpolation=cv2.INTER_LINEAR)
            anns = boxes[im['id']]
            g = np.array([a['bbox'] for a in anns],float)*SIZE/[u,h,u,h]
            g[:,2:] += g[:,:2]
            valid = (g[:,:2]>=8).all(1)&(g[:,2:]<=SIZE[2:]-8).all(1)
            g = g[valid]
            c = np.array([a['category_id'] for a in anns])[valid]
            signs = np.tile(rng.choices([-1,1],k=2),2)
            p = predict(model,rgb,g,c)
            ok = np.isfinite(p[:,0])
            ledger[:3] += [len(anns),len(g),int(ok.sum())]
            results = []
            for k,kind in enumerate(['translate','wave']):
                d = field(g,kind,signs)+np.zeros_like(g)
                plus,minus = [predict(model,render(rgb,kind,s*signs),g+s*d,c) for s in [1,-1]]
                response = (plus-minus)/2
                both = np.isfinite(response[:,0])
                ledger[3+2*k:5+2*k] += [int(both.sum()),int((ok&both).sum())]
                results.append((response,d))
            (t,dt),(w,dw) = results
            use = ok&np.isfinite(t[:,0])&np.isfinite(w[:,0])
            ledger[7] += int(use.any())
            records.append(list(zip(g[use],p[use],t[use],w[use],dt[use],dw[use])))
    all_rows = sum(records,[])
    groups = [summarize(rows) for rows in records if rows]
    result = dict(seed=SEED,weights=sha,eligible_scenes=len(by_scene),sample_scenes=len(images),
                  counts=dict(zip(['gt','interior','clean','translation_pair','clean_translation',
                                   'wave_pair','clean_wave','common_scenes'],ledger.tolist())),
                  common=summarize(all_rows),
                  scene_mean={k:float(np.mean([s[k]['gain'] for s in groups])) for k in ['translation','wave']},
                  scenes_wave_below_translation=sum(s['wave']['gain']<s['translation']['gain'] for s in groups),
                  wall_s=time.monotonic()-start,cpu_s=time.process_time(),mac_peak_MiB=resource.getrusage(0).ru_maxrss/2**20)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
