"""Small, single-threaded Mac falsification. Two fixed readouts, no view merging."""
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time
import zipfile
from collections import defaultdict
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
from e05_competition_eval import Box, CLASSES, IOU_THRESHOLDS, iou, score_competition, top_predictions
from density import maps, source_view, restore

W,H = 1024,576
MODES = ('uniform','edge','center','shift')
COCO = {0:0,1:5,2:6,8:1}
SEED = 121718


@torch.inference_mode()
def raw(model,im):
    x = torch.from_numpy(im.transpose(2,0,1).copy()).float().unsqueeze(0)/255
    return non_max_suppression(model(x),.001,.70,nc=len(model.names),max_det=100)[0].numpy()


def decode(rows,cat):
    out = []
    for l,t,r,b,p,c in rows:
        if int(c) in cat:
            out.append(Box(cat[int(c)],((l+r)/2/W,(t+b)/2/H,(r-l)/W,(b-t)/H),p))
    return top_predictions(out)


def hits(gt,pred):
    out = np.zeros((len(gt),len(IOU_THRESHOLDS)),bool)
    for j,t in enumerate(IOU_THRESHOLDS):
        for b in pred:
            eligible = [(iou(b.xyxy,a.xyxy),-i) for i,a in enumerate(gt)
                        if not out[i,j] and b.category==a.category]
            overlap,neg = max(eligible,default=(0,0))
            if overlap>=t:
                out[-neg,j] = True
    return out


def evaluate(truth,predictions,cat,scene):
    result = {}
    keys = list(truth)
    group = np.array([scene[k] for k in keys])
    small = np.array([min(a.xywh[2]*W,a.xywh[3]*H)<32 for k in keys for a in truth[k]],bool)
    for mode,outputs in predictions.items():
        ap = score_competition(truth,outputs)['per_class']
        values = {CLASSES[c]:ap[CLASSES[c]]['AP50-95'] for c in cat.values()}
        rows = [hits(truth[k],outputs[k]) for k in keys]
        h = np.concatenate(rows)
        counts = np.array([v.sum() for v in rows])
        if mode=='uniform':
            base,ref = h,counts
        delta = counts-ref
        nz = [int(delta[group==g].sum()) for g in set(group)]
        result[mode] = dict(ap_by_class=values,macro=float(np.mean(list(values.values()))),
                            tp=h.sum(0).tolist(),rescue=int((h&~base).sum()),damage=int((base&~h).sum()),
                            small_net=int(h[small].sum())-int(base[small].sum()),
                            strict_net=int(h[:,-2:].sum())-int(base[:,-2:].sum()),
                            scenes_plus=sum(v>0 for v in nz),scenes_minus=sum(v<0 for v in nz))
    return dict(gt=len(small),small=int(small.sum()),arms=result)


def run(weight,cat,images,z,anns,scene):
    model = YOLO(weight).model.cpu().float().eval()
    for i,j in cat.items():
        assert model.names[i] == CLASSES[j]
    truth = {}
    predictions = {m:{} for m in MODES}
    ratios = defaultdict(list)
    empty = 0
    for im in images:
        idx = im['id']
        buf = z.read('visible/'+im['file_name'])
        rgb = cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
        assert rgb.shape[:2]==(1080,1920)
        # First pass is the only guide. No GT, filenames or scene IDs used for routing.
        flat = maps(np.empty((0,6)),W,H,'uniform')
        guide = restore(raw(model,source_view(rgb,flat)),flat)
        empty += int(not (guide[:,4]>=.10).any())
        axes = {m:maps(guide,W,H,m) for m in MODES}
        for m,xy in axes.items():
            rows = guide if m=='uniform' else restore(raw(model,source_view(rgb,xy)),xy)
            predictions[m][idx] = decode(rows,cat)
        # Audit only after all four predictions. No GT ever enters the warp.
        truth[idx] = []
        for a in anns[idx]:
            if a['category_id'] not in cat.values():
                continue
            x,y,w,h = a['bbox']
            truth[idx].append(Box(a['category_id'],((x+w/2)/1920,(y+h/2)/1080,w/1920,h/1080)))
            sides = np.array([x,y,x+w,y+h])*W/1920
            if min(sides)<0 or sides[2]>W or sides[3]>H:
                continue
            for m,xy in axes.items():
                # Average local density over an 8px band centered on a real GT side.
                for j,f in enumerate(xy):
                    for u in sides[[j,j+2]]:
                        a0,b0 = max(0,u-4),min(len(f)-1,u+4)
                        ratios[m].append(float(np.diff(np.interp([a0,b0],np.arange(len(f)),f))[0]/(b0-a0)))
    report = evaluate(truth,predictions,cat,scene)
    report.update(weights=hashlib.sha256(weight.read_bytes()).hexdigest(),no_guide=empty,
                  edges=len(ratios['uniform']),mean_density={m:float(np.mean(v)) for m,v in ratios.items()},
                  fraction_enlarged={m:float((np.array(v)>1.05).mean()) for m,v in ratios.items()})
    return report


def main(root,ann,manifest,archive):
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    doc = json.loads(ann.read_text())
    names = set(manifest.read_text().splitlines())
    imgs = [i for i in doc['images'] if Path(i['file_name']).stem in names]
    ids = {i['id'] for i in imgs}
    sub = dict(doc,images=imgs,annotations=[a for a in doc['annotations'] if a['image_id'] in ids])
    digest = hashlib.sha256((json.dumps(sub,indent=2)+'\n').encode()).hexdigest()
    assert digest=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    groups = json.loads((root/'runs/val/mmd-r4a-scene-reviewed.json').read_text())['scene_groups']
    scene = {i['id']:groups[Path(i['file_name']).stem] for i in imgs}
    anns = defaultdict(list)
    for a in sub['annotations']:
        anns[a['image_id']].append(a)
    pool = [i for i in imgs if (i['width'],i['height'])==(1920,1080)]
    images = random.Random(SEED).sample(pool,80)
    result = dict(seed=SEED,eligible=len(pool),sample=len(images),scenes=len({scene[i['id']] for i in images}))
    with zipfile.ZipFile(archive) as z:
        for name,weight,cat in [
            ('coco_only',root/'weights/pretrained/yolo11s.pt',COCO),
            ('train1400',root/'runs/rgbdt/mmd-r3-r0-rgb-1024-b4-150ep-seed0/weights/best.pt',dict(enumerate(range(12))))]:
            result[name] = run(weight,cat,images,z,anns,scene)
            print(name,'done',file=sys.stderr,flush=True)
    result.update(wall_s=time.monotonic()-start,cpu_s=time.process_time(),mac_peak_MiB=resource.getrusage(0).ru_maxrss/2**20)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
