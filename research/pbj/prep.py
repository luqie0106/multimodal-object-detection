"""PBJ-X0 CPU preparation: exact R20 W0, real native lineage, E05 counterfactual targets."""
import gzip
import hashlib
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path.cwd().resolve()
JOB = Path(os.environ.get("PBJ_OUT", ROOT / "runs/research/pbj-x0-20261217a"))
R20 = ROOT / 'runs/research/r20-lgf-20261215a'
INVARIANTS = {
    'runs/research/c3r-20261214a/A.json': '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665',
    'runs/research/c3r-20261214a/B.json': '3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a',
    'runs/val/mmd-r4a-scene-reviewed.json': '2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
    'runs/research/r20-lgf-20261215a/results/Bfolds.json': 'a57832845eb45d60868bec1efcfe13a27fc0d21717642052e63af5c04c2388d6',
    'runs/research/r20-lgf-20261215a/src/single.py': '46481b697bce31316ec2984a5a7f6d3a6c4710091cdf4e118bff45d3dc10c66d',
    'runs/research/r20-lgf-20261215a/src/clusters.py': '8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f',
    'runs/research/r19-lf-e0-20261215a/inputs/B.json': '75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc',
    'runs/research/r20-lgf-20261215a/R/B.json.gz': 'a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7',
    'runs/research/r20-lgf-20261215a/D/B.json.gz': '51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0',
}
RULE = '.r45-envs/ltdetr/lib/python3.10/site-packages/lightly_train'
WEIGHT = ROOT/'weights/pretrained/ltdetr/dinov3_convnext_large_ltdetr_coco_251218_03fe6750.pt'
WEIGHT_SHA = '03fe6750392daf3ecd32bbab3f144bd5c4d6cdc8bd75635f9e1c5e296e7dd8b0'
OLD = 43.301305651336754
STRIDE = 8
NFEAT = 384
OUT = 20  # 10 incoming gains + their swapped directional harm


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1<<20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def dump(name, value):
    tmp = JOB/(name+'.tmp')
    with gzip.open(tmp,'wb',compresslevel=1) as f:
        pickle.dump(value,f,protocol=5)
    tmp.replace(JOB/name)


def load(name):
    with gzip.open(JOB/name,'rb') as f:
        return pickle.load(f)


def rois_module():
    # Legacy official imports only on model/candidate execution hosts.
    sys.path.extend([str(ROOT), str(R20/'src')])
    from e05_competition_eval import Box, IOU_THRESHOLDS, score_competition, iou, top_predictions
    import clusters as c
    from r9_cpu.d2_rt_duplicates_lib import nms
    return c, nms, Box, IOU_THRESHOLDS, score_competition, iou, top_predictions


def masks_core(arr, order, thresholds):
    nr, ng = arr.shape
    winners = np.full((len(thresholds), nr), -1, np.int16)
    for k, cut in enumerate(thresholds):
        seen = np.zeros(ng, dtype=np.bool_)
        for r in range(nr):
            for j in order[r]:
                if arr[r, j] < cut:
                    break
                if not seen[j]:
                    winners[k, r] = j
                    seen[j] = True
                    break
    return winners


def maskset(w, n):
    out = np.zeros((w.shape[0],n), bool)
    for t,row in enumerate(w):
        out[t,row[row>=0]] = True
    return out


def _distinguish(pred, truth, iou, Box, thresholds, counterfactual):
    # Real exact E05 per-image per-class greedy matching. Cross-image rankings
    # cannot change a matching (GT sets are disjoint); AP is separately scored.
    matrix = np.asarray([[iou(b.xyxy, g.xyxy) for g in truth] for b in pred],
                        dtype=float).reshape(len(pred), len(truth))
    idx = np.argsort(-matrix, axis=1, kind='stable')
    old = masks_jit(matrix,idx,thresholds)
    old_matched = maskset(old,len(truth))
    all_target = {}
    for row,(new, _) in counterfactual.items():
        p = np.asarray([iou(new.xyxy,g.xyxy) for g in truth])
        old_vector, old_order = matrix[row].copy(),idx[row].copy()
        if not len(p) or np.array_equal(p[:,None]>=thresholds,old_vector[:,None]>=thresholds) and np.array_equal(np.argsort(-p,kind='stable'),old_order):
            all_target[row]=(np.zeros((2,10),np.uint8),np.stack([old[:,row]>=0]*2))
            continue
        matrix[row] = p
        idx[row] = np.argsort(-p,kind='stable')
        new_w = masks_jit(matrix,idx,thresholds)
        new_matched = maskset(new_w,len(truth))
        changed = np.stack([np.sum(new_matched&~old_matched,axis=1), np.sum(old_matched&~new_matched,axis=1)]).astype(np.uint8)
        # Changing one detection's preferences admits at most one displacement
        # chain and its terminal image/threshold target may move in each direction.
        check(int(changed.max())<=1,'single-action greedy displacement invariant')
        matrix[row], idx[row] = old_vector, old_order
        all_target[row]=(changed,np.stack([new_w[:,row]>=0,old[:,row]>=0]))
    return old, all_target


def upper_native(raw, nms):
    native = nms([b for b in raw if b.confidence >= .001],.7)
    idx = {id(b):i for i,b in enumerate(raw)}
    clipped = lambda box: tuple(max(0.,min(1.,v)) for v in box.xyxy)
    ident = {(b.category,b.confidence*4,*clipped(b)):(idx[id(b)],b) for b in native}
    check(len(ident) == len(native) and all(id(b) in idx for b in native),'D_A pre-NMS original row lineage')
    return native,ident


def prepare():
    for p, v in INVARIANTS.items():
        check(sha(ROOT/p)==v,'changed authorized B700 input: '+p)
    c,nms,Box,ts, score,iou,top = rois_module()
    paths = [c.FA['B'], c.DIR/'R/B.json.gz', c.DIR/'D/B.json.gz']
    api = {'annotation': c.SPLITS['B'], 'folds': c.DIR/'results/Bfolds.json'}
    a_data,b_data = [read(c.SPLITS[k])['images'] for k in ('A','B')]
    stems,truth,dims = c.annotation('B')
    check(len(stems)==len(a_data)==700 and sum(map(len,truth.values()))==5296, 'official B700 size')
    index = {Path(r['file_name']).stem:r['file_name'] for r in b_data}
    check(list(index)==stems and len(index)==700 and all(Path(f).name==f for f in index.values()),'B700 ordered names')
    scene = read(c.SCENES)['scene_groups']
    groups = {s:scene[s] for s in stems}
    check(len(set(groups.values()))==290 and not set(groups.values()) & {scene[Path(x['file_name']).stem] for x in a_data}, 'genuine parent scene isolation')
    folds, gs, _, _ = c.partition(stems,truth,'B')
    check(folds==read(api['folds']) and groups==gs, 'exact original scene folds')
    streams = []
    for p in paths:
        doc = c.load(p)
        raw = c.E.unpack(doc.get('rows',doc))
        check(set(raw)==set(stems),'raw 3-family identity')
        streams.append(raw)
    w0, pairs, y, single, by_image = {},[],[],[],{}
    wbf_error=0
    for row_image,s in enumerate(stems):
        d, ids=upper_native(streams[2][s],nms)
        rows=[nms([b for b in bank[s] if b.confidence>=.001],.7) for bank in streams[:2]]+[d]
        out, origins, err = c.trace(rows,[2,4,4],verify=True)
        wbf_error=max(wbf_error,err)
        ref=out[:100]
        check(ref==top(ref),'lock official valid output sequence')
        w0[s]=ref
        keep=[]; cf={}
        for j,(b,mem) in enumerate(zip(ref,origins[:100])):
            if len(mem)<2: continue
            opts=[]
            for a in mem[mem[:,3]==2]:
                key=(int(a[0]),float(a[1]),*tuple(a[4:]))
                check(key in ids, 'unresolved WBF member pre-NMS identity')
                pre, native = ids[key]
                opts.append((-float(a[1]),pre,a,native))
            if not opts: continue
            _,pre,a,native = min(opts,key=lambda x:(x[0],x[1]))
            aa=tuple(float(v) for v in a[4:])
            old_b=tuple(min(1.,max(0.,v)) for v in b.xyxy)
            if aa==old_b: continue
            check(native.category==b.category and 0<=aa[0]<aa[2]<=1 and 0<=aa[1]<aa[3]<=1,'native seat category/bounds')
            if min(aa[2],old_b[2]) <= max(aa[0],old_b[0]) or min(aa[3],old_b[3]) <= max(aa[1],old_b[1]):continue
            alternative = c.box_at(b,aa)
            check(alternative.confidence==b.confidence and alternative.category==b.category,'frozen S0/score/seat')
            # Both geometries evaluated at exact E05 float values; roundoff
            # clipping to real image is applied only to poolable feature areas.
            keep.append((j,row_image,pre,b.category,aa,old_b))
            cf[j]=(alternative,len(mem))
        target={}
        for cls in set(b.category for b in ref):
            ix=[j for j,b in enumerate(ref) if b.category==cls]
            rf=[ref[j] for j in ix]
            tr=[g for g in truth[s] if g.category==cls]
            cand={i:cf[j] for i,j in enumerate(ix) if j in cf}
            _, t = _distinguish(rf,tr,iou,Box,np.asarray(ts),cand)
            target.update({ix[i]:v for i,v in t.items()})
        r = []
        for j,si,pre,cls,a,b in keep:
            vv,f=target[j]
            r.append(len(pairs))
            alt,m=cf[j]
            pairs.append(dict(image=si,row=j,native_pre_nms_row=pre,cls=cls,
                              a=a,b=b,alt=alt,wbf_members=m,visibility='legal'))
            y.append(vv);single.append(f)
        by_image[s] = r
        if row_image%100==0: print('W0 identity',row_image+1, 'pairs',len(pairs),flush=True)
    full=score(truth,w0)
    exact=read(R20/'results/D1_W0.json')['ap']
    actual=100*np.asarray([full['mAP50-95'],*full['by_iou'].values()])
    check(np.array_equal(actual,np.asarray(exact)) or (np.abs(actual-exact).max()<=1e-10),
          f'full ten-bin R20 W0 replay drift {actual.tolist()}')
    yy=np.asarray(y)
    foldvec=np.asarray([folds[stems[p['image']]] for p in pairs])
    supports={str(i):dict(seats=int((foldvec==i).sum()),gains=int(yy[foldvec==i,0].any(1).sum()),harms=int(yy[foldvec==i,1].any(1).sum())) for i in range(5)}
    write(JOB/'prep.json',dict(inputs=INVARIANTS,fold_support=supports,w0_ap=full,
                              stems=len(stems),scenes=len(set(groups.values())),targets=sum(map(len,truth.values())),
                              wbf_replay_error=wbf_error,eligible_pairs=len(pairs),total_seats=sum(map(len,w0.values())),
                              support_pass=all(v['gains'] and v['harms'] for v in supports.values())))
    dump('prep.pkl.gz',dict(ref=w0,truth=truth,stems=stems,dims=dims,groups=groups,folds=folds,
                            pairs=pairs,by_image=by_image,labels=yy,single=np.asarray(single,np.uint8)))
    # GPU input contains only unlabeled identity/coordinates/shape in original order.
    write(JOB/'extract-geometry.json', [dict(stem=s, filename=index[s],wh=dims[s],
          ids=by_image[s],a=[pairs[i]['a'] for i in by_image[s]],b=[pairs[i]['b'] for i in by_image[s]]) for s in stems])
    print('PBJ real W0', actual.tolist(), 'supports',supports,flush=True)


def synthetic():
    matrix=np.asarray([[.8,.1],[.801,.75],[.2,.7]])
    order=np.argsort(-matrix,axis=1,kind='stable')
    thresholds=np.asarray([.5,.75,.8,.81])
    expect=np.asarray([[0,1,-1],[0,1,-1],[0,-1,-1],[-1,-1,-1]])
    check(np.array_equal(masks_jit(matrix,order,thresholds),expect), 'E05 exact >=/greedy label fixture')
    new=matrix.copy();new[0]=[.6,.9]
    mw=masks_jit(new,np.argsort(-new,axis=1,kind='stable'),thresholds)
    check(mw[:3,:].tolist()==[[1,0,-1],[1,0,-1],[1,0,-1]],'displacement chain fixture')
    print('PASS: deterministic >= thresholds and official same-class reassignment chain')


if __name__=='__main__':
    from numba import njit
    masks_jit=njit(cache=True)(masks_core)
    globals()['masks_jit']=masks_jit
    if sys.argv[1:] == ['synthetic']:
        synthetic()
    elif not sys.argv[1:]:
        prepare()
    else:
        raise ValueError(sys.argv)
