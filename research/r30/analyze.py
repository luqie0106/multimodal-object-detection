"""Bounded CPU-only R30 data diagnostics. No detector imports or prediction edits."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import traceback
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car', 'ball', 'light', 'garbage can', 'uav', 'tricycle']


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def metadata(cfg):
    m = load(ROOT / cfg['inputs']['manifest'])
    ids = m['train'] + m['holdout']
    assert len(m['train']) == 1400 and len(m['holdout']) == 600 and len(set(ids)) == 2000
    labels, rows, hashes = {}, [], {}
    for stem in ids:
        path = ROOT / cfg['inputs']['labels'] / (stem + '.txt')
        hashes[stem] = digest(path)
        arr = np.array([list(map(float, s.split())) for s in path.read_text().splitlines() if s.strip()]).reshape(-1, 5)
        assert np.isfinite(arr).all() and np.all(arr[:, 0] == arr[:, 0].astype(int))
        assert np.all((arr[:, 0] >= 0) & (arr[:, 0] < 12)) and np.all(arr[:, 3:5] > 0)
        labels[stem] = arr
        w, h = m['dims'][stem]
        for j, (c, x, y, bw, bh) in enumerate(arr):
            side = (bw * w * bh * h) ** .5
            rows.append(dict(stem=stem, j=j, category=int(c), scene=m['scenes'][stem],
                             split='train' if stem in m['train'] else 'holdout',
                             width=bw*w, height=bh*h, band='small' if side < 32 else 'medium' if side < 96 else 'large'))
    truth = load(ROOT / cfg['inputs']['truth'])
    truth = truth.get('truth', truth)
    assert set(truth) == set(m['holdout'])
    for stem in m['holdout']:
        assert np.array_equal(labels[stem], np.array(truth[stem])[:, :5]), stem
    return m, labels, rows, hashes


def summary(ids, rows, m):
    ids = set(ids)
    rr = [r for r in rows if r['stem'] in ids]
    sc = Counter(m['scenes'][s] for s in ids)
    classes = []
    for c, name in enumerate(CLASSES):
        cr = [r for r in rr if r['category'] == c]
        scenes = Counter(r['scene'] for r in cr)
        n = len(cr)
        classes.append(dict(category=c, name=name, objects=n, images=len({r['stem'] for r in cr}),
                            scenes=len(scenes), scene_effective_count=n*n/sum(v*v for v in scenes.values()) if n else 0,
                            largest_scene_object_fraction=max(scenes.values())/n if n else 0,
                            bands=dict(Counter(r['band'] for r in cr))))
    return dict(images=len(ids), objects=len(rr), scenes=len(sc),
                image_weighted_effective_scenes=len(ids)**2/sum(v*v for v in sc.values()),
                largest_scene_images=max(sc.values()), resolutions=dict(Counter('x'.join(map(str,m['dims'][s])) for s in ids)),
                bands=dict(Counter(r['band'] for r in rr)), classes=classes)


def e01(cfg, out, m, labels, rows, hashes):
    train_scenes = {m['scenes'][s] for s in m['train']}
    novel = [s for s in m['holdout'] if m['scenes'][s] not in train_scenes]
    shared = [s for s in m['holdout'] if m['scenes'][s] in train_scenes]
    groups = {'train1400':m['train'], 'h600':m['holdout'], 'train2000':m['train']+m['holdout'], 'h_novel':novel, 'h_shared':shared}
    result = {k:summary(ids, rows,m) for k,ids in groups.items()}
    result['per_class_new_scenes'] = []
    for c in range(12):
        tr = {r['scene'] for r in rows if r['category']==c and r['split']=='train'}
        ho = {r['scene'] for r in rows if r['category']==c and r['split']=='holdout'}
        result['per_class_new_scenes'].append(dict(name=CLASSES[c], new_class_scenes=len(ho-tr),
            objects_in_new_class_scenes=sum(r['category']==c and r['split']=='holdout' and r['scene'] not in tr for r in rows)))
    old = load(ROOT/cfg['inputs']['objects'])
    assert len(old)==4028
    byid={(r['stem'],r['j']):r for r in rows if r['split']=='holdout'}
    assert set(byid)=={(r['stem'],r['j']) for r in old}
    for r in old:
        q=byid[(r['stem'],r['j'])]
        assert q['category']==r['category'] and np.allclose([q['width'],q['height']],r['wh'])
    result['reused_r29_coverage'] = {}
    for k, ids in groups.items():
        if k not in ('h600','h_novel','h_shared'): continue
        ids=set(ids)
        rr=[r for r in old if r['stem'] in ids]
        result['reused_r29_coverage'][k] = {'gt':len(rr), **{name:[sum(r[name]>=t for r in rr) for t in (.5,.75,.9,.95)] for name in ('q_base','q_parent','q_union')}}
    result['annotation_contract'] = {'h600_original_truth_exact':True, 'all_gt':len(rows), 'label_hashes_sha256':sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()}
    dump(out/'summary.json',result)
    dump(out/'label_hashes.json',hashes)
    return result


def e02(cfg, out, m, labels, rows, hashes):
    ids=np.array(sorted(m['train']+m['holdout']))
    scenes=np.array([m['scenes'][s] for s in ids])
    folds=[]
    for i, (a,b) in enumerate(GroupKFold(5).split(ids,groups=scenes)):
        folds.append({'fold':i,'training':ids[a].tolist(),'evaluation':ids[b].tolist()})
    selected=folds[0]
    available=set(selected['training'])
    unique=sorted({m['scenes'][s] for s in available},key=lambda s:sha256(('R30-nested-30:'+s).encode()).hexdigest())
    target=round(len(available)*.7)
    nested=[]
    for scene in unique:
        if len(nested)>=target: break
        nested.extend(sorted(s for s in available if m['scenes'][s]==scene))
    assert not ({m['scenes'][s] for s in selected['training']} & {m['scenes'][s] for s in selected['evaluation']})
    result={'rule':'GroupKFold5 sorted IDs, fold0 fixed; nested scenes SHA order until >=70% train images, no performance selection',
            'folds':[{'fold':f['fold'],'train':summary(f['training'],rows,m),'eval':summary(f['evaluation'],rows,m)} for f in folds],
            'nested_train':summary(nested,rows,m),'full_train':summary(selected['training'],rows,m),
            'eval':summary(selected['evaluation'],rows,m),
            'limitations':['Historical research non-blind; parent must restart external initialization, no Train1400 MMD warm start',
                           'Exact 1120/1600 counts are not forced across scene boundaries; rare-class balance is diagnosed, not searched']}
    dump(out/'summary.json',result)
    dump(out/'split_proposal.json',{'all_folds':folds,'selected_fold':0,'nested_train':nested,'training':selected['training'],'evaluation':selected['evaluation']})
    return result


def e03(cfg, out, m, labels, rows, hashes):
    frac=cfg['crop']['fraction']; counts=Counter(); per=[]
    for stem in m['train']:
        w,h=m['dims'][stem]; cw,ch=int(np.ceil(w*frac)),int(np.ceil(h*frac))
        a=labels[stem]; xy=a[:,1:3]*[w,h]; wh=a[:,3:5]*[w,h]
        lo=np.maximum(xy-wh/2,[0,0]); hi=np.minimum(xy+wh/2,[w,h])
        for wi,(x,y) in enumerate(((0,0),(w-cw,0),(0,h-ch),(w-cw,h-ch))):
            l=np.maximum(lo,[x,y]); u=np.minimum(hi,[x+cw,y+ch]); inter=np.prod(np.maximum(u-l,0),axis=1)
            full=(lo[:,0]>=x-.01)&(lo[:,1]>=y-.01)&(hi[:,0]<=x+cw+.01)&(hi[:,1]<=y+ch+.01)
            part=(inter>1e-9)&~full
            counts.update(windows=1,empty_windows=int(not np.any(inter>0)),windows_with_partial=int(np.any(part)),
                          complete_occurrences=int(full.sum()),partial_occurrences=int(part.sum()),
                          complete_short16=int(np.sum(full & (np.min(wh/[cw,ch]*1024,axis=1)<16))))
            per.append(dict(stem=stem,window=wi,complete=int(full.sum()),partial=int(part.sum())))
    result={'counts':dict(counts),'note':'Occurrences repeat across windows; clipped source GT for crop geometry only. No image/label writes.',
            'decision':'Reject dropping partial objects as background; pinned DEIM coco loader removes iscrowd annotations, not a supported ignore region.'}
    dump(out/'summary.json',result); dump(out/'per_window.json',per)
    return result


def e04(cfg,out,m,labels,rows,hashes):
    images=[]; train=set(m['train']); size=tuple(cfg['quality']['resize'])
    with ZipFile(cfg['inputs']['train_archive']) as z:
        names={Path(n).stem:n for n in z.namelist() if 'visible' in Path(n).parts[:-1] and not n.startswith('__MACOSX/') and Path(n).suffix.lower() in ('.png','.jpg','.jpeg')}
        assert set(m['train']+m['holdout']) <= set(names)
        for stem in m['train']+m['holdout']:
            data=z.read(names[stem])
            with Image.open(io.BytesIO(data)) as im:
                assert list(im.size)==m['dims'][stem]
                ar=np.asarray(im.convert('L').resize(size,Image.Resampling.BILINEAR),dtype=np.float32)
            lap=ar[:-2,1:-1]+ar[2:,1:-1]+ar[1:-1,:-2]+ar[1:-1,2:]-4*ar[1:-1,1:-1]
            images.append(dict(stem=stem,scene=m['scenes'][stem],split='train' if stem in train else 'holdout',
                               resolution='x'.join(map(str,m['dims'][stem])),sha256=sha256(data).hexdigest(),
                               mean=float(ar.mean()),std=float(ar.std()),laplacian_variance=float(lap.var()),
                               dark_lt16_fraction=float(np.mean(ar<16)),bright_gt239_fraction=float(np.mean(ar>239))))
    metrics=cfg['quality']['metrics']; result={}
    rng=np.random.default_rng(cfg['seed'])
    for res in ('all','1920x1080','640x360'):
        rr=[r for r in images if res=='all' or r['resolution']==res]
        section={}
        for split in ('train','holdout'):
            ss=[r for r in rr if r['split']==split]
            section[split]={'images':len(ss),**{k:dict(zip(('p10','p50','p90'),np.quantile([r[k] for r in ss],[.1,.5,.9]).tolist())) for k in metrics}}
        sc=sorted({r['scene'] for r in rr}); index={s:i for i,s in enumerate(sc)}
        sums=np.zeros((len(sc),2,len(metrics))); n=np.zeros((len(sc),2))
        for r in rr:
            i=index[r['scene']]; j=int(r['split']=='holdout'); n[i,j]+=1; sums[i,j]+=[r[k] for k in metrics]
        diffs=[]
        for _ in range(cfg['quality']['bootstrap']):
            ix=rng.integers(0,len(sc),len(sc)); nn=n[ix].sum(axis=0)
            if min(nn)==0: continue
            means=sums[ix].sum(axis=0)/nn[:,None]; diffs.append(means[1]-means[0])
        point=sums.sum(axis=0)/n.sum(axis=0)[:,None]
        section['holdout_minus_train_mean']={k:{'point':float(point[1,j]-point[0,j]),'scene_bootstrap95':np.quantile(np.array(diffs)[:,j],[.025,.975]).tolist()} for j,k in enumerate(metrics)}
        result[res]=section
    result['interpretation']='Fixed common scene resampling preserves shared-scene dependence; small-thumbnail metrics confound content, texture and source. No causal blur or modality quality inference.'
    dump(out/'per_image.json',images); dump(out/'summary.json',result)
    return {'images':len(images),'summary':str(out/'summary.json')}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('experiment',choices=['E01','E02','E03','E04']); args=ap.parse_args()
    cfg=load(ROOT/'research/r30/protocol.json')
    root=ROOT/cfg['output']; root.mkdir(parents=True,exist_ok=True)
    out=root/args.experiment; out.mkdir(exist_ok=False)
    started=perf_counter(); result={'experiment':args.experiment,'started_utc':datetime.now(timezone.utc).isoformat(),
        'argv':sys.argv,'python':sys.executable,'platform':sys.platform,'protocol_sha256':digest(ROOT/'research/r30/protocol.json'),
        'source_sha256':digest(__file__),'input_sha256':{k:digest(ROOT/cfg['inputs'][k]) for k in ('manifest','truth','objects')},
        'device':'cpu','threads':2,'workers':0}
    code=0
    try:
        m,labels,rows,hashes=metadata(cfg)
        answer=globals()[args.experiment.lower()](cfg,out,m,labels,rows,hashes)
        print(json.dumps(answer,ensure_ascii=False,indent=2))
    except Exception:
        code=1; traceback.print_exc()
    finally:
        result.update(exit_code=code,seconds=perf_counter()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024))
        result['outputs']={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        dump(out/'run.json',result); (out/'exit_code.txt').write_text(str(code)+'\n')
    raise SystemExit(code)


if __name__=='__main__':
    main()
