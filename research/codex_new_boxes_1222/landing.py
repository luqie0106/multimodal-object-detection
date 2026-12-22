"""A700 -> disjoint B700, equal foreground quota before vs after COCO regression."""
import copy
import json
from collections import Counter
from common import (D, OUT, ROOT, files, index, labels, E, sha, advance, checkpoint, restore,
                    resources, write, os, time, sys, random, torch, nn, F, np, Path)
from extract import W, d
from region import cachefile, SIZE, disk
from torchvision.ops import box_iou, clip_boxes_to_image, box_convert
from torchvision.models.detection._utils import BoxCoder

sys.path.insert(0,str(ROOT/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
import census as C

A = OUT/'landing'
CODER = BoxCoder((10.,10.,5.,5.))
INPUTS = dict(source=sha(Path(__file__)), common=sha(D/'src/common.py'), donor=d.DONOR,
              folds={k:C.P[k][1] for k in 'ABS'},batch=10,epochs=10)
IOU = np.asarray(E.IOU_THRESHOLDS)


def split():
    # The B and A names are read from the verified manifests. No B box enters fitting.
    a = sorted(Path(r['file_name']).stem for r in C.load('A')['images'])
    b = sorted({p.stem for p in files[:1400]}-set(a))
    scenes = C.load('S')['scene_groups']
    assert len(set(a))==len(b)==700 and not {scenes[s] for s in a}&{scenes[s] for s in b}
    return a,b,scenes


def load(k):
    j = index[k]
    assert j<1400
    row = torch.load(cachefile(j),map_location='cpu',weights_only=True)
    assert row['key']==k
    return row


def assign(row):
    g = labels(files[index[row['key']]])
    p = row['proposal']
    boxes = box_convert(torch.tensor([b.xywh for b in g])*torch.tensor([1024.,576.]*2),'cxcywh','xyxy')
    boxes = clip_boxes_to_image(boxes,SIZE)
    cats = torch.tensor([b.category+1 for b in g])
    overlap,owner = box_iou(p,boxes).max(1)
    dest = clip_boxes_to_image(CODER.decode_single(row['delta'],p),SIZE)
    after = box_iou(dest,boxes)[torch.arange(len(p)),owner]
    ordinary = overlap>=.50
    landing = ordinary.clone()
    affected = 0
    for gt in owner[ordinary].unique():
        pos = torch.where((owner==gt)&ordinary)[0]
        neg = torch.where((owner==gt)&~ordinary)[0]
        union = torch.cat([pos,neg])
        chosen = union[after[union].argsort(descending=True,stable=True)[:len(pos)]]
        landing[pos]=False
        landing[chosen]=True
        affected += int(not ordinary[chosen].all())
    assert torch.equal(owner[ordinary].bincount(minlength=len(g)),owner[landing].bincount(minlength=len(g)))
    y = torch.stack([cats[owner]*mask for mask in (ordinary,landing)])
    stats = Counter(proposals=len(p), positives=int(ordinary.sum()), gt=len(g),
                    gt_positive=len(owner[ordinary].unique()), gt_changed=affected,
                    exchanged=int((landing&~ordinary).sum()))
    for name,mask in [('O',ordinary),('L',landing)]:
        for t in (.50,.75,.85,.90):
            stats[f'{name}_landing_ge_{t}']=int((after[mask]>=t).sum())
    return y,CODER.encode_single(boxes[owner],p),stats


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls = nn.Linear(1024,13)
        self.reg = nn.Linear(1024,4)
        nn.init.normal_(self.cls.weight,std=.01)
        nn.init.zeros_(self.cls.bias)
        nn.init.zeros_(self.reg.weight)
        nn.init.zeros_(self.reg.bias)

    def loss(self,x,y,delta,t):
        return F.cross_entropy(self.cls(x),y)+F.smooth_l1_loss(
            delta[y>0]+self.reg(x[y>0]),t[y>0],beta=1/9)


def setup():
    torch.manual_seed(46)
    base = Head()
    models = nn.ModuleDict({'O':base,'L':copy.deepcopy(base)})
    return models,torch.optim.AdamW(models.parameters(),lr=.0005,weight_decay=.01)


def fit(first,end):
    tic = time.monotonic()
    a,b,_ = split()
    models,opt = setup()
    history = []
    if first:
        z = restore(A/f'epoch-{first}.pt',models,opt,INPUTS)
        history=z['history']
        assert z['steps']==70*first
    else:
        A.mkdir()
    # One preparation, no held-out images. Preserve the paired target table for restart.
    table = A/'assign.pt'
    if not first:
        target = {}
        audit = Counter()
        for k in a:
            y,t,stats = assign(load(k))
            target[k]=(y,t)
            audit.update(stats)
        torch.save(target,table)
        write(A/'assignment.json',dict(audit))
        print(audit)
    else:
        target = torch.load(table,weights_only=True)
    cache = {}
    for k in a:
        r = load(k)
        cache[k] = (r['x'],r['delta'])
    for ep in range(first,end):
        order = a[:]
        random.Random(46+ep).shuffle(order)
        stats=[]
        for j in range(0,700,10):
            ids = order[j:j+10]
            x,delta = [torch.cat([cache[k][i] for k in ids]) for i in (0,1)]
            y = torch.cat([target[k][0] for k in ids],dim=1)
            t = torch.cat([target[k][1] for k in ids])
            losses = [m.loss(x,cls,delta,t) for m,cls in zip(models.values(),y)]
            stats.append(advance(models,opt,losses,ep*70+j//10,700,.0005))
        history.append(dict(epoch=ep+1,mean=np.mean(stats,0).tolist()))
        h = checkpoint(A,models,opt,ep+1,70*(ep+1),INPUTS,history)
        print(history[-1],resources(tic))
    write(A/f'fit-{end}.json',dict(final_sha=h,pid=os.getpid(),resources=resources(tic),
                                  history=history,inputs=INPUTS))


@torch.no_grad()
def predict(models,roi,r):
    result = {}
    for k,m in models.items():
        logits = m.cls(r['x'])
        delta = r['delta']+m.reg(r['x'])
        assert torch.isfinite(logits).all() and torch.isfinite(delta).all()
        b,s,l = roi.postprocess_detections(logits,delta.repeat(1,13),[r['proposal']],[SIZE])
        result[k] = d.native(dict(boxes=b[0],scores=s[0],labels=l[0]),SIZE)
    return result


@torch.no_grad()
def export():
    tic = time.monotonic()
    a,b,_ = split()
    m = d.Profiles(W).eval()
    models,opt = setup()
    last = A/'epoch-10.pt'
    z = restore(last,models,opt,INPUTS)
    assert z['steps']==700
    assert sha(last)==json.loads((A/'fit-10.json').read_bytes())['final_sha']
    banks = {k:{} for k in models}
    for s in b:
        for k,v in predict(models,m.base.roi_heads,load(s)).items():
            banks[k][s]=v
    receipt = {k:dict(rows=sum(map(len,v.values())),sha=write(A/(k+'.json.gz'),v))
               for k,v in banks.items()}
    write(A/'sealed.json',dict(checkpoint=sha(last),arms=receipt,images=len(b),resources=resources(tic),
                               b_labels_used=False,pid=os.getpid()))
    print('B sealed',receipt,resources(tic))


def match(truth,rows):
    # Track exactly E05's per-frame decisions in stable confidence order.
    y = np.zeros((len(truth),10),bool)
    for q in E.top_predictions(rows):
        order = sorted([(i,E.iou(b.xyxy,q.xyxy)) for i,b in enumerate(truth)
                        if b.category==q.category],key=lambda z:-z[1])
        for j,t in enumerate(IOU):
            for i,u in order:
                if u<t:break
                if not y[i,j]:
                    y[i,j]=True
                    break
    return y


def cov(g,rows):
    if not len(rows):
        return np.zeros((2,len(g),10),bool)
    t = np.array([b.xywh for b in g])
    p = np.array(rows,float)
    iou = C.iou(C.xy(t),C.xy(p[:,1:5]))
    same = np.equal.outer([b.category for b in g],p[:,0])
    return np.stack([iou.max(1),(iou*same).max(1)])[:,:,None]>=IOU


def score():
    import gzip
    tic = time.monotonic()
    a,b,scenes = split()
    receipt = json.loads((A/'sealed.json').read_bytes())
    assert receipt['images']==700 and not receipt['b_labels_used']
    assert set(b)=={Path(x['file_name']).stem for x in C.load('B')['images']}
    banks = {}
    for k,arm in receipt['arms'].items():
        p = A/(k+'.json.gz')
        assert sha(p)==arm['sha']
        banks[k]=json.loads(gzip.decompress(p.read_bytes()))
        assert set(banks[k])==set(b)
    import readback
    checks = [readback.inspect(A/f'epoch-{n}.pt',n,70,INPUTS) for n in range(1,11)]
    assert checks[-1]['sha']==receipt['checkpoint']
    net,opt = setup()
    restore(A/'epoch-10.pt',net,opt,INPUTS)
    m = d.Profiles(W).eval()
    for s in b[::100]:
        assert predict(net,m.base.roi_heads,load(s))=={k:v[s] for k,v in banks.items()}
    del m
    truth = {s:labels(files[index[s]]) for s in b}
    assert sum(map(len,truth.values()))==5296
    scores, hits, coverage = {},{},{}
    for k,bank in banks.items():
        pred = {s:[E.Box(int(c),tuple(v[:4]),v[-1]) for c,*v in bank[s]] for s in b}
        ap = E.score_competition(truth,pred)
        hits[k] = np.concatenate([match(truth[s],pred[s]) for s in b])
        coverage[k] = np.concatenate([cov(truth[s],bank[s]) for s in b],axis=1)
        scores[k] = dict(map_pct=100*ap['mAP50-95'],ap_pct=[100*v for v in ap['by_iou'].values()],
                        class_pct={c:100*v['AP50-95'] for c,v in ap['per_class'].items()},
                        hits=hits[k].sum(0).tolist(),coverage_any_same=coverage[k].sum(1).tolist())
    old = {k:C.load(k) for k in 'FRD'}
    old['F']=old['F']['rows']
    prior = np.concatenate([cov(truth[s],sum([v[s] for v in old.values()],[])) for s in b],axis=1)
    sc = np.array([scenes[s] for s in b for _ in truth[s]])
    plus = hits['L']&~hits['O']
    minus = hits['O']&~hits['L']
    unique,ix = np.unique(sc,return_inverse=True)
    impact = np.stack([np.bincount(ix,weights=y,minlength=len(unique))
                       for y in (plus.astype(int)-minus).T],1)
    boot = np.random.default_rng(46).multinomial(len(unique),np.full(len(unique),1/len(unique)),1000)@impact
    result = dict(arms=scores,hashes=receipt,scenes=len(unique),readback=checks,reader_pid=os.getpid(),
                  gained=plus.sum(0).tolist(),lost=minus.sum(0).tolist(),net=impact.sum(0).tolist(),
                  scene_net_ci95=np.quantile(boot,[.025,.975],axis=0).tolist(),
                  old_no_geo=(~prior[0]).sum(0).tolist(),old_wrong_only=(prior[0]&~prior[1]).sum(0).tolist(),
                  opportunities={},resources=resources(tic))
    for k in banks:
        result['opportunities'][k]={}
        for label,group in [('strict',~prior[0]),('wrong_only',prior[0]&~prior[1])]:
            result['opportunities'][k][label]=dict(
                any=(group&coverage[k][0]).sum(0).tolist(),
                same=(group&coverage[k][1]).sum(0).tolist(),tp=(group&hits[k]).sum(0).tolist())
    write(A/'result.json',result)
    print('L vs O',scores['L']['map_pct'],scores['O']['map_pct'],result['net'],resources(tic))


if __name__=='__main__':
    disk()
    if sys.argv[1]=='fit':
        fit(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='export':
        export()
    elif sys.argv[1]=='score':
        score()
