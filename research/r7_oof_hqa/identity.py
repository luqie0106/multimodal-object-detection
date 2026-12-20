"""Join using original COCO annotation IDs before applying native HFlip."""
from collections import defaultdict
import hashlib
import json


def _need(x, why):
    if not x:raise ValueError(why)


def immutable_targets(official, expected_fit_rows):
    im={d['id']:d for d in official['images']}
    reg=defaultdict(list)
    seen=set()
    for i in official['annotations']:
        k=(i['image_id'],i['id'])
        _need(k not in seen,'official duplicate annotation ID (equal coordinates are allowed)')
        seen.add(k)
        if i['iscrowd']:continue
        W,H=(im[i['image_id']][k] for k in ('width','height'))
        x,y,w,h=i['bbox']; a,b=max(0.,x),min(W,x+w); c,d=max(0.,y),min(H,y+h)
        if b>a and d>c:  # exact native H2 stock fit/data positivity and clipping
            reg[i['image_id']].append((i['id'],(i['category_id'],(a+b)/2/W,(c+d)/2/H,(b-a)/W,(d-c)/H)))
    _need(len(expected_fit_rows)==len(im) and all([v for _,v in reg[m['id']]]==q for m,q in expected_fit_rows),
          'official annotation IDs did not join stock target rows in strict order')
    return dict(reg)


def fixed_marks(pairs, expected_digest):
    raw=json.dumps(sorted(pairs),ensure_ascii=False,separators=(',',':')).encode()
    _need(hashlib.sha256(raw).hexdigest()==expected_digest,'frozen hard/control table changed')
    a,b={},{}
    for stem,uid,hid,eid,k,sz,cr in pairs:
        _need(uid not in a and hid!=eid,'shared image quota exactly one per arm')
        a[uid]=hid;b[uid]=eid
    _need(a.keys()==b.keys(),'different training image support')
    return a,b


def marks_for(torch, registry, target, flip, marked_ids):
    i=int(target['image_id'].item())
    rows=registry[i]
    dev=target['boxes'].device
    b=torch.tensor([r[1][1:] for r in rows],dtype=torch.float32,device=dev)
    if flip:b[:,0]=1-b[:,0]
    c=torch.tensor([r[1][0] for r in rows],dtype=torch.int64,device=dev)
    _need(torch.equal(target['boxes'],b) and torch.equal(target['labels'],c),'native output changed GT order, annotation transform, class, or precision')
    key=marked_ids.get(i)
    marks=torch.tensor([anno==key for anno,row in rows],dtype=torch.bool,device=dev)
    _need(bool(marks.any())==(key is not None),'hard identity was dropped or mis-bound')
    return marks
