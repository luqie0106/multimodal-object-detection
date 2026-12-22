"""Read native tensors after blind seal. Disjoint failure buckets per GT and IoU."""
import numpy as np
from collections import defaultdict
from box_score import read,ground,beat,D,S
from audit import iou,TH,count,coverage,load_ledger
import e05_competition_eval as E
import torch
from torchvision.models.detection._utils import BoxCoder
from torchvision.ops import clip_boxes_to_image

torch.set_num_threads(1)
A = D/'out/regions'
CODER = BoxCoder((10.,10.,5.,5.))


def main():
    receipt,banks = read(A)
    BA,stems,g,w,n,novel = ground(np,E)
    rows = load_ledger(stems,g)
    data = {k:{} for k in banks}
    for lo in range(1400,2000,20):
        raw = torch.load(A/'pre'/f'{lo}.pt',weights_only=True)
        for r in raw:
            key = r['key']
            if not g[key]:
                continue
            boxes = np.array([b.xyxy for b in g[key]])
            cats = np.array([b.category+1 for b in g[key]])
            p = r['proposal']
            scale = np.array([1024,576,1024,576])
            pp = iou(boxes,p.numpy()/scale)
            for k in banks:
                prob = r['logits'][k if k.startswith('C') else 'F'].softmax(1).numpy()
                reg = r['reg'][k if k.startswith('G') else 'F']
                b = clip_boxes_to_image(CODER.decode_single(reg,p).view(-1,13,4),(576,1024)).numpy()/scale
                # "correct channel" asks if its own box would reach GT even at zero score.
                match = np.stack([iou(x[None],b[:,c])[0] for x,c in zip(boxes,cats)])
                top = prob.argmax(1)
                correct = cats[:,None]==top
                fg = prob[:,1:].argmax(1)+1
                ok = match[:,:,None]>=TH
                offered = ok.any(1)
                win = (ok&correct[...,None]).any(1)
                best_fg = (ok&(cats[:,None]==fg)[...,None]).any(1)
                above = (ok&(prob[:,cats].T>.001)[...,None]).any(1)
                source = coverage(g[key],banks[k][key])[:,:,1]>0
                inside = ((pp[:,:,None]>=.50)&ok).any(1)
                score = (ok*prob[:,cats].T[...,None]).max(1)
                data[k][key]=dict(has_proposal=pp.max(1)[:,None]>=TH,decoded=offered,
                    from_negative_only=offered&~inside,fg_correct_bg_wins=best_fg&~win,
                    fg_wrong=offered&~best_fg,top_correct=win,above_floor=above,
                    filtered=above&~source,source=source,score=score)
    result = {}
    names = [s for s in stems if len(g[s])]
    arrays = {}
    for k,a in data.items():
        assert set(names)==set(a)
        arrays[k] = {q:np.concatenate([a[s][q] for s in names]) for q in a[names[0]]}
    is_new = np.array([r['s'] in novel for r in rows])[:,None]
    strict = np.array([r['P2E2']['any'] for r in rows])[:,None]<TH
    for k,v in arrays.items():
        assert np.array_equal(v['decoded'],v['fg_wrong']|v['fg_correct_bg_wins']|v['top_correct'])
        assert not (v['source']&~v['above_floor']).any()
        result[k]={}
        for label,mask in [('all',np.ones_like(strict)),('strict',strict),('novel',is_new)]:
            d={q:count(value&mask) for q,value in v.items() if q!='score'}
            d['median_best_correct_score']=[float(np.median(a[z])) if z.any() else None
                  for a,z in zip(v['score'].T,(mask&v['decoded']).T)]
            result[k][label]=d
    result['paired']={}
    for k,ref in [('GT','F'),('GT','GS'),('CT','F'),('CT','CS')]:
        x,y = arrays[k],arrays[ref]
        result['paired'][k+'-'+ref]={q:dict(gain=count(x[q]&~y[q]),loss=count(y[q]&~x[q]))
                       for q in ('decoded','top_correct','above_floor','source')}
    result['resources']=beat()
    S.emit(A/'predecode.json',result)
    print('predecode complete',beat())


if __name__=='__main__':
    main()
