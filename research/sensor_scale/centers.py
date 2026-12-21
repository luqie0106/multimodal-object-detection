"""Compare point evidence at the same row budget, and separate center and size limits."""
from assess import truth,groups
from points import HERE, E, json, np, gzip, getbank

gt=truth()
wh,scene,sets=groups(gt)
cats=np.array([b.category for seq in gt.values() for b in seq])
out={}
with gzip.open(HERE/'mask.json.gz') as f:
    dino=json.load(f)
for tag,bank in [('e5',getbank()),('dino',dino)]:
    v=[]
    for s,seq in gt.items():
        rows=E.top_predictions([E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in bank[s]])
        for q in seq:
            same=[x for x in rows if x.category==q.category]
            def best(ls):
                return max([E.iou(q.xyxy,b.xyxy) for b in ls],default=0.)
            def fixed(ls):
                return best([E.Box(0,(*b.xywh[:2],*q.xywh[2:])) for b in ls])
            v.append([best(same),fixed(same),fixed(rows)])
    out[tag]=np.asarray(v)

result={}
for k,m in sets.items():
    if k.endswith('_unrecovered'):
        continue
    r={'n':int(m.sum()),'classes':np.bincount(cats[m],minlength=12).tolist()}
    for i in [50,75,90]:
        e,d=[out[t]>=i/100 for t in ('e5','dino')]
        ex=m&d[:,1]&~e[:,1]
        r[str(i)]=dict(e5=e[m].sum(0).tolist(),dino=d[m].sum(0).tolist(),
                      dino_only_same_center=int(ex.sum()),scenes=int(len(set(scene[ex]))),
                      dino_only_classes=np.bincount(cats[ex],minlength=12).tolist(),
                      preserved_actual=int((ex&d[:,0]).sum()))
    result[k]=r
(HERE/'centers.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
