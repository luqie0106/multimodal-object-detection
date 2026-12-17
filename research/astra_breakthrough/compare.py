"""Join the three existing B700 endpoints with the new factorial cell. Check Train1400 grid coverage."""
import sys,json,statistics
from collections import Counter,defaultdict
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,sys.argv[2])
from dense_head import assignment
read=lambda f:json.loads(f.read_text())
rf=read(root/'research/rf2-a-to-f-20261216a-report-repair/result.json')['all_ap']
dense=read(root/'research/ecdet-dense-a700-20261216a-mosaiclog/result.json')
joint=read(Path('joint.json'))['Dense_RF2']
by_class={}
for i,k in enumerate(dense['classes']):
    a,b=[statistics.mean(dense['arms'][arm]['class_by_iou'][i]) for arm in ['REF','AUX']]
    assert abs(a-100*rf['P0']['per_class'][k]['AP50-95'])<1e-6
    c=100*rf['P01']['per_class'][k]['AP50-95']
    d=joint['class'][k]
    by_class[k]=dict(W0=a,Dense=b,RF2=c,both=d,dense_with_RF2=d-c,dense_without=b-a,both_delta=d-a)
def average(items):
    return {k:statistics.mean(x[k] for x in items) for k in items[0]}
doc=read(root/'data/mmd-r11-coco/train.json')
manifest={Path(s).stem for s in Path('../../.e02-split/multimodal_train_70.txt').read_text().splitlines()}
assert {Path(z['file_name']).stem for z in doc['images']}==manifest and len(manifest)==1400
boxes=defaultdict(list)
for x in doc['annotations']:
    boxes[x['image_id']].append(x['bbox'])
stats=Counter()
for image in doc['images']:
    W,H=image['width'],image['height']
    row=[((x+w/2)/W,(y+h/2)/H,w/W,h/H) for x,y,w,h in boxes[image['id']]]
    _,counts=assignment([row],[(128,128,8),(64,64,16),(32,32,32)])
    stats.update(counts)
    stats['short_lt32']+=sum(1024*min(w,h)<32 for _,_,w,h in row)
print(json.dumps(dict(overall=average(list(by_class.values())),diagnostic10=average([v for k,v in by_class.items() if k not in ('ball','tricycle')]),
      by_class=by_class,train1400_unaugmented=stats),indent=2))
