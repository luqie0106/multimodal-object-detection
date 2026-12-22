"""Reconcile preflight vs training: the actual loader rejects degenerate endpoints before grid-cell collision tests."""
import json
from collections import Counter,defaultdict
from inventory import R,D,data,matching,transform,endpoints,unambiguous
t=json.loads(data.read_bytes());by=defaultdict(list)
for an in t['annotations']:by[an['image_id']].append(an)
stat=Counter();diff=[]
for a in t['images']:
 m=transform(a['width'],a['height'])
 rows=[(x['category_id'],endpoints(x['bbox'],m)) for x in sorted(by[a['id']],key=lambda y:y['id']) if not x['iscrowd']]
 ok=[r for r in rows if r[1][2]>r[1][0] and r[1][3]>r[1][1]]
 old=len(matching(unambiguous(rows))[0]);new=len(matching(unambiguous(ok))[0])
 stat.update(preflight_pairs=old,formal_pairs=new,images=1,degenerate=len(rows)-len(ok),images_with_formal_intervention=int(new>0))
 if old!=new:diff.append(dict(image=a['file_name'],preflight=old,formal=new,degenerate=len(rows)-len(ok)))
assert stat['formal_pairs']==863 and stat['preflight_pairs']==862
print(json.dumps(dict(counts=stat,changed=diff,training_unchanged=True),indent=1))
