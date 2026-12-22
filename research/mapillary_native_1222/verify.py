"""Independent per-GT comparison retrace using saved native rows, canonical evaluation and IoU thresholds."""
from pathlib import Path
import json,gzip,sys,hashlib
from collections import defaultdict
import numpy as np
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-mapillary-native-1222';assert Path.cwd()==R
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census,e05_competition_eval as e
sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
seal=json.loads((D/'before-labels.json').read_bytes());a=json.loads((D/'audit.json').read_bytes())
assert sh(D/'before-labels.json')==a['blind_seal'];d=census.load('B');names={i['id']:i for i in d['images']};gt=defaultdict(list)
for ann in d['annotations']:
 if ann['iscrowd']:continue
 i=names[ann['image_id']];w,h=i['width'],i['height'];x,y,b,c=ann['bbox'];gt[Path(i['file_name']).stem].append(e.Box(int(ann['category_id']),((x+b/2)/w,(y+c/2)/h,b/w,c/h)))
for tag in ['M','C']:
 p=D/('before-'+tag+'.json');assert sh(p)==seal['source_seals'][tag];ri=json.loads(p.read_bytes()); arms={z:{} for z in (tag,tag+'R',tag+'S')}
 for s,h in ri['shards'].items():
  j=D/'B'/tag/(s+'.json.gz');assert sh(j)==h;rec=json.loads(gzip.decompress(j.read_bytes()));rows=rec['rows'];arm=lambda r:e.Box(int(r[0]),tuple(r[1:5]),r[-1]);arms[tag][s]=[arm(r) for r in rows]
  arms[tag+'R'][s]=[arm(r) for r in rows if r[0] not in ((8,9) if tag=='M' else (7,))];arms[tag+'S'][s]=[arm([v[0],1-v[1],*v[2:]]) for v in rows]
 for k,bs in arms.items():
  actual=e.score_competition({s:gt[s] for s in bs},bs);assert abs(actual['mAP50-95']*100-a['map'][k]['mAP'])<1e-9
  assert sum(map(len,bs.values()))==a['counts'][k]['raw_rows']
print(json.dumps({'matching_source_hashes':2,'model_free_repeated_official_mAPs':6,'GT':a['GT'],'scenes':a['scenes'],'audit_sha256':sh(D/'audit.json')}))
