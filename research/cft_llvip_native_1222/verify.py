"""Independent official re-score from original sealed native outputs; re-check person TP differencing algebra."""
import gzip,json,hashlib,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
R=Path.home()/'projects/mmd';D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-cft-llvip-1222';assert R==Path.cwd()
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census,e05_competition_eval as E
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();s=json.loads((D/'before-labels.json').read_bytes());a=json.loads((D/'audit.json').read_bytes());assert a['blind_seal']==h(D/'before-labels.json')
g=defaultdict(list);B=census.load('B');ims={q['id']:q for q in B['images']}
for o in B['annotations']:
 if o['iscrowd']:continue
 im=ims[o['image_id']];n=Path(im['file_name']).stem
 if n not in s['shards']:continue
 x,y,w,hb=o['bbox'];W,H=im['width'],im['height'];g[n].append(E.Box(int(o['category_id']),((x+w/2)/W,(y+hb/2)/H,w/W,hb/H)))
for k in 'TSR':
 bank={}
 for n,z in s['shards'].items():
  p=D/'B'/(n+'.json.gz');assert h(p)==z;rows=json.loads(gzip.decompress(p.read_bytes()))['rows'][k];bank[n]=[E.Box(r[0],tuple(r[1:5]),r[-1]) for r in rows]
 sc=E.score_competition({n:g[n] for n in bank},bank);assert abs(a['map'][k]['mAP']-sc['mAP50-95']*100)<1e-9
 for i,t in enumerate(E.IOU_THRESHOLDS):
  q=a['cohorts'][str(t)]['all']['T-R' if k in 'TR' else 'S-R'];key='left_only' if k in 'TS' else 'right_only';assert q[key]['GT']+q['both']['GT']==a['counts'][k]['native_TP_at_t'][i]
assert sum(len(x) for x in g.values())==a['GT']
print(json.dumps({'verified_native_mAPs':3,'verified_TP_identities':30,'blind_shards':len(s['shards']),'audit_sha256':h(D/'audit.json')}))
