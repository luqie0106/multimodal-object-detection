"""Report initial vs paired native post-training results immediately; no fusion or model work."""
import json,gzip,sys,os,time
from pathlib import Path as P
from collections import defaultdict
import numpy as np
R=P.home()/'projects/mmd';D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor';sys.path.insert(0,str(R));import e05_competition_eval as E
q=D/'formal-e3/out'; z=json.loads((q/'export-complete.json').read_bytes());assert z['images']==600
dl=json.load(open(R/'runs/research/dot62-blank-search-20261221/mature-ledger.json')); Id=defaultdict(list)
for v in dl:Id[v['s']].append(E.Box(E.CLASSES.index(v['c']),tuple(v['bbox'])))
banks={a:{} for a in ('F12','O','S','T')};cby=defaultdict(lambda:defaultdict(int))
for s in Id:
 x=json.loads(gzip.decompress((q/(s+'.json.gz')).read_bytes()));sw,sh=x['size'];assert x['stem']==s and x['checkpoint_sha']==z['checkpoint']
 for a,rr in x['arms'].items():
  banks[a][s]=[E.Box(c,((x+xx)/(2*sw),(y+yy)/(2*sh),(xx-x)/sw,(yy-y)/sh),v) for c,v,x,y,xx,yy in rr]
  for b in banks[a][s]:cby[a][E.CLASSES[b.category]]+=1
r={a:dict(official_pct=100*res['mAP50-95'],by_class_pct={c:100*z['AP50-95'] for c,z in res['per_class'].items()},by_iou_pct={k:100*v for k,v in res['by_iou'].items()},native_count=cby[a]) for a in banks for res in [E.score_competition(Id,banks[a])]}
out=D/'native-official.json'
with out.open('x') as f:json.dump(r,f,indent=1)
print({a:d['official_pct'] for a,d in r.items()})
