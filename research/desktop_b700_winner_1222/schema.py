import json,gzip,math,sys,collections
from pathlib import Path
r=Path(sys.argv[1])
D={'F':'runs/research/r19-lf-e0-20261215a/inputs/B.json','R':'runs/research/r20-lgf-20261215a/R/B.json.gz','D':'runs/research/r20-lgf-20261215a/D/B.json.gz'}
for n,p in D.items():
 f=r/p
 d=json.load(gzip.open(f) if p.endswith('.gz') else f.open())
 if n=='F':d=d['rows']
 z=collections.Counter()
 for v in d.values():
  assert isinstance(v,list) and 0<len(v)<=300
  q=0
  for row in v:
   assert isinstance(row,list) and len(row)==6 and all(type(x) in (int,float) and math.isfinite(x) for x in row)
   c,x,y,w,h,s=row
   assert int(c)==c and 0<=c<12 and 0<=s<=1
   geom_ok=0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1
   if not geom_ok:z["E05_invalid_geometry"]+=1
   if s>=.001 and geom_ok:q+=1
  z['raw']+=len(v); z['above001']+=q; z['up_to100_positive_size']+=min(q,100);z['nonempty_above001']+=bool(q)
 print(json.dumps(dict(source=n,images=len(d),**z)))
