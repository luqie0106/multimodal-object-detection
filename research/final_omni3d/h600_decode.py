"""Paired two no-GT outputs with identical class, score and valid native seats."""
from h600_gpu import *
load=lambda p:json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
z=load(H/'native-seal.json');assert len(z['rows'])==600 and not z['GT_or_old_used'] and load(H/'gpu-complete.json')['native_sha']==sha(H/'native-seal.json')
data={k:{} for k in ['F','T']};stats={};dropped=0
for f in names():
 s=Path(f).stem;p=H/'native'/(s+'.json.gz');assert sha(p)==z['rows'][f];r=load(p);rows={a:[] for a in data}
 for c,v,b,t in r['rows']:
  if t is None or min(b[2]-b[0],b[3]-b[1],t[2]-t[0],t[3]-t[1])<=0:dropped+=1;continue
  for a,bb in [('F',b),('T',t)]:
   x,y,X,Y=bb;rows[a].append([c,(x+X)/2,(y+Y)/2,X-x,Y-y,v])
 for a in data:data[a][s]=sorted(rows[a],key=lambda r:-r[5])[:100]
for a,b in data.items():
 p=H/(a+'.json.gz');save(p,b);stats[a]={'sha256':sha(p),'rows':sum(map(len,b.values())),'nonempty':sum(map(bool,b.values()))}
save(H/'sealed.json',{'images':600,'labels_read':False,'arms':stats,'source':sha(H/'native-seal.json'),'invalid_seats_dropped_from_both':dropped})
