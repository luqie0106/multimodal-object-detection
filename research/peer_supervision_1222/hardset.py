"""Audit paired phenotypes using already sealed per-image predictions; no re-export, no refit."""
from pairs import *
by,db=database('B'); F=load('F')['rows'];R=load('R');D=load('D'); gg=load('S')['scene_groups']
edges=json.loads(gzip.decompress((T/'pairs.private.json.gz').read_bytes()))['B'];pe=defaultdict(list)
for a,b in edges:pe[a].append(b)
sy={};raw={}
for s,rr in by.items():
 xygt=np.array([r['b'] for r in rr]);cats=np.array([r['c'] for r in rr]);out=[];cgeo=[]
 for bank in [F,R,D]:
  b=np.asarray(bank[s]);mat=iou(xygt,xy(b[:,1:5]));v=(mat>=.5);ix=(np.where(v,b[:,5][None,:],-1)).argmax(1);out.append((b[ix,0]==cats)&v.any(1));cgeo.append(v.any(1))
 sy.update({r['id']:bool(np.any(np.stack(out)[:,j])) for j,r in enumerate(rr)})
 raw.update({r['id']:bool(np.any(np.stack(cgeo)[:,j])) for j,r in enumerate(rr)})
tar={a for a in pe if raw[a] and not sy[a] and any(sy[b] for b in pe[a])};assert len(tar)==19
table={};conf={}
for k in ['F','O','S','T']:
 bank=json.loads(gzip.decompress((T/(k+'-B700.private.json.gz')).read_bytes()));hit={};ss={}
 for s in sorted({db[i]['s'] for i in tar}):
  rr=by[s];b=np.asarray(bank[s][:100]);m=iou(xy(b[:,1:5]),np.array([r['b'] for r in rr]));cs=np.array([r['c'] for r in rr])
  ids=[r['id'] for r in rr]
  for v in [.5,.75,.85,.9,.95]:
   got=np.zeros(len(rr),bool)
   for j,bc in enumerate(b[:,0]):
    ok=~got&(m[j]>=v)&(cs==bc)
    if ok.any():got[np.where(ok,m[j],-1).argmax()]=1
   for idj,x in zip(ids,got):
    if idj in tar:hit[idj,v]=bool(x)
 table[k]=hit
res={}
for k in ['F','O','S','T']:
 res[k]={}
 for v in [.5,.75,.85,.9,.95]:
  positive={i for i in tar if table[k][i,v]};vs={i for i in tar if table['T'][i,v]}
  res[k][str(v)]=dict(TP=len(positive),T_add=len(vs-positive),T_lost=len(positive-vs))
jsonfile(T/'hard.json',dict(n=19,scenes=len(set(gg[db[i]['s']] for i in tar)),winner='strict old raw .50 geom but no highest-scored .50-matched proposal in F/R/D has correct label; some paired-view source does',result=res))
