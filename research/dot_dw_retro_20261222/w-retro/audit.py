import gzip,json,hashlib,time
from pathlib import Path
import numpy as np
t0=time.monotonic()
home=Path.home(); nv=home/'.local/share/mmd-q-ssd-20261221'; W=nv/'W-spatial-20261221'; R=home/'projects/mmd/runs/research'; P=R/'dot62-h2x-depth-ordinal-p1-20261221a'
load=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=load(W/'score/complete.json'); seal=load(W/'score/before-labels.json')
assert sha(W/'score/before-labels.json')==q['blind_seal'] and q['outcome']=='W_CPU_DUAL_COMPLETE'
ledger=R/'dot62-blank-search-20261221/mature-ledger.json'; assert sha(ledger)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
Z={(r['s'],r['i']):r for r in load(ledger)}
cats=['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle']
stems=None
wins={}
for p in ('P2E2','P13E2'):
 wins[p]={}
 for a in ('W-T','W-S','O'):
  k=f'{p}-{a}.npz'; f=(P if a=='O' else W)/'score'/k
  assert sha(f)==(seal['reused'] if a=='O' else q['pinned_asset_arrays'])[k]
  with np.load(f) as d:
   if stems is None: stems=d['stems'].tolist()
   assert stems==d['stems'].tolist()
   wins[p][a]=d['winners']>=0
rows=sorted(Z.values(),key=lambda r:(stems.index(r['s']),r['i']))
assert len(rows)==4028
small=np.array([r['size1024']<32 for r in rows])
def xy(x):return np.c_[x[:,:2]-x[:,2:]/2,x[:,:2]+x[:,2:]/2]
raw={}
for a in ('W-T','W-S','O'):
 folder=(P if a=='O' else W)/a
 rec=load(folder/('complete.json' if a=='O' else 'h600/native.receipt.json'))
 f=folder/'h600/native.json.gz'; assert sha(f)==rec['raw_sha256']
 with gzip.open(f) as h: bank=json.load(h)
 out=[]
 for s in stems:
  gt=[Z[s,i] for i in range(sum((s,k) in Z for k in range(100)))]
  if not gt: continue
  x=xy(np.array([r['bbox'] for r in gt])); c=np.array([cats.index(r['c']) for r in gt])
  d=np.asarray(bank[s]['id']+bank[s]['hflip']).reshape(-1,6)
  d=d[d[:,5]>=.001]
  if not len(d): out.extend([0.]*len(gt));continue
  y=xy(d[:,1:5]); i=np.maximum(0,np.minimum(x[:,None,2:],y[:,2:])-np.maximum(x[:,None,:2],y[:,:2])).prod(2)
  u=(x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)-i
  out.extend((np.divide(i,u,out=np.zeros_like(i),where=u>0)*(c[:,None]==d[:,0])).max(1))
 raw[a]=np.array(out)
res={}
for a,b in [('O','W-T'),('W-S','W-T'),('O','W-S')]:
 k=b+'-'+a; res[k]={}
 for threshold,j in [(.85,7),(.90,8)]:
  g=(raw[b]>=threshold)&(raw[a]<threshold); l=(raw[a]>=threshold)&(raw[b]<threshold)
  old=q['pools']['P2E2']['raw_to_final'][k][str(threshold)]
  assert int(g.sum())==old['raw_added']['gt'] and int(l.sum())==old['raw_lost']['gt'],(k,threshold,g.sum(),l.sum())
  res[k][str(threshold)]={}
  for mask,name in ((small,'small'),(~small,'other'),(np.ones(len(small),bool),'all')):
   out=dict(n=int(mask.sum()),raw_new=int((g&mask).sum()),raw_lost=int((l&mask).sum()))
   for p,v in wins.items():
    fg=v[b][:,j]&~v[a][:,j];fl=v[a][:,j]&~v[b][:,j]
    out[p]={x:int((z&mask).sum()) for x,z in [('new',fg),('lost',fl),('raw_new_and_new',g&fg),('raw_lost_and_lost',l&fl)]}
   res[k][str(threshold)][name]=out
out={'inputs':sha(W/'score/complete.json'),'strict':res,'wall_s':time.monotonic()-t0}
f=Path(__file__).parent/'aggregate.json'
with f.open('x') as h:json.dump(out,h,indent=1)
print(json.dumps(out))
