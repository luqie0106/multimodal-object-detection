"""Rebuild independent first-frame postdecode using official detector matrices, then reconcile complete blind hashes and read standard-score consistency; never re-run a detector."""
from pathlib import Path
import json,hashlib,gzip,sys,numpy as np
P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ro=json.loads((P/'inputs.json').read_bytes())
first=json.loads(gzip.decompress((P/'B'/(str(ro['roster'][0])+'.json.gz')).read_bytes()))
def decode(npz,maps):
 b=np.clip(npz['boxes']/640.,0,1);s=npz['scores'];rows=[]
 for c in sorted(set(maps.values())):
  conf=np.max(np.stack([s[i] for i,j in maps.items() if j==c]),axis=0)
  ix=sorted(range(len(b)),key=lambda i:(-float(conf[i]),i))[:1000];pick=[]
  for j in ix:
   if conf[j]<.001:break
   a=b[j];dim=a[2:]-a[:2]
   if dim.min()<=0:continue
   if len(pick):
    v=b[np.asarray(pick)];inter=np.maximum(0,np.minimum(v[:,2:],a[2:])-np.maximum(v[:,:2],a[:2])).prod(1);union=dim.prod()+(v[:,2:]-v[:,:2]).prod(1)-inter
    if np.any(inter>.70*union):continue
   pick.append(j)
  for j in pick:
   x,y,x2,y2=map(float,b[j]);rows.append([c,(x+x2)/2,(y+y2)/2,x2-x,y2-y,float(conf[j])])
 return sorted(rows,key=lambda r:(-r[-1],*r[:5]))[:300]
for k,mp in [('V',{0:0,1:0,2:5,3:6,6:11}),('C',{0:0,1:5,2:6}),('VR',{0:0,1:0,2:5,3:6})]:
 raw=P/(k[0]+'-first-raw.npz');got=decode(np.load(raw,allow_pickle=False),mp);assert np.allclose(got,first[k],rtol=0,atol=1e-7),k
if '--first' in sys.argv:
 print(json.dumps({'independent':True,'stems_read':1,'reproduced_full_rows':{k:len(first[k]) for k in ('V','C','VR')},'inputs_sha':h(P/'inputs.json'),'raw_sha':{k:h(P/(k+'-first-raw.npz')) for k in ('C','V')},'first_sha':h(P/'B'/(str(ro['roster'][0])+'.json.gz'))}));sys.exit(0)
seal=json.loads((P/'before-labels.json').read_bytes());assert h(P/'inputs.json')==seal['inputs_sha']
for key,val in seal['b_shards'].items():assert h(P/'B'/(key+'.json.gz'))==val
for key in seal['b_shards']:
 a=json.loads(gzip.decompress((P/'B'/(key+'.json.gz')).read_bytes()));assert [[r[0],1-r[1],*r[2:]] for r in a['V']]==a['W']
 assert all(len(rows)<=300 and all(row[0] in (0,5,6,11) and all(np.isfinite(row)) and 0<=row[-1]<=1 and row[3]>0 and row[4]>0 for row in rows) for rows in a.values())
r=json.loads((P/'audit.json').read_bytes());assert r['scenes']==96 and r['blind_seal']==h(P/'before-labels.json');assert all(abs(v['mAP']-np.mean(list(v['class_AP'].values())))<1e-6 for v in r['map'].values())
for i,t in enumerate(sorted(r['cohorts'],key=float)):
 d=r['cohorts'][t]
 for k in ('V','C','VR','W'):
  count=lambda m:d[m]['native'][k]['GT']
  assert count('all')==r['counts'][k]['native_TP_at_t'][i]==sum(count(m) for m in ('strict_old_geometry_missing','old_class_missing_despite_geometry','old_already_covered'))
print(json.dumps({'independent':True,'test':'Reconstructed first-frame V/C/VR rows from both native [8400,4] matrices without Paddle, exact W geometry and all96 blind hashes, 12-class AP, 10 threshold TP decomposition','formal_h600':False,'audit_sha':h(P/'audit.json'),'before_labels_sha':h(P/'before-labels.json'),'n':96,'first_rows':{k:len(v) for k,v in first.items()}}))
