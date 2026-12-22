"""Accept only targets and mutually corroborating source IDs already annotated in Train1400."""
import os,sys,gzip,json,hashlib,io
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path.home()/'projects/mmd';NV=Path.home()/'.local/share/mmd-q-ssd-20261221'
T=NV/'truncation-1222/peers'
src=ROOT/'runs/research/dot62-blank-search-20261221';sys.path.insert(0,str(src))
from census import load,iou,xy
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def pub(p,v):
 assert not p.exists();t=p.with_name('.'+p.name+'.tmp')
 with open(t,'wb') as f:f.write(v);f.flush();os.fsync(f.fileno())
 os.link(t,p);t.unlink()
def jsonfile(p,v):pub(p,json.dumps(v,sort_keys=True,allow_nan=False,indent=2).encode())
def jsongz(p,v):pub(p,gzip.compress(json.dumps(v,separators=(',',':')).encode(),mtime=0))
def database(k):
 db=load(k); im={i['id']:i for i in db['images']}; by=defaultdict(list);g={}
 for ann in db['annotations']:
  if ann['iscrowd']:continue
  r=im[ann['image_id']]; s=Path(r['file_name']).stem
  x,y,w,h=ann['bbox']; z=(np.array([x,y,x+w,y+h])/([r['width'],r['height']]*2)).tolist()
  ID=str(ann['id']);row=dict(s=s,c=int(ann['category_id']),b=z,id=ID)
  assert ID not in g;g[ID]=row;by[s].append(row)
 return by,g
def select():
 bank=ROOT/'runs/research/dot62-peer-annotations-20261221a/peer_proposals.private.json'
 assert sha(bank)=='d85c17ebaec3bbd032082c85648603467a59d17af2cf6def6d823bf0c72b5c00'
 idx=json.loads(bank.read_bytes());sg=load('S')['scene_groups'];allp={};audit={}
 for sp in 'AB':
  by,db=database(sp);edges=set();cl=Counter();sc=Counter();seen=set();img=set();nd=0;possible=sum(len(idx[s]) for s in by)
  for s,gg in by.items():
   x=np.asarray([g['b'] for g in gg]);cc=np.asarray([g['c'] for g in gg])
   for v in idx[s]:
    nd+=1;b=np.array(v['q'])/[512,288,512,288];vals=iou(b[None],x)[0];cv=vals.copy();cv[cc!=v['c']]=0
    o=np.argsort(-cv,kind='stable');j=o[0]
    if cv[j]<.75 or (len(o)>1 and cv[o[1]]>=.5):continue
    gt=gg[j];sid=[]
    for src,gid in v['source']:
     gid=str(gid);p=db[gid]; assert p['s']==src and p['c']==gt['c'] and sg[p['s']]==sg[s] and src!=s
     sid.append(gid)
    if len(set(sid))<2:continue
    scc=str(sg[s]);sc[scc]+=1;cl[str(gt['c'])]+=1;img.add(s);seen.add(gt['id'])
    for v in sid:edges.add((gt['id'],v))
  allp[sp]=sorted(edges)
  audit[sp]=dict(total_gt=len(db),all_transfers=possible,matched_destinations=len(seen),source_target_directed_pairs=len(edges),n_images=len(img),scene_count=len(sc),scene_top5=sum(sorted(sc.values(),reverse=True)[:5]),by_class=dict(cl),per_scene_counts_sorted=sorted(sc.values(),reverse=True))
 payload=T/'pairs.private.json.gz';jsongz(payload,allp)
 jsonfile(T/'support.json',dict(source_sha=sha(bank),pair_sha=sha(payload),splits=audit))
if __name__=='__main__':select()
