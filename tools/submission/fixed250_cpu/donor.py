"""Exact native donor schema; scoring and annotations deliberately absent."""
from pathlib import Path
import hashlib,gzip,json
B=Path.home()/'.local/share/mmd-q-ssd-20261221/cli-night-1222'
P={
 'C':('n2/formal/C','3e4204016755c89cf1d200cf7520fd3868146c8191cf98f154d8dbd0cd961521','c3c98bd54e66e87d4b4e6fcf0697ea8c3f85adab6f61ed49eaf1c2c9c5063d65',94493,.001,.70,300),
 'T':('n3-reppoints/formal/T','6be718f6c019485785590f927446a9d57252cf4e3c0288dd0ed20df3beabf7ed','4c1a5735516990d3bd81c203ebe331cd5e4c6da2d4fc7040ef3ac89d87e6c5e9',53210,.05,.50,100)}
def check(x,why):
 if not x:raise RuntimeError(why)
def read(path,digest,raw=False):
 b=path.read_bytes();check(hashlib.sha256(b).hexdigest()==digest,f'Unexpected hash: {path}')
 return json.loads(b if raw else gzip.decompress(b))
def load(a,stems,dims,Box):
 d,h,ck,count,conf,nms,top=P[a]; d=B/d/'export'; z=read(d/'export-complete.json',h,raw=True)
 check(z['outcome']=='COMPLETE' and z['arm']==a and z['images']==600 and z['labels_read'] is False and z['checkpoint_sha256']==ck and set(z['shard_sha256'])==set(stems),'Donor receipt')
 nat=z['native'];check((nat['score_thr'],nat['nms_iou'],nat['max_per_img'])==(conf,nms,top),'Donor native config')
 if a=='T':check(nat['score_strict_greater'] is True and nat['nms_pre']==1000 and z['rows']==count,'RepPoints strict native')
 out={}
 for stem in stems:
  j=read(d/(stem+'.json.gz'),z['shard_sha256'][stem]); w,ht=j['size']
  check(j['stem']==stem and tuple(j['size'])==dims[stem] and j['checkpoint_sha']==ck and len(j['rows'])<=top,'Donor image ABI')
  r=[]
  for c,q,x1,y1,x2,y2 in j['rows']:
   check(type(c) is int and 0<=c<12 and (q>conf if a=='T' else q>=conf-1e-8) and q<=1 and 0<=x1<x2<=w+1e-4 and 0<=y1<y2<=ht+1e-4,'Donor pixel row')
   r.append(Box(c,((x1+x2)/(2*w),(y1+y2)/(2*ht),(x2-x1)/w,(y2-y1)/ht),float(q)))
  out[stem]=r
 check(sum(map(len,out.values()))==count,'Donor row count')
 return out,{'manifest_sha256':h,'checkpoint_sha256':ck,'rows':count,'native':[conf,nms,top]}
