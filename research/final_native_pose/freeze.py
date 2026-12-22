"""Training roster may use A700 metadata. B roster contains only names/groups."""
from pathlib import Path
import os,sys,hashlib,json,gzip
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-pose-final-1222';R=Path.home()/'projects/mmd'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(4<<20):h.update(b)
 return h.hexdigest()
def _scalar(x):
 if type(x).__module__.startswith('numpy') and getattr(x,'ndim',1)==0:return x.item()
 raise TypeError(type(x).__name__)
def save(p,v):
 b=json.dumps(v,default=_scalar,allow_nan=False,sort_keys=True,separators=(',',':')).encode();b=gzip.compress(b,mtime=0) if p.suffix=='.gz' else b
 if p.exists():assert p.read_bytes()==b;return
 t=p.with_suffix('.part')
 with t.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 t.rename(p)
def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def cmod():
 sys.path.insert(0,str(R/'runs/research/astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'));import census;return census
def hh(v):return hashlib.sha256(('46:openpose:'+v).encode()).hexdigest()
def prep():
 c=cmod();a=c.load('A')['images'];g=c.load('S')['scene_groups'];b=load(D.parent/'dot-exemplar-final-1222/blind-images.json');ra=[{'file':x['file_name'],'scene':str(g[Path(x['file_name']).stem])} for x in a]
 assert len(a)==len(b)==700 and not {r['scene'] for r in ra}&{r['scene'] for r in b}
 for tag,rows in [('A',ra),('B',b)]:
  groups={}
  for r in rows:groups.setdefault(r['scene'],[]).append(r['file'])
  take=[{'scene':s,'file':min(groups[s],key=hh)} for s in sorted(groups,key=hh)[:96]]
  save(D/('roster-'+tag+'.json'),take)
if __name__=='__main__':prep()
