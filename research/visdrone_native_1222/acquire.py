"""Only downloads pinned official source, CPU wheel and published native donor assets to the authorized research volume. Never installs into Fusion."""
import urllib.request,hashlib,os,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-visdrone-native-1222'
P=D/'assets';P.mkdir(exist_ok=True,parents=True)
URL='https://paddledet.bj.bcebos.com/models/'
S='b25522a0f4bde8c80603f3ba5e3472059972e3b5'
PK=['ppyoloe_crn_s_300e_coco','ppyoloe_crn_s_80e_visdrone']
def meta(n,v,selector):
 j=json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{n}/{v}/json',timeout=15))
 w,=[x for x in j['urls'] if selector(x['filename'])]
 return w['filename'],w['url'],w['digests']['sha256']
def get(a):
 name,url,h=a;f=P/name;t=f.with_suffix('.partial')
 if not f.exists():
  with urllib.request.urlopen(url,timeout=50) as resp,t.open('wb') as w:
   while b:=resp.read(1024*1024):w.write(b)
  if h:assert digest(t)==h,name
  t.replace(f)
 v=digest(f);assert not h or h==v
 print(name,f.stat().st_size,v,flush=True);return name,dict(url=url,sha256=v,bytes=f.stat().st_size)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while x:=f.read(2**20):h.update(x)
 return h.hexdigest()
if __name__=='__main__':
 jobs=[(k+'.pdparams',URL+k+'.pdparams',None) for k in PK]+[('detection-src.tar.gz','https://codeload.github.com/PaddlePaddle/PaddleDetection/tar.gz/'+S,None),meta('paddlepaddle','2.6.2',lambda n:'cp310-cp310-manylinux1_x86_64' in n),meta('astor','0.8.1',lambda n:n.endswith('.whl')),meta('opt-einsum','3.3.0',lambda n:n.endswith('.whl'))]
 with ThreadPoolExecutor(max_workers=4) as ex:q=dict(ex.map(get,jobs))
 (D/'assets-read.json').write_text(json.dumps(q,indent=2))
