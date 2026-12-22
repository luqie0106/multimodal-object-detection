"""Pinned official Hub donors. Mirror only a transport; authoritative SHA and file sizes are from original repo."""
import os,tempfile,hashlib,subprocess,json,time,urllib.request
from pathlib import Path
P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-mapillary-native-1222'
sources={'M':('facebook/mask2former-swin-large-mapillary-vistas-panoptic','b9a3e9eb06a6477a741c98cf91cfca11e620e59d','model.safetensors',866169136,'917c43cb43a68cb74983b9294d502ca8548b9d98b4727077932811954c4b1f4b'),'C':('facebook/mask2former-swin-large-coco-panoptic','85b535928a783691eaf27467a573b26d543336ea','pytorch_model.bin',866403781,'2bdb3d36704e79e70a009e39bce41e8d887a9962259b08c959aa0ddf8ffe5d3b')}
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as p:
  for b in iter(lambda:p.read(2**20),b''):h.update(b)
 return h.hexdigest()
def main():
 meta={}
 for k,(repo,revision,fn,n,h) in sources.items():
  d=P/'model'/k;d.mkdir(parents=True,exist_ok=True);meta[k]={}
  for nm in ('config.json','preprocessor_config.json',fn):
   t=d/(nm+'.partial');f=d/nm
   if not f.exists():
    u=f'https://hf-mirror.com/{repo}/resolve/{revision}/{nm}?download=true'
    subprocess.run(['curl','-fLsS','--connect-timeout','12','--max-time','800','--retry','1','--retry-delay','5','-C','-','-o',str(t),u],check=True)
    if nm==fn:assert t.stat().st_size==n and sha(t)==h,(t,t.stat().st_size,sha(t))
    else:json.loads(t.read_bytes())
    t.replace(f)
   if nm==fn:assert f.stat().st_size==n and sha(f)==h
   meta[k][nm]=[f.stat().st_size,sha(f)];print(k,nm,*meta[k][nm],flush=True)
 (P/'donors.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
