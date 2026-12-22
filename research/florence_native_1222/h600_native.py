"""Real H600 single visible-view; frozen original CPU code, no annotation/old stream read."""
from pathlib import Path
import json,os,sys,time,hashlib,gzip,math
from PIL import Image
import blind
H=Path.home();ROOT=H/'projects/mmd';D=blind.D;OUT=D/'official';sha=blind.hashf;pub=blind.emit;read=blind.read
END='FLORENCE2_SEALED_BLIND_H600';HOLD='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa';TRAIN='096e357be43225c1edbc58f7c416571bcbf6f1308baa623392261af446b602e9'
def names(f,h,n):
 p=ROOT/'.e02-split'/f;assert sha(p)==h
 a=[l.strip().replace(chr(92),'/') for l in p.read_text('utf-8-sig').splitlines() if l.strip()];assert all('/datasets/Train2000/visible/' in q for q in a)
 a=[Path(s).name for s in a];assert len({Path(s).stem for s in a})==n==len(a);return a
def inputs():
 a=names('multimodal_val_30.txt',HOLD,600);assert not set(a)&set(names('multimodal_train_70.txt',TRAIN,1400))
 return a,None
def run():
 a=inputs()[0];OUT.mkdir(exist_ok=True);(OUT/'progress').mkdir(exist_ok=True);src=Path(blind.__file__)
 assert sha(src)==read(D/'before-labels-32.json')['code_sha']
 s=src.read_text().replace('assert size in (4,32)','assert size==600').replace('ims=roster(size);pk=D/\'progress\'','ims=H600;pk=OUT/\'progress\'').replace('emit(D/(\'before-labels-', 'emit(OUT/(\'before-labels-')
 assert 'ims=H600' in s and "emit(OUT/('before-labels-" in s
 ims=[]
 for name in a:
  with Image.open(ROOT/'datasets/Train2000/visible'/name) as im:w,h=im.size
  ims.append(dict(file_name=name,id=Path(name).stem,width=w,height=h))
 g={'__name__':'florence_blind_h600','__file__':str(src),'H600':ims,'OUT':OUT};exec(compile(s,str(src),'exec'),g);sys.argv=[str(src),'600'];g['main']()
def seal():
 axis=inputs()[0];seal=read(OUT/'before-labels-600.json');assert not seal['B_labels_read'] and seal['B']==600 and len(seal['B_shards'])==600
 banks={k:{} for k in ('T','S')};t=rows=0
 for n in axis:
  st=Path(n).stem;p=OUT/'progress'/(st+'.json.gz');assert sha(p)==seal['B_shards'][st];v=read(p)
  assert len(v['tokens'])==len(v['transition_score'])+1 and len(v['T'])==len(v['S']); t+=v['sec'];rows+=len(v['T'])
  for y,z in zip(v['T'],v['S']):
   assert len(y)==6 and z==[y[0],1-y[1],*y[2:]] and int(y[0]) in range(12) and y[3]>0 and y[4]>0 and all(math.isfinite(u) for u in y)
  for k in banks:banks[k][st]=v[k]
 for k in banks:pub(OUT/(k+'.json.gz'),banks[k])
 receipt={'outcome':END,'labels_read':False,'training':False,'split_sha256':HOLD,'native_sha256':{k:sha(OUT/(k+'.json.gz')) for k in banks},'images':600,'mapped_rows_each':rows,'native_forward_wall_s':t,'rss_KiB':seal['rss_KiB'],'src_sha256':sha(Path(__file__)),'frozen_sha256':seal['code_sha'],'blind_seal_sha256':sha(OUT/'before-labels-600.json')}
 pub(OUT/'independent-native.json',receipt);pub(OUT/'h600-complete.json',dict(receipt,native_readback_sha256=sha(OUT/'independent-native.json')))
if __name__=='__main__':
 if sys.argv[1:]==['verify']:seal()
 else:run()
